"""

lane_costmap_node.py (v7 — Curved Ego-Lane + Low-Light Semantic Perception)
---------------------------------------------------------------------------
Illumination-invariant road costmap generator for Mercury UGV using
`perception.lane_tracker_core.NeuralLaneTracker`.

Publishes:
  - /perception/road_costmap    (OccupancyGrid, lethal walls + free interior)
  - /perception/semantic_mask   (mono8 4-class mask 0/1/2/3 for downstream nodes)
  - /perception/road_mask       (mono8 binary drivable surface mask)
  - /perception/lane_debug/image (BGR debug overlay)
"""

import math
import numpy as np
import cv2

import rclpy
import rclpy.duration
import rclpy.time
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
)

import tf2_ros
from cv_bridge import CvBridge
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import Image

from perception.lane_tracker_core import (
    NeuralLaneTracker,
    TrackerConfig,
    build_roi_profiles,
    compute_pinhole_intrinsics,
    load_segmentation_engine,
    resolve_model_path,
)


_R_OPT_TO_LINK = np.array(
    [[ 0,  0,  1],
     [-1,  0,  0],
     [ 0, -1,  0]], dtype=np.float64)


def _quat_to_rot(q) -> np.ndarray:
    qx, qy, qz, qw = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2*(qy*qy + qz*qz),   2*(qx*qy - qz*qw),   2*(qx*qz + qy*qw)],
        [    2*(qx*qy + qz*qw), 1-2*(qx*qx + qz*qz),   2*(qy*qz - qx*qw)],
        [    2*(qx*qz - qy*qw),   2*(qy*qz + qx*qw), 1-2*(qx*qx + qy*qy)],
    ], dtype=np.float64)


class LaneCostmapNode(Node):

    def __init__(self):
        super().__init__('lane_costmap')

        # ── Parameters ──────────────────────────────────────────────────────
        self.declare_parameter('map_width_m',    150.0)
        self.declare_parameter('map_height_m',   150.0)
        self.declare_parameter('resolution',       0.10)
        self.declare_parameter('map_origin_x',   -75.0)
        self.declare_parameter('map_origin_y',   -75.0)
        self.declare_parameter('publish_rate',     5.0)

        # Camera
        self.declare_parameter('camera_hfov',     1.047)
        self.declare_parameter('image_width',     640)
        self.declare_parameter('image_height',    480)
        self.declare_parameter('roi_top_frac',    0.35)

        # Projection safety gates
        self.declare_parameter('max_proj_m',      6.0)
        self.declare_parameter('min_proj_m',      0.3)
        self.declare_parameter('forward_only',    True)

        # Lane marking thresholds & filters
        self.declare_parameter('sample_rows',       8)
        self.declare_parameter('process_every_n',   2)
        self.declare_parameter('lethal_band_px',   20)
        self.declare_parameter('blob_min_aspect',  2.5)
        self.declare_parameter('blob_max_circularity', 0.35)
        self.declare_parameter('blob_min_area',    60)

        # Legacy parameters declared for launch compatibility
        self.declare_parameter('hough_min_len',    20.0)
        self.declare_parameter('hough_max_gap',    40.0)
        self.declare_parameter('hough_threshold',  15)
        self.declare_parameter('min_span_frac',    0.03)
        self.declare_parameter('white_v_min',     170)
        self.declare_parameter('white_s_max',      60)
        self.declare_parameter('obstacle_pixels_outside', 48)
        self.declare_parameter('free_pixels_inside',      32)

        def _p(n): return self.get_parameter(n).value

        map_w_m              = float(_p('map_width_m'))
        map_h_m              = float(_p('map_height_m'))
        self._res            = float(_p('resolution'))
        self._origin_x       = float(_p('map_origin_x'))
        self._origin_y       = float(_p('map_origin_y'))
        rate                 = float(_p('publish_rate'))
        self._hfov           = float(_p('camera_hfov'))
        self._img_w          = int(_p('image_width'))
        self._img_h          = int(_p('image_height'))
        self._roi_top        = float(_p('roi_top_frac'))
        self._max_proj       = float(_p('max_proj_m'))
        self._min_proj       = float(_p('min_proj_m'))
        self._fwd_only       = bool(_p('forward_only'))
        self._sample_rows    = int(_p('sample_rows'))
        self._skip_n         = int(_p('process_every_n'))
        self._lethal_px      = int(_p('lethal_band_px'))

        # ── Grid & Optics ───────────────────────────────────────────────────
        self._grid_w = int(round(map_w_m  / self._res))
        self._grid_h = int(round(map_h_m  / self._res))
        self._fx     = (self._img_w / 2.0) / math.tan(self._hfov / 2.0)
        self._fy     = self._fx
        self._cx     = self._img_w  / 2.0
        self._cy     = self._img_h  / 2.0

        self._grid         = np.full(self._grid_w * self._grid_h, -1, dtype=np.int8)
        self._lethal_stamp = np.zeros(self._grid_w * self._grid_h, dtype=np.float64)
        self._decay_sec    = 4.0     # Short decay clears skewed turn walls rapidly while active views refresh
        self._frame_count  = 0

        # ── Initialize Shared Neural Tracker ─────────────────────────────────
        self._nn_backend = 'None'
        self._tracker = self._init_tracker()

        # ── TF ───────────────────────────────────────────────────────────────
        self._tf_buf = tf2_ros.Buffer()
        self._tf_lis = tf2_ros.TransformListener(self._tf_buf, self)

        # ── QoS ──────────────────────────────────────────────────────────────
        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1)

        self._bridge  = CvBridge()
        self._map_pub = self.create_publisher(
            OccupancyGrid, '/perception/road_costmap', latched_qos)
        self._road_mask_pub = self.create_publisher(
            Image, '/perception/road_mask', sensor_qos)
        self._semantic_mask_pub = self.create_publisher(
            Image, '/perception/semantic_mask', sensor_qos)
        self._debug_pub = self.create_publisher(
            Image, '/perception/lane_debug/image', sensor_qos)

        self.create_subscription(
            Image, '/camera/image_raw', self._image_cb, sensor_qos)

        self.create_timer(1.0 / rate, self._publish_costmap)

        self.get_logger().info(
            f'LaneCostmapNode v7 [Curved + LowLight] | backend={self._nn_backend} | '
            f'grid={self._grid_w}×{self._grid_h} @ {self._res}m/cell | '
            f'lethal_band={self._lethal_px}px')

    def _init_tracker(self) -> NeuralLaneTracker:
        """Initializes shared NeuralLaneTracker with OpenVINO / ONNX Runtime."""
        cfg = TrackerConfig(roi_top_frac=self._roi_top)
        model_path = resolve_model_path()
        if not model_path:
            self.get_logger().error('road_segmentation.onnx not found in perception package or workspace')
            return NeuralLaneTracker(cfg=cfg, is_video=True)

        try:
            compiled, out_layer, backend = load_segmentation_engine(model_path)
            self._nn_backend = backend
            self.get_logger().info(f'Loaded model with {backend} from {model_path}')
            return NeuralLaneTracker(compiled, out_layer, cfg=cfg, is_video=True)
        except Exception as e:
            self.get_logger().error(f'Neural model initialization failed: {e}')
            return NeuralLaneTracker(cfg=cfg, is_video=True)

    def _lookup_tf_synced(self, target_frame: str, source_frame: str, stamp_msg):
        if stamp_msg is not None and (stamp_msg.sec > 0 or stamp_msg.nanosec > 0):
            try:
                return self._tf_buf.lookup_transform(
                    target_frame, source_frame, rclpy.time.Time.from_msg(stamp_msg),
                    timeout=rclpy.duration.Duration(seconds=0.05))
            except tf2_ros.TransformException:
                pass
        return self._tf_buf.lookup_transform(
            target_frame, source_frame, rclpy.time.Time(),
            timeout=rclpy.duration.Duration(seconds=0.05))

    def _project(self, u, v, cam_pos, R_map, robot_pos, robot_fwd):
        """Ray-casts image pixel (u, v) into ground (z=0) in map frame."""
        ray_opt = np.array([(u - self._cx) / self._fx,
                            (v - self._cy) / self._fy,
                            1.0], dtype=np.float64)
        ray_map = R_map @ (_R_OPT_TO_LINK @ ray_opt)

        if abs(ray_map[2]) < 1e-4:
            return None
        lam = -cam_pos[2] / ray_map[2]
        if lam <= 0.0:
            return None

        wx = cam_pos[0] + lam * ray_map[0]
        wy = cam_pos[1] + lam * ray_map[1]

        d = math.hypot(wx - cam_pos[0], wy - cam_pos[1])
        if d < self._min_proj or d > self._max_proj:
            return None

        if self._fwd_only:
            if robot_fwd[0] * (wx - robot_pos[0]) + \
               robot_fwd[1] * (wy - robot_pos[1]) < 0.0:
                return None

        col = int((wx - self._origin_x) / self._res)
        row = int((wy - self._origin_y) / self._res)
        if not (0 <= col < self._grid_w and 0 <= row < self._grid_h):
            return None
        return col, row

    def _mark(self, col, row, value):
        idx = row * self._grid_w + col
        if value == 100:
            self._grid[idx] = np.int8(100)
            self._lethal_stamp[idx] = self.get_clock().now().nanoseconds / 1e9
        else:
            self._grid[idx] = np.int8(0)
            self._lethal_stamp[idx] = 0.0

    def _image_cb(self, msg):
        self._frame_count += 1
        if self._frame_count % self._skip_n != 0:
            return

        try:
            frame = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge: {e}')
            return

        res = self._tracker.process_frame(frame)
        fh, fw = frame.shape[:2]
        if fw != self._img_w or fh != self._img_h:
            self._img_w, self._img_h = fw, fh
            self._fx, self._fy, self._cx, self._cy = compute_pinhole_intrinsics(fw, fh, self._hfov)
        roi_y = res['roi_y']
        roi_h = max(1, fh - roi_y)
        drivable_mask = res['corridor_mask']
        has_corridor = res['mode'] != 'NO_ROAD' and res['poly_l'] is not None and res['poly_r'] is not None

        if has_corridor:
            left_profile, right_profile, _ = build_roi_profiles(
                res['poly_l'], res['poly_r'], roi_y, roi_h, fw, res['y_eval_bot']
            )
        else:
            left_profile = np.zeros(roi_h, dtype=np.float32)
            right_profile = np.zeros(roi_h, dtype=np.float32)

        # Publish shared masks so lane_bev_carrot & lane_detection avoid duplicate inference
        try:
            sem_msg = self._bridge.cv2_to_imgmsg(res['pred'], encoding='mono8')
            sem_msg.header = msg.header
            self._semantic_mask_pub.publish(sem_msg)

            road_mask_msg = self._bridge.cv2_to_imgmsg(res['drivable_surface'], encoding='mono8')
            road_mask_msg.header = msg.header
            self._road_mask_pub.publish(road_mask_msg)
        except Exception:
            pass

        if has_corridor:
            try:
                cam_tf = self._lookup_tf_synced('map', 'camera_link', msg.header.stamp)
                rob_tf = self._lookup_tf_synced('map', 'base_link', msg.header.stamp)
            except tf2_ros.TransformException:
                return

            t = cam_tf.transform.translation
            cam_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
            R_cam   = _quat_to_rot(cam_tf.transform.rotation)

            rt = rob_tf.transform.translation
            robot_pos = np.array([rt.x, rt.y], dtype=np.float64)
            R_rob     = _quat_to_rot(rob_tf.transform.rotation)
            robot_fwd = (R_rob @ np.array([1.0, 0.0, 0.0]))[:2]

            step = max(1, roi_h // max(1, self._sample_rows))
            roi_sample_start = min(roi_h - 1, max(0, res['y_eval_top'] - roi_y))
            roi_sample_end = min(roi_h, max(roi_sample_start + 1, res['y_eval_bot'] - roi_y))

            for y_roi in range(roi_sample_start, roi_sample_end, step):
                y_full = float(y_roi + roi_y)
                lx = float(left_profile[y_roi])
                rx = float(right_profile[y_roi])

                for du in range(0, self._lethal_px * 2, 4):
                    cell = self._project(lx - du, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                    if cell:
                        self._mark(cell[0], cell[1], 100)

                for du in range(0, self._lethal_px * 2, 4):
                    cell = self._project(rx + du, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                    if cell:
                        self._mark(cell[0], cell[1], 100)

                inner_lx = lx + self._lethal_px
                inner_rx = rx - self._lethal_px
                if inner_rx > inner_lx:
                    for u in np.arange(inner_lx, inner_rx, 8.0):
                        cell = self._project(u, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                        if cell:
                            self._mark(cell[0], cell[1], 0)

        debug_vis = res['enhanced'].copy()
        if has_corridor:
            green_overlay = np.zeros_like(debug_vis)
            green_overlay[drivable_mask > 0] = [0, 180, 0]
            debug_vis = cv2.addWeighted(debug_vis, 0.8, green_overlay, 0.4, 0)
            debug_vis[res['is_mark']] = [0, 255, 255]

            if len(res['pts_l']) >= 2:
                cv2.polylines(debug_vis, [np.array(res['pts_l'], dtype=np.int32)], False, (255, 0, 0), 2)
            if len(res['pts_r']) >= 2:
                cv2.polylines(debug_vis, [np.array(res['pts_r'], dtype=np.int32)], False, (0, 0, 255), 2)

        cv2.putText(debug_vis, f'LaneCostmap ({res["mode"]}) | {self._nn_backend}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        try:
            dbg_msg = self._bridge.cv2_to_imgmsg(debug_vis, encoding='bgr8')
            dbg_msg.header = msg.header
            self._debug_pub.publish(dbg_msg)
        except Exception:
            pass

    def _publish_costmap(self):
        """Publishes persistent road costmap with safe decay."""
        now = self.get_clock().now().nanoseconds / 1e9
        expired = (
            (self._grid == 100) &
            (self._lethal_stamp > 0) &
            ((now - self._lethal_stamp) > self._decay_sec)
        )
        self._grid[expired] = np.int8(-1)
        self._lethal_stamp[expired] = 0.0

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = self._res
        msg.info.width = self._grid_w
        msg.info.height = self._grid_h
        msg.info.origin.position.x = self._origin_x
        msg.info.origin.position.y = self._origin_y
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = self._grid.tolist()
        self._map_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LaneCostmapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
