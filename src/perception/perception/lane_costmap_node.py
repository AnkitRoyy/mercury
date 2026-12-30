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

import array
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
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import Image

try:
    from lane_memory_msgs.msg import LaneSegment, LaneSegmentArray
except ImportError:
    LaneSegment = None
    LaneSegmentArray = None

from perception.lane_tracker_core import (
    NeuralLaneTracker,
    SRC_EXTRAPOLATED,
    SRC_OBSERVED,
    TrackerConfig,
    _extract_ego_road_roi,
    _extract_marking_tracks,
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


def _robot_pose_from_tf(rob_tf):
    rt = rob_tf.transform.translation
    robot_pos = np.array([rt.x, rt.y], dtype=np.float64)
    R_rob = _quat_to_rot(rob_tf.transform.rotation)
    fwd_xy = (R_rob @ np.array([1.0, 0.0, 0.0]))[:2]
    fwd_norm = max(1e-6, float(math.hypot(fwd_xy[0], fwd_xy[1])))
    robot_fwd = fwd_xy / fwd_norm
    robot_left = np.array([-robot_fwd[1], robot_fwd[0]], dtype=np.float64)
    return robot_pos, robot_fwd, robot_left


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
        self.declare_parameter('max_proj_m',     10.0)
        self.declare_parameter('min_proj_m',      0.3)
        self.declare_parameter('forward_only',    True)

        # Lane marking thresholds & filters
        self.declare_parameter('sample_rows',       8)
        self.declare_parameter('process_every_n',   2)
        self.declare_parameter('lethal_band_px',   20)
        self.declare_parameter('blob_min_aspect',  2.5)
        self.declare_parameter('blob_max_circularity', 0.35)
        self.declare_parameter('blob_min_area',    60)

        # Footprint clearing & wall extension
        self.declare_parameter('use_oriented_footprint_clear', False)
        self.declare_parameter('footprint_front_m',      0.345)
        self.declare_parameter('footprint_rear_m',       0.380)
        self.declare_parameter('footprint_half_width_m', 0.370)
        self.declare_parameter('wall_extend_min_m',      0.80)

        # Local odom lane costmap & Phase 2 lane memory observation mode
        self.declare_parameter('enable_local_costmap',   False)
        self.declare_parameter('enable_lane_memory',     False)
        self.declare_parameter('segment_length_m',       0.25)
        self.declare_parameter('local_map_size_m',       12.0)
        self.declare_parameter('local_resolution',       0.05)
        self.declare_parameter('local_publish_rate',     10.0)
        self.declare_parameter('local_origin_step_m',    1.0)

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
        self._use_oriented_clear = bool(_p('use_oriented_footprint_clear'))
        self._fp_front           = float(_p('footprint_front_m'))
        self._fp_rear            = float(_p('footprint_rear_m'))
        self._fp_half_w          = float(_p('footprint_half_width_m'))
        self._wall_extend_min_m  = float(_p('wall_extend_min_m'))
        self._enable_local       = bool(_p('enable_local_costmap'))
        self._enable_lane_memory = bool(_p('enable_lane_memory'))
        self._segment_len_m      = float(_p('segment_length_m'))
        self._local_size_m       = float(_p('local_map_size_m'))
        self._local_res          = float(_p('local_resolution'))
        local_rate               = float(_p('local_publish_rate'))
        self._local_step_m       = float(_p('local_origin_step_m'))

        # ── Grid & Optics ───────────────────────────────────────────────────
        self._grid_w = int(round(map_w_m  / self._res))
        self._grid_h = int(round(map_h_m  / self._res))
        self._fx     = (self._img_w / 2.0) / math.tan(self._hfov / 2.0)
        self._fy     = self._fx
        self._cx     = self._img_w  / 2.0
        self._cy     = self._img_h  / 2.0

        self._grid         = np.full(self._grid_w * self._grid_h, -1, dtype=np.int8)
        self._lethal_stamp = np.zeros(self._grid_w * self._grid_h, dtype=np.float64)
        self._decay_sec    = 1.0     # Fast decay clears stale/skewed lane walls quickly while active views refresh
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
        self._road_mask_pub = self.create_publisher(
            Image, '/perception/road_mask', sensor_qos)
        self._semantic_mask_pub = self.create_publisher(
            Image, '/perception/semantic_mask', sensor_qos)
        self._debug_pub = self.create_publisher(
            Image, '/perception/lane_debug/image', sensor_qos)

        self.create_subscription(
            Image, '/camera/image_raw', self._image_cb, sensor_qos)

        if self._enable_lane_memory:
            obs_qos = QoSProfile(
                depth=5,
                reliability=ReliabilityPolicy.RELIABLE,
                history=HistoryPolicy.KEEP_LAST)
            if LaneSegmentArray is None:
                raise RuntimeError('lane_memory_msgs not available while enable_lane_memory=True')
            self._obs_pub = self.create_publisher(
                LaneSegmentArray, '/perception/lane_observations', obs_qos)
            self._vis_pub = self.create_publisher(
                OccupancyGrid, '/perception/visibility_mask', obs_qos)
            self._vis_res = 0.10
            self._vis_gw = int(round(self._local_size_m / self._vis_res))
            self._vis_gh = int(round(self._local_size_m / self._vis_res))
            self._map_pub = None
            self._local_map_pub = None
        else:
            self._obs_pub = None
            self._vis_pub = None
            self._map_pub = self.create_publisher(
                OccupancyGrid, '/perception/road_costmap', latched_qos)
            self.create_timer(1.0 / rate, self._publish_costmap)

            if self._enable_local:
                self._local_grid_w = int(round(self._local_size_m / self._local_res))
                self._local_grid_h = int(round(self._local_size_m / self._local_res))
                half_m = 0.5 * self._local_size_m
                self._local_origin_x = math.floor(-half_m / self._local_step_m) * self._local_step_m
                self._local_origin_y = math.floor(-half_m / self._local_step_m) * self._local_step_m
                self._local_grid = np.full(
                    self._local_grid_w * self._local_grid_h, -1, dtype=np.int8)
                self._local_stamp = np.zeros(
                    self._local_grid_w * self._local_grid_h, dtype=np.float64)
                self._local_map_pub = self.create_publisher(
                    OccupancyGrid, '/perception/lane_costmap_local', latched_qos)
                self.create_timer(1.0 / local_rate, self._publish_local_costmap)

        self.get_logger().info(
            f'LaneCostmapNode v7 [Curved + LowLight] | backend={self._nn_backend} | '
            f'grid={self._grid_w}×{self._grid_h} @ {self._res}m/cell | '
            f'lethal_band={self._lethal_px}px')

    def _init_tracker(self) -> NeuralLaneTracker:
        """Initializes shared NeuralLaneTracker with OpenVINO / ONNX Runtime."""
        cfg = TrackerConfig(
            roi_top_frac=self._roi_top,
            coasting_enabled=(not self._enable_lane_memory),
        )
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

    def _project_ground(self, u, v, cam_pos, R_map, robot_pos, robot_fwd):
        """Ray-casts image pixel (u, v) into ground (wx, wy) in map frame."""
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
        return float(wx), float(wy)

    @staticmethod
    def _world_to_cell_in(wx: float, wy: float, ox: float, oy: float,
                          res: float, gw: int, gh: int):
        col = int(math.floor((wx - ox) / res))
        row = int(math.floor((wy - oy) / res))
        if not (0 <= col < gw and 0 <= row < gh):
            return None
        return col, row

    def _world_to_cell(self, wx: float, wy: float):
        return self._world_to_cell_in(
            wx, wy, self._origin_x, self._origin_y, self._res, self._grid_w, self._grid_h)

    def _project(self, u, v, cam_pos, R_map, robot_pos, robot_fwd):
        """Ray-casts image pixel (u, v) into grid (col, row) in map frame."""
        pt = self._project_ground(u, v, cam_pos, R_map, robot_pos, robot_fwd)
        if pt is None:
            return None
        return self._world_to_cell(pt[0], pt[1])

    def _mark_world(self, wx: float, wy: float, value: int):
        cell = self._world_to_cell(wx, wy)
        if cell:
            self._mark(cell[0], cell[1], value)

    def _mark_local_world(self, wx: float, wy: float, value: int):
        cell = self._world_to_cell_in(
            wx, wy, self._local_origin_x, self._local_origin_y,
            self._local_res, self._local_grid_w, self._local_grid_h)
        if cell:
            idx = cell[1] * self._local_grid_w + cell[0]
            if value == 100:
                self._local_grid[idx] = np.int8(100)
                self._local_stamp[idx] = self.get_clock().now().nanoseconds / 1e9
            else:
                self._local_grid[idx] = np.int8(0)
                self._local_stamp[idx] = 0.0

    def _update_local_origin(self, robot_pos: np.ndarray):
        """Quantize local odom origin in 1.0 m steps and shift overlapping lethal cells."""
        half_m = 0.5 * self._local_size_m
        step = self._local_step_m
        new_ox = math.floor((float(robot_pos[0]) - half_m) / step) * step
        new_oy = math.floor((float(robot_pos[1]) - half_m) / step) * step
        if (abs(new_ox - self._local_origin_x) < 1e-9 and
                abs(new_oy - self._local_origin_y) < 1e-9):
            return

        gw, gh, res = self._local_grid_w, self._local_grid_h, self._local_res
        shift_x = int(round((new_ox - self._local_origin_x) / res))
        shift_y = int(round((new_oy - self._local_origin_y) / res))

        new_grid = np.full(gw * gh, -1, dtype=np.int8)
        new_stamp = np.zeros(gw * gh, dtype=np.float64)

        if abs(shift_x) < gw and abs(shift_y) < gh:
            old_x0 = max(0, shift_x)
            old_x1 = min(gw, gw + shift_x)
            new_x0 = max(0, -shift_x)
            new_x1 = new_x0 + (old_x1 - old_x0)

            old_y0 = max(0, shift_y)
            old_y1 = min(gh, gh + shift_y)
            new_y0 = max(0, -shift_y)
            new_y1 = new_y0 + (old_y1 - old_y0)

            src_g = self._local_grid.reshape((gh, gw))[old_y0:old_y1, old_x0:old_x1]
            src_s = self._local_stamp.reshape((gh, gw))[old_y0:old_y1, old_x0:old_x1]
            mask = (src_g == 100)
            dst_g = new_grid.reshape((gh, gw))[new_y0:new_y1, new_x0:new_x1]
            dst_s = new_stamp.reshape((gh, gw))[new_y0:new_y1, new_x0:new_x1]
            dst_g[mask] = np.int8(100)
            dst_s[mask] = src_s[mask]

        self._local_grid = new_grid
        self._local_stamp = new_stamp
        self._local_origin_x = new_ox
        self._local_origin_y = new_oy

    def _clear_robot_footprint(self, robot_pos: np.ndarray,
                               robot_fwd: np.ndarray = None,
                               radius_m: float = 0.80,
                               local: bool = False):
        """Clear lethal lane cells inside the robot's padded footprint so planner starts cleanly."""
        if local:
            grid, stamp = self._local_grid, self._local_stamp
            ox, oy, res = self._local_origin_x, self._local_origin_y, self._local_res
            gw, gh = self._local_grid_w, self._local_grid_h
        else:
            grid, stamp = self._grid, self._lethal_stamp
            ox, oy, res = self._origin_x, self._origin_y, self._res
            gw, gh = self._grid_w, self._grid_h

        rx, ry = float(robot_pos[0]), float(robot_pos[1])
        if self._use_oriented_clear and robot_fwd is not None:
            fn = max(1e-6, float(math.hypot(float(robot_fwd[0]), float(robot_fwd[1]))))
            fx, fy = float(robot_fwd[0]) / fn, float(robot_fwd[1]) / fn
            lx, ly = -fy, fx
            max_r = math.hypot(max(self._fp_front, self._fp_rear), self._fp_half_w)
            col_min = max(0, int(math.floor((rx - max_r - ox) / res)))
            col_max = min(gw - 1, int(math.floor((rx + max_r - ox) / res)))
            row_min = max(0, int(math.floor((ry - max_r - oy) / res)))
            row_max = min(gh - 1, int(math.floor((ry + max_r - oy) / res)))
            for row in range(row_min, row_max + 1):
                dy = (oy + (row + 0.5) * res) - ry
                for col in range(col_min, col_max + 1):
                    dx = (ox + (col + 0.5) * res) - rx
                    fwd = dx * fx + dy * fy
                    lat = dx * lx + dy * ly
                    if -self._fp_rear <= fwd <= self._fp_front and abs(lat) <= self._fp_half_w:
                        idx = row * gw + col
                        if grid[idx] == 100:
                            grid[idx] = np.int8(-1)
                            stamp[idx] = 0.0
            return

        center = self._world_to_cell_in(rx, ry, ox, oy, res, gw, gh)
        if center is None:
            return
        cx, cy = center
        r_cells = int(math.ceil(radius_m / res))
        r_sq = radius_m * radius_m
        for row in range(max(0, cy - r_cells), min(gh, cy + r_cells + 1)):
            dy = (oy + (row + 0.5) * res) - ry
            for col in range(max(0, cx - r_cells), min(gw, cx + r_cells + 1)):
                dx = (ox + (col + 0.5) * res) - rx
                if dx * dx + dy * dy <= r_sq:
                    idx = row * gw + col
                    if grid[idx] == 100:
                        grid[idx] = np.int8(-1)
                        stamp[idx] = 0.0

    def _extend_wall_to_robot(self, pts: list, robot_pos: np.ndarray,
                              robot_fwd: np.ndarray, robot_left: np.ndarray,
                              side_sign: float, mark_fn=None, step_res: float = None):
        """Extend nearest visible lane wall parallel back to wall_extend_min_m ahead of robot."""
        if not pts:
            return
        if mark_fn is None:
            mark_fn = self._mark_world
        if step_res is None:
            step_res = self._res
        min_d = self._wall_extend_min_m
        best = None
        best_fwd = 1e9
        for wx, wy in pts:
            dx = wx - robot_pos[0]
            dy = wy - robot_pos[1]
            fwd = dx * robot_fwd[0] + dy * robot_fwd[1]
            if 0.3 <= fwd < best_fwd:
                lat = dx * robot_left[0] + dy * robot_left[1]
                if lat * side_sign >= min_d:
                    best_fwd = fwd
                    best = lat
        if best is None or best_fwd <= min_d:
            return

        lat_offsets = (0.0, 0.10, 0.20) if step_res >= 0.10 else (0.0, 0.05, 0.10, 0.15, 0.20)
        fwd_d = min_d
        while fwd_d < best_fwd:
            for lat_off in lat_offsets:
                lat_val = best + side_sign * lat_off
                wx = robot_pos[0] + fwd_d * robot_fwd[0] + lat_val * robot_left[0]
                wy = robot_pos[1] + fwd_d * robot_fwd[1] + lat_val * robot_left[1]
                mark_fn(wx, wy, 100)
            fwd_d += step_res

    def _mark(self, col, row, value):
        idx = row * self._grid_w + col
        if value == 100:
            self._grid[idx] = np.int8(100)
            self._lethal_stamp[idx] = self.get_clock().now().nanoseconds / 1e9
        else:
            self._grid[idx] = np.int8(0)
            self._lethal_stamp[idx] = 0.0

    def _project_corridor_into_frame(self, frame_id: str, stamp_msg, local: bool,
                                     res: dict, roi_y: int, roi_h: int, fw: int):
        """Project corridor lane boundaries directly into map or odom grid."""
        try:
            cam_tf = self._lookup_tf_synced(frame_id, 'camera_link', stamp_msg)
            rob_tf = self._lookup_tf_synced(frame_id, 'base_link', stamp_msg)
        except tf2_ros.TransformException:
            return

        t = cam_tf.transform.translation
        cam_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        R_cam = _quat_to_rot(cam_tf.transform.rotation)
        robot_pos, robot_fwd, robot_left = _robot_pose_from_tf(rob_tf)

        if local:
            self._update_local_origin(robot_pos)
            mark_fn, step_res = self._mark_local_world, self._local_res
        else:
            mark_fn, step_res = self._mark_world, self._res

        left_profile = res['left_profile']
        right_profile = res['right_profile']
        valid_rows = res['valid_rows']
        step = max(1, roi_h // max(1, self._sample_rows))
        roi_sample_start = min(roi_h - 1, max(0, res['y_eval_top'] - roi_y))
        roi_sample_end = min(roi_h, max(roi_sample_start + 1, res['y_eval_bot'] - roi_y))

        left_pts = []
        right_pts = []
        for y_roi in range(roi_sample_start, roi_sample_end, step):
            if not valid_rows[y_roi]:
                continue
            y_full = float(y_roi + roi_y)
            lx = float(left_profile[y_roi])
            rx = float(right_profile[y_roi])

            # Skip off-screen clamped image borders so FOV edges don't project a fake V-cone.
            if lx > 2.0:
                for du in range(0, max(4, self._lethal_px // 2), 4):
                    pt = self._project_ground(lx - du, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                    if pt:
                        mark_fn(pt[0], pt[1], 100)
                        if du == 0:
                            left_pts.append(pt)

            if rx < float(fw - 3):
                for du in range(0, max(4, self._lethal_px // 2), 4):
                    pt = self._project_ground(rx + du, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                    if pt:
                        mark_fn(pt[0], pt[1], 100)
                        if du == 0:
                            right_pts.append(pt)

        self._extend_wall_to_robot(
            left_pts, robot_pos, robot_fwd, robot_left,
            side_sign=1.0, mark_fn=mark_fn, step_res=step_res)
        self._extend_wall_to_robot(
            right_pts, robot_pos, robot_fwd, robot_left,
            side_sign=-1.0, mark_fn=mark_fn, step_res=step_res)
        self._clear_robot_footprint(robot_pos, robot_fwd=robot_fwd, local=local)

    def _project_tracks_into_frame(self, frame_id: str, stamp_msg, local: bool,
                                   single_tracks: list, roi_y: int, fw: int):
        """Project single-lane fallback tracks directly into map or odom grid."""
        try:
            cam_tf = self._lookup_tf_synced(frame_id, 'camera_link', stamp_msg)
            rob_tf = self._lookup_tf_synced(frame_id, 'base_link', stamp_msg)
        except tf2_ros.TransformException:
            return

        t = cam_tf.transform.translation
        cam_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        R_cam = _quat_to_rot(cam_tf.transform.rotation)
        robot_pos, robot_fwd, robot_left = _robot_pose_from_tf(rob_tf)

        if local:
            self._update_local_origin(robot_pos)
            mark_fn, step_res = self._mark_local_world, self._local_res
        else:
            mark_fn, step_res = self._mark_world, self._res

        left_pts = []
        right_pts = []
        for tr in single_tracks:
            is_left = tr['x_bot'] < 0.5 * fw
            step = max(1, len(tr['ys']) // max(1, self._sample_rows))
            for idx_t in range(0, len(tr['ys']), step):
                y_full = float(tr['ys'][idx_t] + roi_y)
                if is_left:
                    x_edge = float(tr['x_maxs'][idx_t])
                    if x_edge <= 2.0:
                        continue
                    for du in range(0, max(4, self._lethal_px // 2), 4):
                        pt = self._project_ground(x_edge - du, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                        if pt:
                            mark_fn(pt[0], pt[1], 100)
                            if du == 0:
                                left_pts.append(pt)
                else:
                    x_edge = float(tr['x_mins'][idx_t])
                    if x_edge >= float(fw - 3):
                        continue
                    for du in range(0, max(4, self._lethal_px // 2), 4):
                        pt = self._project_ground(x_edge + du, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                        if pt:
                            mark_fn(pt[0], pt[1], 100)
                            if du == 0:
                                right_pts.append(pt)

        self._extend_wall_to_robot(
            left_pts, robot_pos, robot_fwd, robot_left,
            side_sign=1.0, mark_fn=mark_fn, step_res=step_res)
        self._extend_wall_to_robot(
            right_pts, robot_pos, robot_fwd, robot_left,
            side_sign=-1.0, mark_fn=mark_fn, step_res=step_res)
        self._clear_robot_footprint(robot_pos, robot_fwd=robot_fwd, local=local)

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
        roi_h = max(1, len(res['left_profile']))
        valid_rows = res['valid_rows']
        has_corridor = res['mode'] != 'NO_ROAD' and np.any(valid_rows)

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

        single_tracks = []
        mode_label = res['mode']
        if not has_corridor:
            roi_bot = res.get('roi_bot', fh - 1)
            roi_h_eval = max(1, roi_bot - roi_y + 1)
            ego_road_roi = _extract_ego_road_roi(res['drivable_surface'][roi_y:roi_bot + 1, :])
            if np.any(ego_road_roi):
                road_dil = cv2.dilate(ego_road_roi, np.ones((5, 11), np.uint8)) > 0
                is_mark_roi = res['is_mark'][roi_y:roi_bot + 1, :] & road_dil
                single_tracks = _extract_marking_tracks(is_mark_roi, fw, roi_h_eval)
            if single_tracks:
                mode_label = 'SINGLE_LANE'

        if self._enable_lane_memory:
            self._publish_lane_observations_and_visibility(
                msg.header.stamp, frame, res, roi_y, roi_h, fw, has_corridor, single_tracks)
        elif has_corridor:
            self._project_corridor_into_frame('map', msg.header.stamp, False, res, roi_y, roi_h, fw)
            if self._enable_local:
                self._project_corridor_into_frame('odom', msg.header.stamp, True, res, roi_y, roi_h, fw)
        elif single_tracks:
            self._project_tracks_into_frame('map', msg.header.stamp, False, single_tracks, roi_y, fw)
            if self._enable_local:
                self._project_tracks_into_frame('odom', msg.header.stamp, True, single_tracks, roi_y, fw)

        debug_vis = frame.copy()
        if has_corridor:
            corridor_mask = res['corridor_mask'] > 0
            if np.any(corridor_mask):
                green_overlay = np.zeros_like(debug_vis)
                green_overlay[corridor_mask] = (0, 200, 0)
                blended = cv2.addWeighted(debug_vis, 0.65, green_overlay, 0.35, 0)
                debug_vis[corridor_mask] = blended[corridor_mask]
            debug_vis[res['is_mark']] = (255, 255, 0)

            if len(res['pts_l']) >= 2:
                cv2.polylines(debug_vis, [np.array(res['pts_l'], dtype=np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA)
            if len(res['pts_r']) >= 2:
                cv2.polylines(debug_vis, [np.array(res['pts_r'], dtype=np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA)
        elif single_tracks:
            debug_vis[res['is_mark']] = (255, 255, 0)
            for tr in single_tracks:
                pts_tr = [(int(round(x)), int(round(y + roi_y))) for x, y in zip(tr['x_mids'], tr['ys'])]
                if len(pts_tr) >= 2:
                    cv2.polylines(debug_vis, [np.array(pts_tr, dtype=np.int32)], False, (0, 165, 255), 2, cv2.LINE_AA)

        cv2.putText(debug_vis, f'LaneCostmap ({mode_label}) | {self._nn_backend}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        try:
            dbg_msg = self._bridge.cv2_to_imgmsg(debug_vis, encoding='bgr8')
            dbg_msg.header = msg.header
            self._debug_pub.publish(dbg_msg)
        except Exception:
            pass

    def _expire_and_build_grid_msg(self, grid: np.ndarray, stamp: np.ndarray,
                                   frame_id: str, res: float, gw: int, gh: int,
                                   ox: float, oy: float) -> OccupancyGrid:
        now = self.get_clock().now().nanoseconds / 1e9
        expired = (
            (grid == 100) &
            (stamp > 0) &
            ((now - stamp) > self._decay_sec)
        )
        grid[expired] = np.int8(-1)
        stamp[expired] = 0.0

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = frame_id
        msg.info.resolution = res
        msg.info.width = gw
        msg.info.height = gh
        msg.info.origin.position.x = ox
        msg.info.origin.position.y = oy
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', grid.tobytes())
        return msg

    def _publish_costmap(self):
        """Publishes persistent road costmap with safe decay and robot-footprint clearing."""
        try:
            rob_tf = self._tf_buf.lookup_transform(
                'map', 'base_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            robot_pos, robot_fwd, _ = _robot_pose_from_tf(rob_tf)
            self._clear_robot_footprint(
                robot_pos, robot_fwd=robot_fwd, radius_m=0.80)
        except tf2_ros.TransformException:
            pass

        msg = self._expire_and_build_grid_msg(
            self._grid, self._lethal_stamp, 'map',
            self._res, self._grid_w, self._grid_h, self._origin_x, self._origin_y)
        self._map_pub.publish(msg)

    def _publish_local_costmap(self):
        """Publishes rolling 10 Hz local odom lane costmap with decay and footprint clearing."""
        try:
            rob_tf = self._tf_buf.lookup_transform(
                'odom', 'base_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            robot_pos, robot_fwd, _ = _robot_pose_from_tf(rob_tf)
            self._update_local_origin(robot_pos)
            self._clear_robot_footprint(
                robot_pos, robot_fwd=robot_fwd, radius_m=0.80, local=True)
        except tf2_ros.TransformException:
            pass

        msg = self._expire_and_build_grid_msg(
            self._local_grid, self._local_stamp, 'odom',
            self._local_res, self._local_grid_w, self._local_grid_h,
            self._local_origin_x, self._local_origin_y)
        self._local_map_pub.publish(msg)

    @staticmethod
    def _sample_mark_conf(mark_prob, px: float, py: float, fw: int, fh: int) -> float:
        if mark_prob is None:
            return 0.70
        x0 = max(0, int(round(px)) - 3)
        x1 = min(fw, int(round(px)) + 4)
        y0 = max(0, int(round(py)) - 1)
        y1 = min(fh, int(round(py)) + 2)
        if x1 <= x0 or y1 <= y0:
            return 0.70
        return float(np.clip(np.mean(mark_prob[y0:y1, x0:x1]), 0.0, 1.0))

    def _points_to_segments(self, pts_meta: list, side: int) -> list:
        """Split ordered (wx, wy, source, conf) samples into ~segment_len_m LaneSegments."""
        if len(pts_meta) < 2:
            if len(pts_meta) == 1:
                wx, wy, src, conf = pts_meta[0]
                seg = LaneSegment()
                seg.side = int(side)
                seg.source = int(src)
                seg.start = Point(x=wx, y=wy, z=0.0)
                seg.end = Point(x=wx, y=wy, z=0.0)
                seg.confidence = float(conf)
                return [seg]
            return []

        segments = []
        anchor = pts_meta[0]
        confs = [anchor[3]]
        cur_src = anchor[2]
        prev = anchor
        for pt in pts_meta[1:]:
            wx, wy, src, conf = pt
            dist = math.hypot(wx - anchor[0], wy - anchor[1])
            if src != cur_src or dist >= self._segment_len_m:
                end_pt = pt if (prev is anchor and src == cur_src) else prev
                if end_pt is not anchor:
                    seg = LaneSegment()
                    seg.side = int(side)
                    seg.source = int(cur_src)
                    seg.start = Point(x=anchor[0], y=anchor[1], z=0.0)
                    seg.end = Point(x=end_pt[0], y=end_pt[1], z=0.0)
                    seg.confidence = float(np.mean(confs))
                    segments.append(seg)
                anchor = pt if (src != cur_src or end_pt is pt) else prev
                confs = [conf]
                cur_src = src
            else:
                confs.append(conf)
            prev = pt
        if prev is not anchor or len(segments) == 0:
            seg = LaneSegment()
            seg.side = int(side)
            seg.source = int(cur_src)
            seg.start = Point(x=anchor[0], y=anchor[1], z=0.0)
            seg.end = Point(x=prev[0], y=prev[1], z=0.0)
            seg.confidence = float(np.mean(confs))
            segments.append(seg)
        return segments

    def _publish_lane_observations_and_visibility(
        self, stamp_msg, frame, res: dict, roi_y: int, roi_h: int, fw: int,
        has_corridor: bool, single_tracks: list,
    ):
        try:
            cam_tf = self._lookup_tf_synced('odom', 'camera_link', stamp_msg)
            rob_tf = self._lookup_tf_synced('odom', 'base_link', stamp_msg)
        except tf2_ros.TransformException:
            return

        t = cam_tf.transform.translation
        cam_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        R_cam = _quat_to_rot(cam_tf.transform.rotation)
        robot_pos, robot_fwd, robot_left = _robot_pose_from_tf(rob_tf)
        fh = frame.shape[0]
        mark_prob = res.get('mark_prob')

        left_meta = []
        right_meta = []
        if has_corridor:
            left_profile = res['left_profile']
            right_profile = res['right_profile']
            valid_rows = res['valid_rows']
            left_src = res.get('left_source')
            right_src = res.get('right_source')
            step = max(1, roi_h // max(1, self._sample_rows))
            roi_sample_start = min(roi_h - 1, max(0, res['y_eval_top'] - roi_y))
            roi_sample_end = min(roi_h, max(roi_sample_start + 1, res['y_eval_bot'] - roi_y))

            for y_roi in range(roi_sample_start, roi_sample_end, step):
                if not valid_rows[y_roi]:
                    continue
                y_full = float(y_roi + roi_y)
                lx = float(left_profile[y_roi])
                rx = float(right_profile[y_roi])
                if lx > 2.0:
                    pt = self._project_ground(lx, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                    if pt:
                        src = int(left_src[y_roi]) if left_src is not None else SRC_OBSERVED
                        conf = self._sample_mark_conf(mark_prob, lx, y_full, fw, fh)
                        left_meta.append((pt[0], pt[1], src, conf))
                if rx < float(fw - 3):
                    pt = self._project_ground(rx, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                    if pt:
                        src = int(right_src[y_roi]) if right_src is not None else SRC_OBSERVED
                        conf = self._sample_mark_conf(mark_prob, rx, y_full, fw, fh)
                        right_meta.append((pt[0], pt[1], src, conf))
        elif single_tracks:
            for tr in single_tracks:
                is_left = tr['x_bot'] < 0.5 * fw
                step = max(1, len(tr['ys']) // max(1, self._sample_rows))
                for idx_t in range(0, len(tr['ys']), step):
                    y_full = float(tr['ys'][idx_t] + roi_y)
                    x_edge = float(tr['x_maxs'][idx_t] if is_left else tr['x_mins'][idx_t])
                    if (is_left and x_edge <= 2.0) or ((not is_left) and x_edge >= float(fw - 3)):
                        continue
                    pt = self._project_ground(x_edge, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                    if pt:
                        conf = self._sample_mark_conf(mark_prob, x_edge, y_full, fw, fh)
                        target = left_meta if is_left else right_meta
                        target.append((pt[0], pt[1], SRC_OBSERVED, conf))

        # Add optional short wall extension back to wall_extend_min_m marked as EXTRAPOLATED
        for side_meta, side_sign in ((left_meta, 1.0), (right_meta, -1.0)):
            obs_pts = [(p[0], p[1]) for p in side_meta if p[2] == SRC_OBSERVED]
            if not obs_pts:
                continue
            best = None
            best_fwd = 1e9
            for wx, wy in obs_pts:
                dx = wx - robot_pos[0]
                dy = wy - robot_pos[1]
                fwd = dx * robot_fwd[0] + dy * robot_fwd[1]
                if 0.3 <= fwd < best_fwd:
                    lat = dx * robot_left[0] + dy * robot_left[1]
                    if lat * side_sign >= self._wall_extend_min_m:
                        best_fwd = fwd
                        best = (lat, wx, wy)
            if best is not None and best_fwd > self._wall_extend_min_m:
                lat_val, bx, by = best
                sx = robot_pos[0] + self._wall_extend_min_m * robot_fwd[0] + lat_val * robot_left[0]
                sy = robot_pos[1] + self._wall_extend_min_m * robot_fwd[1] + lat_val * robot_left[1]
                side_meta.append((sx, sy, SRC_EXTRAPOLATED, 0.5))
                side_meta.append((bx, by, SRC_EXTRAPOLATED, 0.5))

        # Build and publish clear-visibility mask BEFORE observations so lane_memory_node
        # evaluates clear-view Bayesian evidence against the current frame (not stale frame k-1).
        half_m = 0.5 * self._local_size_m
        vox = math.floor((robot_pos[0] - half_m) / self._local_step_m) * self._local_step_m
        voy = math.floor((robot_pos[1] - half_m) / self._local_step_m) * self._local_step_m
        vis_grid = np.zeros((self._vis_gh, self._vis_gw), dtype=np.uint8)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if float(res.get('luma', 0.0)) >= 6.0 and cam_pos[2] > 0.05:
            us = np.arange(0, fw, 8, dtype=np.float64)
            vs = np.arange(roi_y, fh, 8, dtype=np.float64)
            uu, vv = np.meshgrid(us, vs)
            ui = uu.astype(np.int32)
            vi = vv.astype(np.int32)
            clear_px = gray[vi, ui] < 248
            if np.any(clear_px):
                u_f = uu[clear_px]
                v_f = vv[clear_px]
                rays_opt = np.vstack([
                    (u_f - self._cx) / self._fx,
                    (v_f - self._cy) / self._fy,
                    np.ones_like(u_f),
                ])
                rays_odom = R_cam @ (_R_OPT_TO_LINK @ rays_opt)
                valid_z = np.abs(rays_odom[2]) >= 1e-4
                if np.any(valid_z):
                    rays_odom = rays_odom[:, valid_z]
                    lam = -cam_pos[2] / rays_odom[2]
                    pos_lam = lam > 0.0
                    if np.any(pos_lam):
                        rays_odom = rays_odom[:, pos_lam]
                        lam = lam[pos_lam]
                        wx = cam_pos[0] + lam * rays_odom[0]
                        wy = cam_pos[1] + lam * rays_odom[1]
                        d = np.hypot(wx - cam_pos[0], wy - cam_pos[1])
                        in_range = (d >= self._min_proj) & (d <= self._max_proj)
                        if self._fwd_only:
                            in_range &= (
                                robot_fwd[0] * (wx - robot_pos[0])
                                + robot_fwd[1] * (wy - robot_pos[1]) >= 0.0
                            )
                        wx = wx[in_range]
                        wy = wy[in_range]
                        cols = np.floor((wx - vox) / self._vis_res).astype(np.int32)
                        rows = np.floor((wy - voy) / self._vis_res).astype(np.int32)
                        in_grid = (cols >= 0) & (cols < self._vis_gw) & (rows >= 0) & (rows < self._vis_gh)
                        vis_grid[rows[in_grid], cols[in_grid]] = 100
                        vis_grid = cv2.dilate(vis_grid, np.ones((3, 3), np.uint8))

        vis_msg = OccupancyGrid()
        vis_msg.header.stamp = stamp_msg
        vis_msg.header.frame_id = 'odom'
        vis_msg.info.resolution = self._vis_res
        vis_msg.info.width = self._vis_gw
        vis_msg.info.height = self._vis_gh
        vis_msg.info.origin.position.x = vox
        vis_msg.info.origin.position.y = voy
        vis_msg.info.origin.orientation.w = 1.0
        vis_msg.data = array.array('b', vis_grid.astype(np.int8).tobytes())
        self._vis_pub.publish(vis_msg)

        obs_msg = LaneSegmentArray()
        obs_msg.header.stamp = stamp_msg
        obs_msg.header.frame_id = 'odom'
        obs_msg.segments.extend(self._points_to_segments(left_meta, LaneSegment.LEFT))
        obs_msg.segments.extend(self._points_to_segments(right_meta, LaneSegment.RIGHT))
        self._obs_pub.publish(obs_msg)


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
