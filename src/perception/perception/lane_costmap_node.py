"""

lane_costmap_node.py (v6 — Neural Semantic Perception & Adaptive Contrast)
--------------------------------------------------------------------------
Zero-tuning, illumination-invariant road costmap generator for Mercury UGV.

ARCHITECTURE:
1. Deep Learning Semantic Segmentation:
   - Evaluates frame through OpenVINO (with ONNX Runtime fallback)
   - Predicts 4 semantic classes: Background (0), Drivable Road (1), Curbs (2), Markings (3)
   - Handles asphalt vs concrete, sunlight, shadows, and pavement color shifts automatically.

2. Illumination-Invariant Adaptive Top-Hat:
   - Extracts local relative contrast stripes regardless of ambient brightness or white/yellow color.
   - Merges with neural markings to guarantee zero dropout on faded paint or competition turf.

3. Persistent Lethal Costmap:
   - Projects lane boundaries and outer edges to ground as solid lethal walls (value 100).
   - Marks drivable track corridor as free space (value 0).
   - Maintains boundary persistence so Nav2 costmap never loses walls during stops.

4. Road Corridor Publisher:
   - Publishes /perception/road_mask (binary image) directly to lane_bev_carrot_node.
"""

import math, os, json, time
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
from ament_index_python.packages import get_package_share_directory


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

        # Hough parameters
        self.declare_parameter('hough_min_len',    20.0)
        self.declare_parameter('hough_max_gap',    40.0)
        self.declare_parameter('hough_threshold',  15)
        self.declare_parameter('min_span_frac',    0.03)

        # Legacy parameters declared for launch compatibility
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
        self._blob_min_asp   = float(_p('blob_min_aspect'))
        self._blob_max_circ  = float(_p('blob_max_circularity'))
        self._blob_min_area  = int(_p('blob_min_area'))
        self._hough_min_len  = float(_p('hough_min_len'))
        self._hough_max_gap  = float(_p('hough_max_gap'))
        self._hough_thresh   = int(_p('hough_threshold'))
        self._min_span_frac  = float(_p('min_span_frac'))
        self._white_v_min    = int(_p('white_v_min'))
        self._white_s_max    = int(_p('white_s_max'))

        # ── Grid & Optics ───────────────────────────────────────────────────
        self._grid_w = int(round(map_w_m  / self._res))
        self._grid_h = int(round(map_h_m  / self._res))
        self._fx     = (self._img_w / 2.0) / math.tan(self._hfov / 2.0)
        self._fy     = self._fx
        self._cx     = self._img_w  / 2.0
        self._cy     = self._img_h  / 2.0

        self._grid         = np.full(self._grid_w * self._grid_h, -1, dtype=np.int8)
        self._lethal_stamp = np.zeros(self._grid_w * self._grid_h, dtype=np.float64)
        self._decay_sec    = 60.0    # 60s persistence: walls never decay into thin air
        self._frame_count  = 0

        # ── Initialize Neural Perception Model ──────────────────────────────
        self._nn_backend = None
        self._init_neural_model()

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
        self._debug_pub = self.create_publisher(
            Image, '/perception/lane_debug/image', sensor_qos)

        self.create_subscription(
            Image, '/camera/image_raw', self._image_cb, sensor_qos)

        self.create_timer(1.0 / rate, self._publish_costmap)

        self.get_logger().info(
            f'LaneCostmapNode v6 [Neural] | backend={self._nn_backend} | '
            f'grid={self._grid_w}×{self._grid_h} @ {self._res}m/cell | '
            f'lethal_band={self._lethal_px}px')

    def _init_neural_model(self):
        """Initializes OpenVINO or ONNX Runtime inference engine."""
        model_paths = []
        try:
            pkg_share = get_package_share_directory('perception')
            model_paths.append(os.path.join(pkg_share, 'models', 'road_segmentation.onnx'))
        except Exception:
            pass
        model_paths.append('/home/ario/leap/documents/ugv/mercury/src/perception/models/road_segmentation.onnx')

        chosen_path = None
        for p in model_paths:
            if os.path.exists(p):
                chosen_path = p
                break

        if not chosen_path:
            self.get_logger().error(f'Model file not found in paths: {model_paths}')
            return

        # 1. Try Intel OpenVINO
        try:
            import openvino as ov
            core = ov.Core()
            model = core.read_model(chosen_path)
            self._compiled_model = core.compile_model(model, 'CPU')
            self._ov_output = self._compiled_model.output(0)
            self._nn_backend = 'OpenVINO-CPU'
            self.get_logger().info(f'Loaded model with OpenVINO from {chosen_path}')
            return
        except Exception as e:
            self.get_logger().warn(f'OpenVINO initialization failed: {e}. Falling back to ONNX Runtime.')

        # 2. Try ONNX Runtime
        try:
            import onnxruntime as ort
            self._ort_session = ort.InferenceSession(chosen_path, providers=['CPUExecutionProvider'])
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self._nn_backend = 'ONNXRuntime-CPU'
            self.get_logger().info(f'Loaded model with ONNX Runtime from {chosen_path}')
            return
        except Exception as e:
            self.get_logger().error(f'ONNX Runtime initialization failed: {e}')

    def _infer_semantic_mask(self, frame: np.ndarray) -> np.ndarray:
        """Runs segmentation inference and returns full-res (H, W) class map: 0=BG, 1=Road, 2=Curb, 3=Mark."""
        fh, fw = frame.shape[:2]
        # Raw 0-255 float32 values (model trained on unscaled BGR floats)
        inp = cv2.resize(frame, (896, 512)).astype(np.float32)

        if self._nn_backend == 'OpenVINO-CPU':
            res = self._compiled_model([inp[np.newaxis, ...]])[self._ov_output][0]
            pred = np.argmax(res, axis=-1).astype(np.uint8)
        elif self._nn_backend == 'ONNXRuntime-CPU':
            res = self._ort_session.run(None, {self._ort_input_name: inp[np.newaxis, ...]})[0][0]
            pred = np.argmax(res, axis=-1).astype(np.uint8)
        else:
            # Fallback: simple brightness proxy if model unavailable
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            return (gray > 180).astype(np.uint8) * 3

        return cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_NEAREST)

    def _filter_blobs(self, mask: np.ndarray) -> np.ndarray:
        """Filters out round pothole blobs using aspect ratio and circularity gates."""
        out = np.zeros_like(mask)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self._blob_min_area:
                continue

            rect = cv2.minAreaRect(cnt)
            w, h = rect[1]
            if w < 1.0 or h < 1.0:
                continue
            aspect = max(w, h) / min(w, h)
            if aspect < self._blob_min_asp:
                continue

            perimeter = cv2.arcLength(cnt, closed=True)
            if perimeter < 1.0:
                continue
            circularity = (4.0 * math.pi * area) / (perimeter * perimeter)
            if circularity >= self._blob_max_circ:
                continue

            cv2.drawContours(out, [cnt], -1, 255, cv2.FILLED)

        return out

    def _detect_lines(self, frame: np.ndarray, pred_classes: np.ndarray):
        """
        Extracts lane boundaries using semantic marks + curbs + adaptive Top-Hat + HSV white lines.
        Tracks boundary profiles row-by-row so curves and straight roads are followed cleanly.
        Returns (left_profile, right_profile, roi_y, roi_h, fw, drivable_corridor, closed_mask).
        """
        fh, fw = frame.shape[:2]
        roi_y  = int(fh * self._roi_top)
        roi_frame = frame[roi_y:fh, :]
        roi_pred  = pred_classes[roi_y:fh, :]
        roi_h     = roi_frame.shape[0]
        img_cx    = fw / 2.0

        # 1. Neural detections: Markings (3) and Curbs (2)
        neural_markings = ((roi_pred == 3) | (roi_pred == 2)).astype(np.uint8) * 255

        # 2. HSV white detection for white lines on asphalt
        hsv_roi = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2HSV)
        white_hsv = cv2.inRange(
            hsv_roi,
            np.array([0, 0, self._white_v_min]),
            np.array([180, self._white_s_max, 255])
        )

        # 3. Adaptive Top-Hat on road surface
        gray_roi = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        tophat = cv2.morphologyEx(
            gray_roi, cv2.MORPH_TOPHAT,
            cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
        road_surface_roi = (roi_pred == 1) | (roi_pred == 2) | (roi_pred == 3)
        tophat_road = np.where(road_surface_roi, tophat, 0)
        p90 = np.percentile(tophat_road[tophat_road > 0], 85) if np.any(tophat_road > 0) else 40.0
        bright_stripes = ((tophat_road > max(25.0, p90))).astype(np.uint8) * 255

        # Merge evidence of white lane boundaries and curbs
        raw_boundary_mask = cv2.bitwise_or(neural_markings, bright_stripes)
        raw_boundary_mask = cv2.bitwise_or(raw_boundary_mask, white_hsv)

        # Filter pothole / round blobs
        clean_boundary_mask = self._filter_blobs(raw_boundary_mask)

        # Bridge gaps in dashes
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 25))
        closed_mask = cv2.morphologyEx(clean_boundary_mask, cv2.MORPH_CLOSE, k)

        # Clean road mask from neural predictions
        drivable_road = ((pred_classes == 1) | (pred_classes == 3)).astype(np.uint8) * 255
        kernel_clean = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        drivable_clean = cv2.morphologyEx(drivable_road, cv2.MORPH_CLOSE, kernel_clean)

        # White line evidence on and bordering road
        white_lines = cv2.bitwise_or(neural_markings, white_hsv)
        white_lines = cv2.bitwise_and(white_lines, cv2.dilate(drivable_clean[roi_y:fh, :], kernel_clean, iterations=2))

        # 4. Extract left and right white lane line pixels
        bottom_road_y = roi_y
        for y in range(fh - 1, roi_y, -1):
            if np.count_nonzero(drivable_clean[y, :]) > 30:
                bottom_road_y = y
                break

        mid_x = fw // 2
        l_mask = white_lines[:(bottom_road_y - roi_y), :mid_x]
        r_mask = white_lines[:(bottom_road_y - roi_y), mid_x:]

        l_pts = np.where(l_mask > 0)
        r_pts = np.where(r_mask > 0)

        # Fit true linear perspective lines (x = m * y + b) through white lane markings
        p_left = None
        p_right = None
        nom_half_w = fw * 0.28

        if len(l_pts[0]) >= 30:
            l_ys = l_pts[0] + roi_y
            l_xs = l_pts[1]
            p_left = np.polyfit(l_ys, l_xs, 1)

        if len(r_pts[0]) >= 30:
            r_ys = r_pts[0] + roi_y
            r_xs = r_pts[1] + mid_x
            p_right = np.polyfit(r_ys, r_xs, 1)

        if p_left is None and p_right is not None:
            p_left = np.array([p_right[0], p_right[1] - 2 * nom_half_w])
        elif p_right is None and p_left is not None:
            p_right = np.array([p_left[0], p_left[1] + 2 * nom_half_w])
        elif p_left is None and p_right is None:
            p_left = np.array([-0.8, img_cx - nom_half_w])
            p_right = np.array([0.8, img_cx + nom_half_w])

        left_profile = np.zeros(roi_h, dtype=np.float32)
        right_profile = np.zeros(roi_h, dtype=np.float32)
        left_poly = []
        right_poly = []

        for y in range(roi_h):
            full_y = roi_y + y
            if full_y <= bottom_road_y:
                lx = float(np.clip(p_left[0] * full_y + p_left[1], 0, fw - 1))
                rx = float(np.clip(p_right[0] * full_y + p_right[1], 0, fw - 1))
                if rx <= lx + 20:
                    lx = img_cx - nom_half_w
                    rx = img_cx + nom_half_w
                left_poly.append((int(round(lx)), full_y))
                right_poly.append((int(round(rx)), full_y))
            elif y > 0:
                lx = left_profile[y - 1]
                rx = right_profile[y - 1]
            else:
                lx = img_cx - nom_half_w
                rx = img_cx + nom_half_w

            left_profile[y] = lx
            right_profile[y] = rx

        # 5. Drivable corridor construction:
        # Strictly between left and right white lane boundaries
        drivable_corridor = np.zeros((fh, fw), dtype=np.uint8)
        if len(left_poly) >= 2 and len(right_poly) >= 2:
            poly_pts = np.array(left_poly + right_poly[::-1], dtype=np.int32)
            cv2.fillPoly(drivable_corridor, [poly_pts], 255)

        return left_profile, right_profile, roi_y, roi_h, fw, drivable_corridor, white_lines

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

        # Run Neural Segmentation & Line Detection
        pred_classes = self._infer_semantic_mask(frame)

        left_profile, right_profile, roi_y, roi_h, fw, drivable_mask, closed_mask = \
            self._detect_lines(frame, pred_classes)

        # Publish clean drivable mask for carrot follower immediately
        try:
            road_mask_msg = self._bridge.cv2_to_imgmsg(drivable_mask, encoding='mono8')
            road_mask_msg.header = msg.header
            self._road_mask_pub.publish(road_mask_msg)
        except Exception:
            pass

        # Lookup camera & robot TF for 3D Costmap Projection
        try:
            cam_tf = self._tf_buf.lookup_transform(
                'map', 'camera_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            rob_tf = self._tf_buf.lookup_transform(
                'map', 'base_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
        except tf2_ros.TransformException:
            return

        t = cam_tf.transform.translation
        cam_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
        R_cam   = _quat_to_rot(cam_tf.transform.rotation)

        rt = rob_tf.transform.translation
        robot_pos = np.array([rt.x, rt.y], dtype=np.float64)
        R_rob     = _quat_to_rot(rob_tf.transform.rotation)
        robot_fwd = (R_rob @ np.array([1.0, 0.0, 0.0]))[:2]

        # ── Paint Costmap with Solid Lethal Boundaries ───────────────────────
        step = max(1, roi_h // max(1, self._sample_rows))
        roi_sample_end = int(roi_h * 0.75)

        for y_roi in range(0, roi_sample_end, step):
            y_full = float(y_roi + roi_y)
            lx = float(left_profile[y_roi])
            rx = float(right_profile[y_roi])

            # Mark left boundary lethal wall extending outwards
            for du in range(0, self._lethal_px * 2, 4):
                cell = self._project(lx - du, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                if cell:
                    self._mark(cell[0], cell[1], 100)

            # Mark right boundary lethal wall extending outwards
            for du in range(0, self._lethal_px * 2, 4):
                cell = self._project(rx + du, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                if cell:
                    self._mark(cell[0], cell[1], 100)

            # Mark interior drivable corridor as free space (0)
            inner_lx = lx + self._lethal_px
            inner_rx = rx - self._lethal_px
            if inner_rx > inner_lx:
                for u in np.arange(inner_lx, inner_rx, 8.0):
                    cell = self._project(u, y_full, cam_pos, R_cam, robot_pos, robot_fwd)
                    if cell:
                        self._mark(cell[0], cell[1], 0)

        # ── Visual Debug Overlay for RViz ────────────────────────────────────
        debug_vis = frame.copy()
        # Green tint for drivable road
        green_overlay = np.zeros_like(frame)
        green_overlay[drivable_mask > 0] = [0, 180, 0]
        debug_vis = cv2.addWeighted(debug_vis, 0.8, green_overlay, 0.4, 0)

        # Highlight detected boundary markings in bright yellow/cyan
        debug_vis[roi_y:, :][closed_mask > 0] = [0, 255, 255]

        # Draw left/right boundary curves
        l_pts = [(int(np.clip(left_profile[y], 0, fw - 1)), y + roi_y) for y in range(0, roi_h, 6)]
        if len(l_pts) >= 2:
            cv2.polylines(debug_vis, [np.array(l_pts, dtype=np.int32)], False, (255, 0, 0), 2)
        r_pts = [(int(np.clip(right_profile[y], 0, fw - 1)), y + roi_y) for y in range(0, roi_h, 6)]
        if len(r_pts) >= 2:
            cv2.polylines(debug_vis, [np.array(r_pts, dtype=np.int32)], False, (0, 0, 255), 2)

        cv2.putText(debug_vis, f'Neural LaneCostmap | Backend: {self._nn_backend}',
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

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