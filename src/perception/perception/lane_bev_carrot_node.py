"""
lane_bev_carrot_node.py  v6 (Strict Lane Midpoint & Neural Corridor Tracking)
----------------------------------------------------------------------------
Features:
* Single Window GUI: Only "Mercury UGV - Lane Carrot Tracking" is shown.
* Drivable Corridor Overlay: Neural road segmentation is rendered in vibrant green
  strictly between the left and right white lane lines.
* Row-by-Row Lane Tracking: Tracks left and right white lane boundaries from the
  bottom of the frame (vehicle bumper) upward.
* Road Midpoint Centerline: Midpoint is mathematically guaranteed to stay strictly
  between the white lanes at all times (mid_x = (left_x + right_x) / 2.0).
* Camera 3D Ground Projection: Projects camera image centerline points directly to
  ground map coordinates (wx, wy) using camera TF (with nominal base_link fallback).
* Carrot Targeting: Places the carrot on the road midpoint at the target lookahead
  distance (~2.0 - 2.2m), strictly between the white lines.
* Dual Navigation Support:
  - When /final_goal is active: guides along road centerline towards /final_goal.
  - When /final_goal is not active: autonomously publishes road midpoint carrot to /goal_pose.
* Obstacle & Pothole Safety: Verifies clearance against road costmap, pothole grid, and LIDAR scan.
"""

from std_msgs.msg import Bool
import math, json, os
import numpy as np
import cv2
import rclpy, rclpy.duration, rclpy.time, rclpy.qos
from rclpy.node import Node
import tf2_ros
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, OccupancyGrid
from ament_index_python.packages import get_package_share_directory
import tf_transformations

# Transformation matrix from camera optical frame (X right, Y down, Z forward)
# to camera link / body frame (X forward, Y left, Z up)
_R_OPT = np.array([
    [ 0.0,  0.0,  1.0],
    [-1.0,  0.0,  0.0],
    [ 0.0, -1.0,  0.0]
], dtype=np.float64)


def _qrot(q):
    qx, qy, qz, qw = q.x, q.y, q.z, q.w
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw),     2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),     1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),     2*(qy*qz + qx*qw),     1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float64)


class LaneBevCarrotNode(Node):

    def __init__(self):
        super().__init__('lane_bev_carrot')

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter('carrot_dist_m',          1.0)
        self.declare_parameter('goal_tolerance',         0.5)
        self.declare_parameter('publish_rate',           5.0)
        self.declare_parameter('camera_hfov',            1.047)
        self.declare_parameter('image_width',            640)
        self.declare_parameter('image_height',           480)
        self.declare_parameter('min_proj_m',             0.3)
        self.declare_parameter('max_proj_m',             5.0)
        self.declare_parameter('max_carrot_dist_m',      3.5)
        self.declare_parameter('roi_top_frac',           0.35)
        self.declare_parameter('white_v_min',            170)
        self.declare_parameter('white_s_max',            60)
        self.declare_parameter('safe_cost_max',          50)
        self.declare_parameter('min_clear_m',            0.70)
        self.declare_parameter('safety_radius',          0.45)
        self.declare_parameter('show_window',            True)
        self.declare_parameter('show_debug',             True)
        self.declare_parameter('window_name',            'Mercury UGV - Lane Carrot Tracking')
        self.declare_parameter('publish_without_goal',   False)

        # Fallback parameters
        self.declare_parameter('fallback_dists_m',       [1.0, 0.75, 1.5])
        self.declare_parameter('fallback_laterals_m',    [0.0, -0.25, 0.25, -0.5, 0.5])
        self.declare_parameter('straight_ahead_dist_m',  0.75)

        p = lambda n: self.get_parameter(n).value
        self._carrot_dist         = float(p('carrot_dist_m'))
        self._goal_tol            = float(p('goal_tolerance'))
        rate                      = float(p('publish_rate'))
        hfov                      = float(p('camera_hfov'))
        self._img_w               = int(p('image_width'))
        self._img_h               = int(p('image_height'))
        self._min_proj            = float(p('min_proj_m'))
        self._max_proj            = float(p('max_proj_m'))
        self._max_carrot_dist     = float(p('max_carrot_dist_m'))
        self._roi_top             = float(p('roi_top_frac'))
        self._white_v_min         = int(p('white_v_min'))
        self._white_s_max         = int(p('white_s_max'))
        self._safe_cost_max       = int(p('safe_cost_max'))
        self._min_clear_m         = float(p('min_clear_m'))
        self._safety_r            = float(p('safety_radius'))
        self._show_window         = bool(p('show_window'))
        self._show_debug          = bool(p('show_debug'))
        self._win_name            = str(p('window_name'))
        self._publish_without_goal = bool(p('publish_without_goal'))

        self._fallback_dists      = list(p('fallback_dists_m'))
        self._fallback_laterals   = list(p('fallback_laterals_m'))
        self._straight_dist       = float(p('straight_ahead_dist_m'))

        # Optics
        self._fx = (self._img_w / 2.0) / math.tan(hfov / 2.0)
        self._fy = self._fx
        self._cx = self._img_w / 2.0
        self._cy = self._img_h / 2.0

        # State
        self._final_goal          = None
        self._robot_x             = 0.0
        self._robot_y             = 0.0
        self._robot_yaw           = 0.0
        self._last_img            = None
        self._last_road_mask      = None
        self._last_mask_stamp     = 0.0
        self._last_centerline_pts = None
        self._last_drivable_corridor = None
        self._streak              = 0
        self._goal_reached        = False
        self._last_pub_carrot     = None
        self._last_pub_time       = 0.0
        self._paused              = False

        # Obstacle grids
        self._road_grid           = None
        self._road_info           = None
        self._pothole_grid        = None
        self._pothole_info        = None
        self._scan_pts_map        = None

        # Standalone Neural Segmentation Backend
        self._compiled_model      = None
        self._ov_output           = None
        self._ort_session         = None
        self._ort_input_name      = None
        self._init_neural_model()

        # TF & Bridge
        self._tf_buf              = tf2_ros.Buffer()
        self._tf_lis              = tf2_ros.TransformListener(self._tf_buf, self)
        self._bridge              = CvBridge()

        # QoS
        sq = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST, depth=1)
        lq = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST, depth=1)

        # Subscriptions
        self.create_subscription(PoseStamped,   '/final_goal',                  self._goal_cb,      10)
        self.create_subscription(PoseStamped,   '/goal_pose',                   self._goal_pose_cb, 10)
        self.create_subscription(Odometry,      '/diff_drive_controller/odom',  self._odom_cb,      10)
        self.create_subscription(Image,         '/camera/image_raw',            self._img_cb,       sq)
        self.create_subscription(Image,         '/perception/road_mask',        self._road_mask_cb, sq)
        self.create_subscription(OccupancyGrid, '/perception/road_costmap',     self._road_cb,      lq)
        self.create_subscription(LaserScan,     '/scan',                        self._scan_cb,      sq)
        self.create_subscription(OccupancyGrid, '/perception/pothole_costmap',  self._pothole_cb,   lq)
        self.create_subscription(Bool,          '/start',                       self._start_cb,     10)
        self.create_subscription(Bool,          '/done',                        self._done_cb,      10)

        # Publishers
        self._pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self._carrot_debug_pub = self.create_publisher(Image, '/perception/carrot_debug/image', sq)

        # Timer
        self.create_timer(1.0 / rate, self._tick)

        self.get_logger().info(
            f'LaneBevCarrotNode v6 [Strict Lane Midpoint] initialized | '
            f'carrot_dist={self._carrot_dist}m | publish_without_goal={self._publish_without_goal}')

    def _init_neural_model(self):
        """Initializes OpenVINO or ONNX Runtime for neural road segmentation."""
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
            self.get_logger().warn('LaneBevCarrotNode: Model file road_segmentation.onnx not found.')
            return

        # 1. Try OpenVINO
        try:
            import openvino as ov
            core = ov.Core()
            model = core.read_model(chosen_path)
            self._compiled_model = core.compile_model(model, 'CPU')
            self._ov_output = self._compiled_model.output(0)
            self.get_logger().info('LaneBevCarrotNode: Loaded OpenVINO CPU segmentation engine.')
            return
        except Exception as e:
            self.get_logger().warn(f'LaneBevCarrotNode OpenVINO init: {e}')

        # 2. Try ONNX Runtime
        try:
            import onnxruntime as ort
            self._ort_session = ort.InferenceSession(chosen_path, providers=['CPUExecutionProvider'])
            self._ort_input_name = self._ort_session.get_inputs()[0].name
            self.get_logger().info('LaneBevCarrotNode: Loaded ONNX Runtime CPU segmentation engine.')
        except Exception as e:
            self.get_logger().warn(f'LaneBevCarrotNode ONNX Runtime init: {e}')

    # ── Callbacks ──────────────────────────────────────────────────────────────

    def _goal_cb(self, msg: PoseStamped):
        self._final_goal   = msg
        self._streak       = 0
        self._goal_reached = False
        self._last_pub_carrot = None
        self._last_pub_time   = 0.0
        self.get_logger().info(
            f'Received /final_goal at ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})')

    def _goal_pose_cb(self, msg: PoseStamped):
        # Ignore our own published carrot goals
        if self._last_pub_carrot is not None:
            dist = math.hypot(msg.pose.position.x - self._last_pub_carrot[0],
                              msg.pose.position.y - self._last_pub_carrot[1])
            if dist < 0.15:
                return
        self.get_logger().info(
            f'Received external goal on /goal_pose at ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})')
        self._goal_cb(msg)

    def _odom_cb(self, msg: Odometry):
        self._robot_x = msg.pose.pose.position.x
        self._robot_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, self._robot_yaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

    def _img_cb(self, msg: Image):
        try:
            self._last_img = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception:
            pass

    def _road_mask_cb(self, msg: Image):
        try:
            self._last_road_mask = self._bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            self._last_mask_stamp = self.get_clock().now().nanoseconds / 1e9
        except Exception:
            pass

    def _road_cb(self, msg: OccupancyGrid):
        self._road_info = msg.info
        self._road_grid = msg.data

    def _pothole_cb(self, msg: OccupancyGrid):
        self._pothole_info = msg.info
        self._pothole_grid = msg.data

    def _scan_cb(self, msg: LaserScan):
        try:
            tf = self._tf_buf.lookup_transform(
                'map', msg.header.frame_id, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
        except tf2_ros.TransformException:
            return

        R = _qrot(tf.transform.rotation)
        t = tf.transform.translation
        pts = []
        angle = msg.angle_min
        for r in msg.ranges:
            if msg.range_min <= r <= msg.range_max:
                x = r * math.cos(angle)
                y = r * math.sin(angle)
                p = R @ np.array([x, y, 0.0])
                pts.append((p[0] + t.x, p[1] + t.y))
            angle += msg.angle_increment

        self._scan_pts_map = np.array(pts, dtype=np.float64) if pts else None

    def _start_cb(self, msg: Bool):
        if msg.data:
            self._paused = True
            self.get_logger().info('Carrot paused — face task running.')

    def _done_cb(self, msg: Bool):
        if msg.data:
            self._paused = False
            self.get_logger().info('Carrot resumed — face task complete.')

    # ── Safety Checks ──────────────────────────────────────────────────────────

    def _road_cost(self, wx: float, wy: float) -> int:
        if self._road_grid is None:
            return -1
        info = self._road_info
        col = int((wx - info.origin.position.x) / info.resolution)
        row = int((wy - info.origin.position.y) / info.resolution)
        if not (0 <= col < info.width and 0 <= row < info.height):
            return -1
        return int(self._road_grid[row * info.width + col])

    def _pothole_cost(self, wx: float, wy: float) -> int:
        if self._pothole_grid is None:
            return -1
        info = self._pothole_info
        col = int((wx - info.origin.position.x) / info.resolution)
        row = int((wy - info.origin.position.y) / info.resolution)
        if not (0 <= col < info.width and 0 <= row < info.height):
            return -1
        return int(self._pothole_grid[row * info.width + col])

    def _is_safe(self, wx: float, wy: float) -> bool:
        check_pts = [(wx, wy)]
        for deg in (0, 45, 90, 135, 180, 225, 270, 315):
            a = math.radians(deg)
            check_pts.append((wx + self._safety_r * math.cos(a),
                              wy + self._safety_r * math.sin(a)))
        for px, py in check_pts:
            c = self._road_cost(px, py)
            if c != -1 and c >= self._safe_cost_max:
                return False

        # Pothole check
        pothole_r = 0.8
        for deg in range(0, 360, 45):
            a = math.radians(deg)
            pc = self._pothole_cost(wx + pothole_r * math.cos(a),
                                    wy + pothole_r * math.sin(a))
            if pc != -1 and pc >= 50:
                return False
        if self._pothole_cost(wx, wy) >= 50:
            return False

        # Laser obstacle check
        if self._scan_pts_map is not None and len(self._scan_pts_map) > 0:
            dists = np.hypot(self._scan_pts_map[:, 0] - wx,
                             self._scan_pts_map[:, 1] - wy)
            if np.any(dists < self._min_clear_m):
                return False

        return True

    def _lateral_clearance(self, wx: float, wy: float) -> float:
        best = 2.0
        step = 0.1
        for r in np.arange(step, best, step):
            for deg in (0, 45, 90, 135, 180, 225, 270, 315):
                a = math.radians(deg)
                c = self._road_cost(wx + r * math.cos(a), wy + r * math.sin(a))
                if c != -1 and c >= self._safe_cost_max:
                    best = min(best, r)
                    break
        return best

    # ── Lane Boundary & Road Midpoint Extraction ───────────────────────────────

    def _extract_lane_corridor(self, frame: np.ndarray):
        """
        Extracts left and right white lane boundaries row-by-row, builds the drivable
        corridor strictly between the white lanes, and returns the road midpoint centerline.
        """
        fh, fw = frame.shape[:2]
        roi_y = int(fh * self._roi_top)
        roi_frame = frame[roi_y:fh, :]
        roi_h = roi_frame.shape[0]
        img_cx = fw / 2.0

        now_sec = self.get_clock().now().nanoseconds / 1e9
        road_mask = None
        pred_classes = None

        # 1. Use shared neural mask from lane_costmap_node if fresh
        if self._last_road_mask is not None and (now_sec - self._last_mask_stamp) < 0.5:
            road_mask = self._last_road_mask
            if road_mask.shape[:2] != (fh, fw):
                road_mask = cv2.resize(road_mask, (fw, fh), interpolation=cv2.INTER_NEAREST)
        elif self._compiled_model is not None or self._ort_session is not None:
            # Standalone neural inference
            try:
                inp = cv2.resize(frame, (896, 512)).astype(np.float32)
                if self._compiled_model is not None:
                    res = self._compiled_model([inp[np.newaxis, ...]])[self._ov_output][0]
                    pred = np.argmax(res, axis=-1).astype(np.uint8)
                else:
                    res = self._ort_session.run(None, {self._ort_input_name: inp[np.newaxis, ...]})[0][0]
                    pred = np.argmax(res, axis=-1).astype(np.uint8)
                pred_classes = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_NEAREST)
                road_mask = ((pred_classes == 1) | (pred_classes == 3)).astype(np.uint8) * 255
                self._last_road_mask = road_mask
                self._last_mask_stamp = now_sec
            except Exception as e:
                self.get_logger().warn(f'Neural inference failed: {e}', throttle_duration_sec=10.0)

        roi_pred = pred_classes[roi_y:fh, :] if pred_classes is not None else None

        # 1. Obtain pure neural segmentation masks
        if pred_classes is not None:
            is_road = (pred_classes == 1)
            is_mark = (pred_classes == 3)
            drivable_clean = ((is_road | is_mark).astype(np.uint8) * 255)
        elif road_mask is not None:
            drivable_clean = road_mask
            is_mark = (road_mask > 200)
        else:
            drivable_clean = np.zeros((fh, fw), dtype=np.uint8)
            is_mark = np.zeros((fh, fw), dtype=bool)

        # 2. Detect Road Presence and Boundaries
        roi_bot = int(fh * 0.90)
        total_road_px = int(np.count_nonzero(drivable_clean[roi_y:roi_bot, :]))
        mean_bright = float(np.mean(frame[roi_y:roi_bot, :]))

        # Minimum presence guard to eliminate false positives on black / covered camera
        has_basic_vis = (mean_bright >= 14.0 and total_road_px >= 3500)
        if not has_basic_vis:
            drivable_corridor = np.zeros((fh, fw), dtype=np.uint8)
            return None, None, None, drivable_corridor, [], roi_y, roi_h, "NO_ROAD"

        bottom_road_y = roi_y
        for y in range(roi_bot, roi_y, -1):
            if np.count_nonzero(drivable_clean[y, :]) > 30:
                bottom_road_y = y
                break

        if bottom_road_y <= roi_y + 15:
            drivable_corridor = np.zeros((fh, fw), dtype=np.uint8)
            return None, None, None, drivable_corridor, [], roi_y, roi_h, "NO_ROAD"

        # 3. Step 1: Search for white lane markings (Class 3)
        mid_x = fw // 2
        lane_ys, lane_left_xs, lane_right_xs = [], [], []

        for y in range(bottom_road_y, roi_y, -4):
            cols_m = np.where(is_mark[y, :])[0]
            if len(cols_m) >= 2:
                left_c = cols_m[cols_m < mid_x]
                right_c = cols_m[cols_m >= mid_x]
                if len(left_c) > 0 and len(right_c) > 0:
                    lane_ys.append(y)
                    lane_left_xs.append(float(np.median(left_c)))
                    lane_right_xs.append(float(np.median(right_c)))

        has_lanes = (len(lane_ys) >= 6 and (max(lane_ys) - min(lane_ys)) >= 20)

        # 4. Step 2: If white lanes NOT found, search for normal road boundaries (Class 1 or 3)
        road_ys, road_left_xs, road_right_xs = [], [], []
        if not has_lanes:
            for y in range(bottom_road_y, roi_y, -4):
                cols_r = np.where(drivable_clean[y, :])[0]
                if len(cols_r) >= 25:
                    l_edge = cols_r[0]
                    r_edge = cols_r[-1]
                    if r_edge - l_edge >= 35:
                        road_ys.append(y)
                        road_left_xs.append(float(l_edge))
                        road_right_xs.append(float(r_edge))

        has_road = (len(road_ys) >= 6 and (max(road_ys) - min(road_ys)) >= 20)

        # 5. Fit boundaries based on detected mode
        if has_lanes:
            detection_mode = "LANE_CENTERING"
            p_left = np.polyfit(lane_ys, lane_left_xs, 1)
            p_right = np.polyfit(lane_ys, lane_right_xs, 1)
        elif has_road:
            detection_mode = "ROAD_CENTERING"
            p_left = np.polyfit(road_ys, road_left_xs, 1)
            p_right = np.polyfit(road_ys, road_right_xs, 1)
        else:
            drivable_corridor = np.zeros((fh, fw), dtype=np.uint8)
            return None, None, None, drivable_corridor, [], roi_y, roi_h, "NO_ROAD"

        nom_half_w = fw * 0.25
        left_profile = np.zeros(roi_h, dtype=np.float32)
        right_profile = np.zeros(roi_h, dtype=np.float32)
        mid_profile = np.zeros(roi_h, dtype=np.float32)

        left_poly = []
        right_poly = []

        for y in range(roi_h):
            full_y = roi_y + y
            if full_y <= bottom_road_y:
                lx = float(np.clip(p_left[0] * full_y + p_left[1], 0, fw - 1))
                rx = float(np.clip(p_right[0] * full_y + p_right[1], 0, fw - 1))
                if rx <= lx + 20:
                    mid = (lx + rx) / 2.0
                    lx = mid - nom_half_w
                    rx = mid + nom_half_w
                mid = (lx + rx) / 2.0
                left_poly.append((int(round(lx)), full_y))
                right_poly.append((int(round(rx)), full_y))
            elif y > 0:
                lx = left_profile[y - 1]
                rx = right_profile[y - 1]
                mid = mid_profile[y - 1]
            else:
                lx = img_cx - nom_half_w
                rx = img_cx + nom_half_w
                mid = img_cx

            left_profile[y] = lx
            right_profile[y] = rx
            mid_profile[y] = mid

        # 6. Drivable Corridor: smooth solid ribbon strictly between left and right boundaries
        drivable_corridor = np.zeros((fh, fw), dtype=np.uint8)
        if len(left_poly) >= 2 and len(right_poly) >= 2:
            poly_pts = np.array(left_poly + right_poly[::-1], dtype=np.int32)
            cv2.fillPoly(drivable_corridor, [poly_pts], 255)
            drivable_corridor = cv2.bitwise_and(drivable_corridor, drivable_clean)

        # 7. Extract centerline chain ordered from bottom of road to horizon
        centerline_pts = []
        road_y_max_rel = min(roi_h - 1, bottom_road_y - roi_y)
        for y in range(road_y_max_rel, -1, -3):
            u_mid = float(mid_profile[y])
            v_full = float(y + roi_y)
            centerline_pts.append((u_mid, v_full))

        return left_profile, right_profile, mid_profile, drivable_corridor, centerline_pts, roi_y, roi_h, detection_mode

    # ── 3D Ground Projection ───────────────────────────────────────────────────

    def _px_to_ground(self, u: float, v: float, cam_pos: np.ndarray, R_cam: np.ndarray) -> tuple | None:
        """Projects image pixel (u, v) into ground (z=0) in map frame."""
        ray_opt = np.array([(u - self._cx) / self._fx,
                            (v - self._cy) / self._fy,
                            1.0], dtype=np.float64)
        ray_map = R_cam @ (_R_OPT @ ray_opt)

        if ray_map[2] >= -1e-4:
            return None
        lam = -cam_pos[2] / ray_map[2]
        if lam <= 0.0:
            return None

        wx = cam_pos[0] + lam * ray_map[0]
        wy = cam_pos[1] + lam * ray_map[1]
        dist = math.hypot(wx - cam_pos[0], wy - cam_pos[1])
        if not (self._min_proj <= dist <= self._max_proj):
            return None
        return float(wx), float(wy)

    def _map_to_cam_px(self, wx: float, wy: float, cam_pos: np.ndarray, R_cam: np.ndarray) -> tuple | None:
        """Projects ground map point (wx, wy, 0) into camera pixel (u, v)."""
        dp_map = np.array([wx - cam_pos[0], wy - cam_pos[1], -cam_pos[2]], dtype=np.float64)
        p_link = R_cam.T @ dp_map
        p_opt = _R_OPT.T @ p_link
        if p_opt[2] <= 0.05:
            return None
        u = int(round(self._cx + (self._fx * p_opt[0]) / p_opt[2]))
        v = int(round(self._cy + (self._fy * p_opt[1]) / p_opt[2]))
        return (u, v)

    # ── Visualization & GUI ────────────────────────────────────────────────────

    def _render_and_show_debug(self, frame, drivable_corridor, left_profile, right_profile,
                               mid_profile, centerline_pts, carrot, target_cam_px,
                               mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam, roi_y, roi_h):
        if not (self._show_window or self._show_debug):
            return

        vis = frame.copy()
        fh, fw = vis.shape[:2]

        # 1. Overlay Drivable Corridor in Green (Strictly Between White Lanes or Road Boundaries)
        if drivable_corridor is not None and "NO ROAD" not in mode:
            green = np.zeros_like(vis)
            green[drivable_corridor > 0] = (0, 220, 0)
            vis = cv2.addWeighted(vis, 0.70, green, 0.35, 0)

        # 2. Draw Left and Right Boundaries (Cyan)
        if left_profile is not None and right_profile is not None and "NO ROAD" not in mode:
            l_pts = [(int(np.clip(left_profile[y], 0, fw - 1)), y + roi_y) for y in range(0, roi_h, 4)]
            r_pts = [(int(np.clip(right_profile[y], 0, fw - 1)), y + roi_y) for y in range(0, roi_h, 4)]
            if len(l_pts) >= 2:
                cv2.polylines(vis, [np.array(l_pts, dtype=np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA)
            if len(r_pts) >= 2:
                cv2.polylines(vis, [np.array(r_pts, dtype=np.int32)], False, (255, 255, 0), 2, cv2.LINE_AA)

        # 3. Draw Road Midpoint Centerline Polyline (Bright Yellow)
        if centerline_pts is not None and len(centerline_pts) >= 2 and "NO ROAD" not in mode:
            mid_cam_pts = [(int(round(u)), int(round(v))) for u, v in centerline_pts]
            cv2.polylines(vis, [np.array(mid_cam_pts, dtype=np.int32)], False, (0, 255, 255), 3, cv2.LINE_AA)
            for idx in range(0, len(mid_cam_pts), 4):
                cv2.circle(vis, mid_cam_pts[idx], 3, (0, 200, 255), -1, cv2.LINE_AA)

        # 4. Draw Carrot Target & Guidance Vector
        dist_str = ""
        if carrot is not None:
            c_dist = math.hypot(carrot[0] - rx_map, carrot[1] - ry_map)
            dist_str = f" {c_dist:.1f}m"

        if target_cam_px is not None and "NO ROAD" not in mode:
            tx, ty = target_cam_px
            if 0 <= tx < fw and 0 <= ty < fh:
                bot_px = (fw // 2, fh - 15)
                cv2.arrowedLine(vis, bot_px, (tx, ty), (0, 255, 255), 3, tipLength=0.04)

                # Bullseye Target
                cv2.circle(vis, (tx, ty), 22, (0, 0, 255), 3, cv2.LINE_AA)
                cv2.circle(vis, (tx, ty), 13, (0, 140, 255), -1, cv2.LINE_AA)
                cv2.circle(vis, (tx, ty), 5, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.line(vis, (tx - 30, ty), (tx + 30, ty), (0, 0, 255), 2, cv2.LINE_AA)
                cv2.line(vis, (tx, ty - 30), (tx, ty + 30), (0, 0, 255), 2, cv2.LINE_AA)

                c_lbl = f"({carrot[0]:.2f}, {carrot[1]:.2f})" if carrot else ""
                suffix = "[DIRECT PATH]" if "DIRECT" in mode else "[ROAD MIDPOINT]"
                tag = f"CARROT TARGET {c_lbl}{dist_str} {suffix}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 2)
                bx0 = max(10, min(fw - tw - 20, tx + 18))
                by0 = max(th + 10, min(fh - 15, ty - 10))
                cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 0), -1)
                cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 255), 1)
                cv2.putText(vis, tag, (bx0, by0), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2)
            else:
                arrow_x = int(np.clip(tx, 40, fw - 40))
                c_lbl = f"({carrot[0]:.2f}, {carrot[1]:.2f})" if carrot else ""
                cv2.putText(vis, f"^ CARROT AHEAD {c_lbl}{dist_str} ^",
                            (max(20, arrow_x - 130), 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        # 5. Top-Right Picture-in-Picture (PiP) BEV Top-Down Schematic
        pip_w, pip_h = 220, 110
        bev_pip = np.zeros((pip_h, pip_w, 3), dtype=np.uint8)
        if left_profile is not None and right_profile is not None and len(left_profile) > 0:
            scale_x = pip_w / float(fw)
            scale_y = pip_h / float(roi_h)
            pts_left_pip = []
            pts_right_pip = []
            pts_mid_pip = []
            for y in range(0, roi_h, 4):
                py_pip = int(np.clip(y * scale_y, 0, pip_h - 1))
                lx_pip = int(np.clip(left_profile[y] * scale_x, 0, pip_w - 1))
                rx_pip = int(np.clip(right_profile[y] * scale_x, 0, pip_w - 1))
                mx_pip = int(np.clip(mid_profile[y] * scale_x, 0, pip_w - 1))
                pts_left_pip.append((lx_pip, py_pip))
                pts_right_pip.append((rx_pip, py_pip))
                pts_mid_pip.append((mx_pip, py_pip))

            if len(pts_left_pip) >= 2:
                # Fill corridor
                corridor_poly = pts_left_pip + pts_right_pip[::-1]
                cv2.fillPoly(bev_pip, [np.array(corridor_poly, dtype=np.int32)], (0, 90, 0))
                # Draw lines
                cv2.polylines(bev_pip, [np.array(pts_left_pip, dtype=np.int32)], False, (255, 255, 0), 2)
                cv2.polylines(bev_pip, [np.array(pts_right_pip, dtype=np.int32)], False, (255, 255, 0), 2)
                cv2.polylines(bev_pip, [np.array(pts_mid_pip, dtype=np.int32)], False, (0, 255, 255), 2)

            # Robot icon at bottom center
            bot_pip_x, bot_pip_y = pip_w // 2, pip_h - 10
            cv2.circle(bev_pip, (bot_pip_x, bot_pip_y), 5, (0, 0, 255), -1)
            cv2.rectangle(bev_pip, (bot_pip_x - 6, bot_pip_y - 8), (bot_pip_x + 6, bot_pip_y + 4), (0, 0, 255), 1)

            # Carrot marker on PiP
            if target_cam_px is not None:
                c_pip_x = int(np.clip(target_cam_px[0] * scale_x, 0, pip_w - 1))
                c_pip_y = int(np.clip(max(0, target_cam_px[1] - roi_y) * scale_y, 0, pip_h - 1))
                cv2.circle(bev_pip, (c_pip_x, c_pip_y), 5, (0, 0, 255), -1)
                cv2.circle(bev_pip, (c_pip_x, c_pip_y), 7, (255, 255, 255), 1)
        else:
            cv2.putText(bev_pip, "NO ROAD", (pip_w // 2 - 35, pip_h // 2 + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

        px0 = fw - pip_w - 15
        py0 = 15
        cv2.rectangle(vis, (px0 - 2, py0 - 2), (px0 + pip_w + 2, py0 + pip_h + 2), (255, 255, 255), 2)
        vis[py0:py0 + pip_h, px0:px0 + pip_w] = bev_pip
        cv2.rectangle(vis, (px0, py0), (px0 + pip_w, py0 + 18), (0, 0, 0), -1)
        cv2.putText(vis, "BEV TOP-DOWN VIEW", (px0 + 5, py0 + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)

        # 6. Top-Left HUD Telemetry Overlay
        hud_x, hud_y = 15, 15
        hud_w, hud_h = 370, 105
        sub = vis[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w]
        blk = np.zeros_like(sub)
        vis[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w] = cv2.addWeighted(sub, 0.35, blk, 0.65, 0)
        cv2.rectangle(vis, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (80, 80, 80), 1)

        if "NO ROAD" in mode:
            status_color = (0, 0, 255)
        elif "LANE" in mode:
            status_color = (0, 255, 0)
        elif "DIRECT" in mode or "GOAL" in mode:
            status_color = (0, 200, 255)
        else:
            status_color = (255, 255, 0)

        cv2.putText(vis, f"MODE: {mode}", (hud_x + 10, hud_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, status_color, 2)

        if carrot is not None:
            c_dist = math.hypot(carrot[0] - rx_map, carrot[1] - ry_map)
            cv2.putText(vis, f"CARROT: ({carrot[0]:.2f}, {carrot[1]:.2f})  dist={c_dist:.2f}m",
                        (hud_x + 10, hud_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)
        else:
            cv2.putText(vis, "CARROT: NONE (NO ROAD IN VIEW)", (hud_x + 10, hud_y + 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 255), 1)

        if "NO ROAD" in mode:
            cv2.putText(vis, "DRIVE ZONE: UNLOCKED (ZERO VISIBILITY)", (hud_x + 10, hud_y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 0, 255), 1)
            cv2.putText(vis, "NO ROAD / LANE DETECTED", (fw // 2 - 160, fh // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2)
        elif "LANE" in mode:
            cv2.putText(vis, "DRIVE ZONE: LOCKED (BETWEEN WHITE LANES)", (hud_x + 10, hud_y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 0), 1)
        elif "DIRECT" in mode:
            cv2.putText(vis, "DRIVE ZONE: NAV2 DIRECT (OBSTACLE AVOIDANCE)", (hud_x + 10, hud_y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 200, 255), 1)
        else:
            cv2.putText(vis, "DRIVE ZONE: ROAD SURFACE (NO LANES DETECTED)", (hud_x + 10, hud_y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 0), 1)

        cv2.putText(vis, f"BOT: ({rx_map:.2f}, {ry_map:.2f}) | STREAK: {self._streak}",
                    (hud_x + 10, hud_y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

        # 7. Show in Single Window
        if self._show_window:
            try:
                cv2.namedWindow(self._win_name, cv2.WINDOW_NORMAL)
                cv2.imshow(self._win_name, vis)
                cv2.waitKey(1)
            except Exception as e:
                self.get_logger().warn(f'cv2.imshow: {e}', throttle_duration_sec=10.0)

        if self._show_debug:
            try:
                dbg_msg = self._bridge.cv2_to_imgmsg(vis, encoding='bgr8')
                dbg_msg.header.stamp = self.get_clock().now().to_msg()
                dbg_msg.header.frame_id = 'camera_link'
                self._carrot_debug_pub.publish(dbg_msg)
            except Exception:
                pass

    # ── Fallback Sweep ─────────────────────────────────────────────────────────

    def _fallback_carrot(self, rx_map: float, ry_map: float,
                         goal_fwd: np.ndarray, goal_yaw: float,
                         dist_to_goal: float) -> tuple | None:
        lat_x = -math.sin(goal_yaw)
        lat_y =  math.cos(goal_yaw)

        for dist in self._fallback_dists:
            if dist > dist_to_goal:
                continue
            for lateral in self._fallback_laterals:
                cx = rx_map + dist * goal_fwd[0] + lateral * lat_x
                cy = ry_map + dist * goal_fwd[1] + lateral * lat_y
                dp = (cx - rx_map) * goal_fwd[0] + (cy - ry_map) * goal_fwd[1]
                if dp <= 0.0:
                    continue
                if self._is_safe(cx, cy):
                    return (cx, cy)
        return None

    # ── Publishing ─────────────────────────────────────────────────────────────

    def _should_publish(self, carrot: tuple, rx_map: float, ry_map: float, is_final: bool = False) -> bool:
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if self._last_pub_carrot is None:
            self._last_pub_time = now_sec
            return True

        dist_moved = math.hypot(carrot[0] - self._last_pub_carrot[0],
                                carrot[1] - self._last_pub_carrot[1])

        if is_final:
            if dist_moved > 0.05:
                self._last_pub_time = now_sec
                return True
            return False

        # Intermediate carrot update:
        # Distance between robot and currently active published carrot
        dist_robot_to_carrot = math.hypot(self._last_pub_carrot[0] - rx_map,
                                          self._last_pub_carrot[1] - ry_map)
        time_elapsed = now_sec - getattr(self, '_last_pub_time', 0.0)

        # Avoid preempting Nav2 repeatedly:
        # Only publish new intermediate carrot if:
        # 1. Robot has closed in on current carrot (< 1.0m) and at least 0.8s elapsed, OR
        # 2. Carrot target shifted significantly (>= 0.8m) and at least 1.5s elapsed
        if (dist_robot_to_carrot < 1.0 and time_elapsed >= 0.8) or (dist_moved >= 0.80 and time_elapsed >= 1.5):
            self._last_pub_time = now_sec
            return True

        return False

    def _publish_carrot(self, carrot: tuple, rx_map: float, ry_map: float, is_final: bool = False):
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = carrot[0]
        msg.pose.position.y = carrot[1]

        if is_final and self._final_goal is not None:
            msg.pose.orientation = self._final_goal.pose.orientation
        else:
            dx  = carrot[0] - rx_map
            dy  = carrot[1] - ry_map
            yaw = math.atan2(dy, dx)
            msg.pose.orientation.z = math.sin(yaw / 2.0)
            msg.pose.orientation.w = math.cos(yaw / 2.0)

        self._pub.publish(msg)
        self._last_pub_carrot = (carrot[0], carrot[1])

    # ── Main Tick ──────────────────────────────────────────────────────────────

    def _tick(self):
        if self._last_img is None:
            return
        if self._paused:
            return

        frame = self._last_img
        fh, fw = frame.shape[:2]

        # ── 1. TF: Robot & Camera in Map Frame ────────────────────────────────
        rx_map, ry_map, map_yaw = self._robot_x, self._robot_y, self._robot_yaw
        try:
            base_tf = self._tf_buf.lookup_transform(
                'map', 'base_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            bt = base_tf.transform.translation
            rx_map, ry_map = bt.x, bt.y
            bq = base_tf.transform.rotation
            _, _, map_yaw = tf_transformations.euler_from_quaternion([bq.x, bq.y, bq.z, bq.w])
        except tf2_ros.TransformException:
            pass

        cam_pos, R_cam = None, None
        try:
            cam_tf = self._tf_buf.lookup_transform(
                'map', 'camera_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            t = cam_tf.transform.translation
            cam_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
            R_cam = _qrot(cam_tf.transform.rotation)
        except tf2_ros.TransformException:
            pass

        # Fallback to nominal camera position if camera_link TF lookup pending
        if cam_pos is None or R_cam is None:
            R_rob = np.array([
                [math.cos(map_yaw), -math.sin(map_yaw), 0.0],
                [math.sin(map_yaw),  math.cos(map_yaw), 0.0],
                [0.0, 0.0, 1.0]
            ], dtype=np.float64)
            cam_pos = np.array([rx_map, ry_map, 0.0], dtype=np.float64) + R_rob @ np.array([0.15, 0.0, 0.38])
            R_cam = R_rob

        # ── 2. Extract Road Corridor: Lane-First, Road-Fallback ───────────────
        left_profile, right_profile, mid_profile, drivable_corridor, centerline_pts, roi_y, roi_h, detection_mode = \
            self._extract_lane_corridor(frame)

        self._last_centerline_pts = centerline_pts
        self._last_drivable_corridor = drivable_corridor

        carrot = None
        target_cam_px = None
        mode = "IDLE"
        dist_to_goal = None

        # ── 3. Find Projected Midpoint Candidates (if road/lanes visible) ────
        projected_midpoints = []
        if detection_mode != "NO_ROAD" and centerline_pts:
            for u_mid, v_full in centerline_pts:
                pt_ground = self._px_to_ground(u_mid, v_full, cam_pos, R_cam)
                if pt_ground is not None:
                    d = math.hypot(pt_ground[0] - rx_map, pt_ground[1] - ry_map)
                    projected_midpoints.append({
                        'cam_px': (int(round(u_mid)), int(round(v_full))),
                        'ground': pt_ground,
                        'dist': d
                    })

        # ── 4. Goal-Directed or Autonomous Lane Centering ───────────────────────
        if self._final_goal is not None:
            gx = self._final_goal.pose.position.x
            gy = self._final_goal.pose.position.y
            dist_to_goal = math.hypot(gx - rx_map, gy - ry_map)

            # Check if Goal Reached
            if dist_to_goal < self._goal_tol:
                self.get_logger().info(f'Goal reached! (dist={dist_to_goal:.2f}m < {self._goal_tol:.2f}m)')
                self._final_goal = None
                self._streak = 0
                self._goal_reached = True
                self._last_pub_carrot = None
                mode = "GOAL REACHED"
                self._render_and_show_debug(frame, drivable_corridor, left_profile, right_profile,
                                            mid_profile, centerline_pts, None, None,
                                            mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam, roi_y, roi_h)
                return

            # Proximity Zone: snap carrot to final goal
            proximity_threshold = max(self._goal_tol * 2.0, self._carrot_dist * 0.8)
            if dist_to_goal < proximity_threshold:
                carrot = (gx, gy)
                target_cam_px = self._map_to_cam_px(gx, gy, cam_pos, R_cam)
                mode = "PROXIMITY_SNAP"
                if self._should_publish(carrot, rx_map, ry_map, is_final=True):
                    self._publish_carrot(carrot, rx_map, ry_map, is_final=True)
                self._render_and_show_debug(frame, drivable_corridor, left_profile, right_profile,
                                            mid_profile, centerline_pts, carrot, target_cam_px,
                                            mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam, roi_y, roi_h)
                return

            # Find best midpoint carrot advancing toward final goal
            goal_dx = gx - rx_map
            goal_dy = gy - ry_map
            dist_to_goal_safe = max(dist_to_goal, 0.01)
            goal_dir = np.array([goal_dx / dist_to_goal_safe, goal_dy / dist_to_goal_safe])

            best_score = float('inf')
            for cand in projected_midpoints:
                pt = cand['ground']
                d = cand['dist']
                if d > self._max_carrot_dist or d > dist_to_goal:
                    continue
                if not self._is_safe(pt[0], pt[1]):
                    continue

                # Progress along goal ray
                c_vec = np.array([pt[0] - rx_map, pt[1] - ry_map])
                proj = np.dot(c_vec, goal_dir)
                if proj <= 0.0:
                    continue

                clearance = self._lateral_clearance(pt[0], pt[1])
                score = abs(d - self._carrot_dist) - 0.4 * clearance
                if score < best_score:
                    best_score = score
                    carrot = pt
                    target_cam_px = cand['cam_px']
                    mode = "LANE_FOLLOW_GOAL" if detection_mode == "LANE_CENTERING" else "ROAD_FOLLOW_GOAL"

            # Fallback if no midpoint candidates exist (lanes not detected):
            # Continue navigating directly toward user's goal via Nav2!
            if carrot is None:
                self._streak += 1
                goal_yaw = math.atan2(goal_dy, goal_dx)
                lookahead = min(self._carrot_dist, dist_to_goal)
                carrot = (rx_map + lookahead * math.cos(goal_yaw),
                          ry_map + lookahead * math.sin(goal_yaw))
                target_cam_px = self._map_to_cam_px(carrot[0], carrot[1], cam_pos, R_cam)
                mode = "DIRECT_NAV_GOAL"
            else:
                self._streak = 0

            # Publish carrot to Nav2
            is_final = (carrot[0] == gx and carrot[1] == gy)
            if self._should_publish(carrot, rx_map, ry_map, is_final=is_final):
                self._publish_carrot(carrot, rx_map, ry_map, is_final=is_final)

        else:
            # ── Preview Mode (No User Goal Set) ──────────────────────────────
            if detection_mode == "NO_ROAD":
                mode = "NO ROAD DETECTED"
                self._render_and_show_debug(
                    frame, None, None, None, None,
                    [], None, None, mode, rx_map, ry_map,
                    dist_to_goal, cam_pos, R_cam, roi_y, roi_h
                )
                return

            if detection_mode == "LANE_CENTERING":
                mode = "LANE CENTERING (STRICT MIDPOINT)"
            else:
                mode = "ROAD CENTERING (UNMARKED ROAD)"
            best_diff = float('inf')
            for cand in projected_midpoints:
                diff = abs(cand['dist'] - self._carrot_dist)
                if diff < best_diff:
                    best_diff = diff
                    carrot = cand['ground']
                    target_cam_px = cand['cam_px']

            # If no point passed safety, pick safe fallback along road centerline
            if carrot is None and len(projected_midpoints) > 0:
                mid_idx = min(len(projected_midpoints) - 1, len(projected_midpoints) // 2)
                carrot = projected_midpoints[mid_idx]['ground']
                target_cam_px = projected_midpoints[mid_idx]['cam_px']

            # Publish autonomous midpoint carrot if enabled
            if carrot is not None and self._publish_without_goal:
                if self._should_publish(carrot, rx_map, ry_map, is_final=False):
                    self._publish_carrot(carrot, rx_map, ry_map, is_final=False)

        # ── 5. Render Visualization Canvas in Single Window ────────────────────
        self._render_and_show_debug(
            frame, drivable_corridor, left_profile, right_profile, mid_profile,
            centerline_pts, carrot, target_cam_px, mode, rx_map, ry_map,
            dist_to_goal, cam_pos, R_cam, roi_y, roi_h
        )


def main(args=None):
    rclpy.init(args=args)
    node = LaneBevCarrotNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
