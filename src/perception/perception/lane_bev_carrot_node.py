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

from collections import deque
from std_msgs.msg import Bool
from rcl_interfaces.msg import SetParametersResult
import ctypes, math, json, os, subprocess
import numpy as np
import cv2
import rclpy, rclpy.duration, rclpy.time, rclpy.qos
from rclpy.node import Node
import tf2_ros
from cv_bridge import CvBridge
from sensor_msgs.msg import Image, LaserScan
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
from action_msgs.msg import GoalStatus, GoalStatusArray
from action_msgs.srv import CancelGoal
from nav_msgs.msg import Odometry, OccupancyGrid
import tf_transformations

from perception.lane_tracker_core import (
    NeuralLaneTracker,
    TrackerConfig,
    compute_pinhole_intrinsics,
    load_segmentation_engine,
    resolve_model_path,
)

# ANSI colours so the two goal events stand out differently in the launch terminal
_ANSI_FINAL  = '\033[1;97;42m'   # bold white on green
_ANSI_CARROT = '\033[1;96m'      # bold cyan
_ANSI_FINAL_FAIL  = '\033[1;97;41m'   # bold white on red
_ANSI_CARROT_FAIL = '\033[1;93m'      # bold yellow
_ANSI_RESET  = '\033[0m'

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


def _pin_x11_window_topmost(title: str):
    """Pin an OpenCV X11 window above other windows via _NET_WM_STATE_ABOVE."""
    if not os.environ.get('DISPLAY'):
        return
    try:
        res = subprocess.run(['xwininfo', '-name', title], capture_output=True, text=True, timeout=1.0)
        wid = None
        for line in res.stdout.splitlines():
            if 'Window id:' in line:
                wid = int(line.split()[3], 16)
                break
        if wid is None:
            return

        x11 = ctypes.CDLL('libX11.so.6')
        x11.XOpenDisplay.argtypes = [ctypes.c_char_p]
        x11.XOpenDisplay.restype = ctypes.c_void_p
        x11.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
        x11.XDefaultRootWindow.restype = ctypes.c_ulong
        x11.XInternAtom.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int]
        x11.XInternAtom.restype = ctypes.c_ulong
        x11.XSendEvent.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_long, ctypes.c_void_p]
        x11.XFlush.argtypes = [ctypes.c_void_p]
        x11.XCloseDisplay.argtypes = [ctypes.c_void_p]

        dpy = x11.XOpenDisplay(None)
        if not dpy:
            return
        try:
            root = x11.XDefaultRootWindow(dpy)
            wm_state = x11.XInternAtom(dpy, b'_NET_WM_STATE', False)
            above = x11.XInternAtom(dpy, b'_NET_WM_STATE_ABOVE', False)

            class _XClientMessageEvent(ctypes.Structure):
                _fields_ = [
                    ('type', ctypes.c_int),
                    ('serial', ctypes.c_ulong),
                    ('send_event', ctypes.c_int),
                    ('display', ctypes.c_void_p),
                    ('window', ctypes.c_ulong),
                    ('message_type', ctypes.c_ulong),
                    ('format', ctypes.c_int),
                    ('data', ctypes.c_long * 5),
                ]

            ev = _XClientMessageEvent()
            ev.type = 33  # ClientMessage
            ev.display = dpy
            ev.window = wid
            ev.message_type = wm_state
            ev.format = 32
            ev.data[0] = 1  # _NET_WM_STATE_ADD
            ev.data[1] = above
            ev.data[2] = 0
            ev.data[3] = 1
            ev.data[4] = 0
            x11.XSendEvent(dpy, root, False, (1 << 20) | (1 << 19), ctypes.byref(ev))
            x11.XFlush(dpy)
        finally:
            x11.XCloseDisplay(dpy)
    except Exception:
        pass


class LaneBevCarrotNode(Node):

    def __init__(self):
        super().__init__('lane_bev_carrot')

        # ── Parameters ────────────────────────────────────────────────────────
        self.declare_parameter('use_carrot',             True)
        self.declare_parameter('carrot_dist_m',          2.5)
        self.declare_parameter('goal_tolerance',         1.0)
        self.declare_parameter('goal_pass_radius',       1.0)   # goal behind robot & within this -> reached
        self.declare_parameter('final_snap_dist',        4.5)   # within this of final goal -> lock onto it
        self.declare_parameter('final_abeam_max_dist',   7.0)   # goal level/behind & within this -> lock onto it
        self.declare_parameter('publish_rate',           8.0)
        self.declare_parameter('allow_standalone_nn',    True)
        self.declare_parameter('mask_stale_sec',         1.5)
        self.declare_parameter('camera_hfov',            1.047)
        self.declare_parameter('image_width',            640)
        self.declare_parameter('image_height',           480)
        self.declare_parameter('min_proj_m',             0.3)
        self.declare_parameter('max_proj_m',             6.0)
        self.declare_parameter('max_carrot_dist_m',      4.5)
        self.declare_parameter('roi_top_frac',           0.35)
        self.declare_parameter('white_v_min',            170)
        self.declare_parameter('white_s_max',            60)
        self.declare_parameter('safe_cost_max',          50)
        self.declare_parameter('min_clear_m',            0.85)
        self.declare_parameter('obstacle_min_range',     0.50)
        self.declare_parameter('safety_radius',          0.50)
        self.declare_parameter('max_carrot_heading_deg', 18.0)
        self.declare_parameter('show_window',            True)
        self.declare_parameter('show_debug',             True)
        self.declare_parameter('window_name',            'Mercury UGV - Lane Carrot Tracking')
        self.declare_parameter('publish_without_goal',   False)

        # Fallback parameters
        self.declare_parameter('fallback_dists_m',       [1.0, 0.75, 1.5])
        self.declare_parameter('fallback_laterals_m',    [0.0, -0.25, 0.25, -0.5, 0.5])
        self.declare_parameter('straight_ahead_dist_m',  0.75)

        p = lambda n: self.get_parameter(n).value
        self._use_carrot          = bool(p('use_carrot'))
        self._carrot_dist         = float(p('carrot_dist_m'))
        self._goal_tol            = float(p('goal_tolerance'))
        self._goal_pass_r         = float(p('goal_pass_radius'))
        self._final_snap_dist     = float(p('final_snap_dist'))
        self._final_abeam_max     = float(p('final_abeam_max_dist'))
        rate                      = float(p('publish_rate'))
        self._allow_standalone_nn = bool(p('allow_standalone_nn'))
        self._mask_stale_sec      = float(p('mask_stale_sec'))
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
        self._obs_min_range       = float(p('obstacle_min_range'))
        self._safety_r            = float(p('safety_radius'))
        self._max_carrot_heading_rad = math.radians(max(5.0, float(p('max_carrot_heading_deg'))))
        self._show_window         = bool(p('show_window'))
        self._show_debug          = bool(p('show_debug'))
        self._win_name            = str(p('window_name'))
        self._publish_without_goal = bool(p('publish_without_goal'))

        self._fallback_dists      = list(p('fallback_dists_m'))
        self._fallback_laterals   = list(p('fallback_laterals_m'))
        self._straight_dist       = float(p('straight_ahead_dist_m'))

        # Optics
        self._hfov = hfov
        self._fx, self._fy, self._cx, self._cy = compute_pinhole_intrinsics(
            self._img_w, self._img_h, self._hfov
        )

        # State
        self._final_goal          = None
        self._robot_x             = 0.0
        self._robot_y             = 0.0
        self._robot_yaw           = 0.0
        self._last_img            = None
        self._last_img_stamp      = None
        self._img_ring            = deque(maxlen=20)
        self._last_road_mask      = None
        self._last_mask_stamp     = 0.0
        self._last_semantic_mask  = None
        self._last_sem_stamp      = 0.0
        self._last_sem_header_stamp = None
        self._last_enhanced_frame = None
        self._last_pred_classes   = None
        self._last_is_mark        = None
        self._last_curvature      = 0.0
        self._last_luma           = 0.0
        self._last_boost          = 0.0
        self._last_centerline_pts = None
        self._last_pts_l          = None
        self._last_pts_r          = None
        self._last_drivable_corridor = None
        self._streak              = 0
        self._goal_reached        = False
        self._final_published     = False
        self._final_announced     = False   # FINAL GOAL REACHED printed once per /final_goal
        self._final_locked        = False   # once within proximity zone, never fall back to lane carrots
        self._carrot_fail_count   = 0
        self._seen_nav_aborted    = set()   # Nav2 goal ids already classified as aborted
        self._pub_history         = deque(maxlen=64)  # (t_sec, is_final, x, y) of goals sent to Nav2
        self._min_goal_dist       = float('inf')  # closest approach to the final goal so far
        self._carrot_success_count = 0      # Nav2 successes on intermediate carrots
        self._seen_nav_succeeded  = set()   # Nav2 goal ids already reported
        self._last_pub_carrot     = None
        self._last_pub_time       = 0.0
        self._avoid_side_sign     = 0
        self._avoid_side_until    = 0.0
        self._avoid_mode          = False
        self._avoid_target        = None
        self._avoid_lock_until    = 0.0
        self._clear_lane_streak   = 0
        self._smooth_carrot_xy    = None
        self._paused              = False

        # Obstacle grids
        self._road_grid           = None
        self._road_info           = None
        self._pothole_grid        = None
        self._pothole_info        = None
        self._scan_pts_map        = None

        # Shared NeuralLaneTracker (consumes /perception/semantic_mask; standalone optional)
        self._tracker             = self._init_tracker()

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

        # Subscriptions (external goals come strictly on /final_goal; /goal_pose is output-only)
        self.create_subscription(PoseStamped,   '/final_goal',                  self._goal_cb,      10)
        self.create_subscription(Odometry,      '/odometry/filtered',           self._odom_cb,      10)
        self.create_subscription(Image,         '/camera/image_raw',            self._img_cb,           sq)
        self.create_subscription(Image,         '/perception/semantic_mask',    self._semantic_mask_cb, sq)
        self.create_subscription(Image,         '/perception/road_mask',        self._road_mask_cb,     sq)
        self.create_subscription(OccupancyGrid, '/perception/road_costmap',     self._road_cb,      lq)
        self.create_subscription(LaserScan,     '/scan',                        self._scan_cb,      sq)
        self.create_subscription(OccupancyGrid, '/perception/pothole_costmap',  self._pothole_cb,   lq)
        self.create_subscription(Bool,          '/start',                       self._start_cb,     10)
        self.create_subscription(Bool,          '/done',                        self._done_cb,      10)
        # Nav2 result per goal: tells us whether Nav2 succeeded on a carrot or on the final goal
        status_qos = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST, depth=1)
        self.create_subscription(GoalStatusArray, '/navigate_to_pose/_action/status',
                                 self._nav_status_cb, status_qos)

        # Publishers
        self._pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self._carrot_debug_pub = self.create_publisher(Image, '/perception/carrot_debug/image', sq)
        # Goal events for telemetry: "FINAL_REACHED|x|y|dist|source" / "CARROT_SUCCEEDED|n|x|y"
        self._goal_event_pub = self.create_publisher(String, '/perception/goal_event', 10)
        # Used to stop Nav2 once the final goal is reached (zero goal id + zero stamp = cancel all)
        self._nav_cancel_cli = self.create_client(CancelGoal, '/navigate_to_pose/_action/cancel_goal')

        # Timer & live parameter callback
        self.add_on_set_parameters_callback(self._on_param_change)
        self.create_timer(1.0 / rate, self._tick)

        self.get_logger().info(
            f'LaneBevCarrotNode v6 [Strict Lane Midpoint] initialized | '
            f'use_carrot={self._use_carrot} | carrot_dist={self._carrot_dist}m | '
            f'publish_without_goal={self._publish_without_goal}')

    def _init_tracker(self) -> NeuralLaneTracker:
        """Initializes NeuralLaneTracker (mask-only during bringup, standalone optional)."""
        cfg = TrackerConfig(roi_top_frac=self._roi_top)
        if not self._allow_standalone_nn:
            self.get_logger().info(
                'LaneBevCarrotNode: Using shared /perception/semantic_mask (standalone NN disabled).')
            return NeuralLaneTracker(cfg=cfg, is_video=True)
        model_path = resolve_model_path()
        if not model_path:
            self.get_logger().warn('LaneBevCarrotNode: road_segmentation.onnx not found.')
            return NeuralLaneTracker(cfg=cfg, is_video=True)

        try:
            compiled, out_layer, backend = load_segmentation_engine(model_path)
            self.get_logger().info(f'LaneBevCarrotNode: Loaded {backend} segmentation engine.')
            return NeuralLaneTracker(compiled, out_layer, cfg=cfg, is_video=True)
        except Exception as e:
            self.get_logger().warn(f'LaneBevCarrotNode neural engine init: {e}')
            return NeuralLaneTracker(cfg=cfg, is_video=True)

    # ── Callbacks ──────────────────────────────────────────────────────────────

    def _on_param_change(self, params):
        for param in params:
            if param.name == 'use_carrot':
                self._use_carrot = bool(param.value)
                self._avoid_mode = False
                self._avoid_target = None
                self._streak = 0
                if not self._use_carrot:
                    self._final_published = False
                self.get_logger().info(
                    f'Runtime mode switched: use_carrot={self._use_carrot}'
                )
        return SetParametersResult(successful=True)

    def _goal_cb(self, msg: PoseStamped):
        self._final_goal   = msg
        self._streak       = 0
        self._goal_reached = False
        self._final_published = False
        self._final_announced = False
        self._final_locked    = False
        self._min_goal_dist   = float('inf')
        self._carrot_fail_count = 0
        self._carrot_success_count = 0
        self._last_pub_carrot = None
        self._last_pub_time   = 0.0
        self._avoid_mode      = False
        self._avoid_target    = None
        self._avoid_lock_until = 0.0
        self._avoid_side_sign  = 0
        self._clear_lane_streak = 0
        self._smooth_carrot_xy  = None
        self.get_logger().info(
            f'Received /final_goal at ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})')

    # ── Goal events (final goal reached vs. intermediate carrot succeeded) ──────
    def _announce_final(self, gx: float, gy: float, dist: float, source: str):
        if self._final_announced:
            return
        self._final_announced = True
        self.get_logger().info(
            f'{_ANSI_FINAL} *** FINAL GOAL REACHED *** ({gx:.2f}, {gy:.2f}) '
            f'dist={dist:.2f}m via {source} after {self._carrot_success_count} carrot(s) {_ANSI_RESET}')
        self._goal_event_pub.publish(
            String(data=f'FINAL_REACHED|{gx:.2f}|{gy:.2f}|{dist:.2f}|{source}'))

    def _finish_final_goal(self, gx: float, gy: float, dist: float, source: str, cancel_nav2: bool):
        """Final goal is done: announce once, stop producing carrots, optionally stop Nav2."""
        self._announce_final(gx, gy, dist, source)
        self._final_goal       = None
        self._final_locked     = False
        self._min_goal_dist    = float('inf')
        self._streak           = 0
        self._avoid_side_sign  = 0
        self._avoid_mode       = False
        self._avoid_target     = None
        self._goal_reached     = True
        self._last_pub_carrot  = None
        if cancel_nav2:
            if self._nav_cancel_cli.service_is_ready():
                self._nav_cancel_cli.call_async(CancelGoal.Request())
            else:
                self.get_logger().warn('navigate_to_pose cancel service not ready; Nav2 may keep driving')

    def _announce_carrot(self, cx: float, cy: float):
        self._carrot_success_count += 1
        self.get_logger().info(
            f'{_ANSI_CARROT}[carrot #{self._carrot_success_count}] carrot goal succeeded '
            f'at ({cx:.2f}, {cy:.2f}) -- continuing to final goal{_ANSI_RESET}')
        self._goal_event_pub.publish(
            String(data=f'CARROT_SUCCEEDED|{self._carrot_success_count}|{cx:.2f}|{cy:.2f}'))

    def _announce_final_failed(self, gx: float, gy: float):
        self.get_logger().error(
            f'{_ANSI_FINAL_FAIL} *** FINAL GOAL FAILED *** ({gx:.2f}, {gy:.2f}) '
            f'Nav2 aborted the final goal {_ANSI_RESET}')
        self._goal_event_pub.publish(String(data=f'FINAL_FAILED|{gx:.2f}|{gy:.2f}'))

    def _announce_carrot_failed(self, cx: float, cy: float):
        self._carrot_fail_count += 1
        self.get_logger().warn(
            f'{_ANSI_CARROT_FAIL}[carrot fail #{self._carrot_fail_count}] carrot goal failed '
            f'at ({cx:.2f}, {cy:.2f}) -- Nav2 aborted it{_ANSI_RESET}')
        self._goal_event_pub.publish(
            String(data=f'CARROT_FAILED|{self._carrot_fail_count}|{cx:.2f}|{cy:.2f}'))

    def _classify_nav_goal(self, stamp_sec: float):
        """Match a Nav2 goal (by its accept time) to the goal we published just before it."""
        best = None
        for t, is_final, x, y in self._pub_history:
            if t <= stamp_sec + 0.5:
                best = (is_final, x, y)
        return best

    def _handle_nav_aborted(self, st, status_list):
        gid = bytes(st.goal_info.goal_id.uuid)
        if gid in self._seen_nav_aborted:
            return
        self._seen_nav_aborted.add(gid)
        if len(self._seen_nav_aborted) > 200:
            self._seen_nav_aborted = {gid}
        # Nav2 aborts the running goal when a newer goal preempts it (every new carrot does
        # this). That is not a failure: skip if any newer goal exists in the status list.
        t_abort = st.goal_info.stamp.sec + st.goal_info.stamp.nanosec * 1e-9
        for other in status_list:
            t_other = other.goal_info.stamp.sec + other.goal_info.stamp.nanosec * 1e-9
            if t_other > t_abort and bytes(other.goal_info.goal_id.uuid) != gid:
                return
        match = self._classify_nav_goal(t_abort)
        if match is None:
            if self._last_pub_carrot is None:
                return          # not a goal sent by this node
            match = (self._final_published, *self._last_pub_carrot)
        is_final, x, y = match
        if is_final:
            self._announce_final_failed(x, y)
        else:
            self._announce_carrot_failed(x, y)

    def _nav_status_cb(self, msg: GoalStatusArray):
        for st in msg.status_list:
            if st.status == GoalStatus.STATUS_ABORTED:
                self._handle_nav_aborted(st, msg.status_list)
                continue
            if st.status != GoalStatus.STATUS_SUCCEEDED:
                continue
            gid = bytes(st.goal_info.goal_id.uuid)
            if gid in self._seen_nav_succeeded:
                continue
            self._seen_nav_succeeded.add(gid)
            if len(self._seen_nav_succeeded) > 200:
                self._seen_nav_succeeded = {gid}
            if self._last_pub_carrot is None:
                continue
            lx, ly = self._last_pub_carrot
            rx, ry = getattr(self, '_robot_map_xy', (self._robot_x, self._robot_y))
            dist = math.hypot(lx - rx, ly - ry)
            # Final only if the last thing sent to Nav2 was the final goal AND the robot is
            # actually there (guards against a carrot success arriving just after the switch).
            if self._final_published and dist < max(0.6, self._goal_tol * 2.0):
                if self._final_goal is not None:
                    self._finish_final_goal(lx, ly, dist, 'Nav2', cancel_nav2=False)
                else:
                    self._announce_final(lx, ly, dist, 'Nav2')
            elif not self._final_published:
                self._announce_carrot(lx, ly)

    def _odom_cb(self, msg: Odometry):
        self._robot_x = msg.pose.pose.position.x
        self._robot_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _, _, self._robot_yaw = tf_transformations.euler_from_quaternion([q.x, q.y, q.z, q.w])

    @staticmethod
    def _stamp_ns(stamp_msg) -> int:
        return int(stamp_msg.sec) * 1_000_000_000 + int(stamp_msg.nanosec)

    def _img_cb(self, msg: Image):
        try:
            img = self._bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            self._last_img = img
            self._last_img_stamp = msg.header.stamp
            self._img_ring.append((self._stamp_ns(msg.header.stamp), msg.header.stamp, img))
        except Exception:
            pass

    def _semantic_mask_cb(self, msg: Image):
        try:
            self._last_semantic_mask = self._bridge.imgmsg_to_cv2(msg, desired_encoding='mono8')
            self._last_sem_stamp = self.get_clock().now().nanoseconds / 1e9
            self._last_sem_header_stamp = msg.header.stamp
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

    def _lookup_tf_synced(self, target_frame: str, source_frame: str, stamp_msg):
        """Lookup TF at sensor capture timestamp, falling back to latest if within tolerance."""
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

    def _scan_cb(self, msg: LaserScan):
        try:
            tf = self._lookup_tf_synced('map', msg.header.frame_id, msg.header.stamp)
        except tf2_ros.TransformException:
            return

        R = _qrot(tf.transform.rotation)
        t = tf.transform.translation
        pts = []
        angle = msg.angle_min
        min_r = max(msg.range_min, self._obs_min_range)
        for r in msg.ranges:
            if min_r <= r <= msg.range_max:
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

    def _is_hazard_free(self, wx: float, wy: float) -> bool:
        """Check only physical hazards (potholes + LiDAR obstacles), ignoring painted road boundaries."""
        pothole_r = 0.8
        for deg in range(0, 360, 45):
            a = math.radians(deg)
            pc = self._pothole_cost(wx + pothole_r * math.cos(a),
                                    wy + pothole_r * math.sin(a))
            if pc != -1 and pc >= 50:
                return False
        if self._pothole_cost(wx, wy) >= 50:
            return False

        if self._scan_pts_map is not None and len(self._scan_pts_map) > 0:
            dists = np.hypot(self._scan_pts_map[:, 0] - wx,
                             self._scan_pts_map[:, 1] - wy)
            if np.any(dists < self._min_clear_m):
                return False
        return True

    def _is_path_hazard_free(self, rx: float, ry: float, wx: float, wy: float) -> bool:
        """Verify LiDAR + pothole clearance along the path segment from robot to carrot."""
        dist = math.hypot(wx - rx, wy - ry)
        if dist > 0.6:
            steps = max(2, int(dist / 0.30))
            for i in range(1, steps):
                t = i / float(steps)
                if t * dist < 0.45:
                    continue
                if not self._is_hazard_free(rx + t * (wx - rx), ry + t * (wy - ry)):
                    return False
        return self._is_hazard_free(wx, wy)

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

        return self._is_hazard_free(wx, wy)

    def _scan_clearance(self, wx: float, wy: float) -> float:
        """Minimum Euclidean distance (m) from (wx, wy) to any LiDAR scan point."""
        if self._scan_pts_map is None or len(self._scan_pts_map) == 0:
            return 2.0
        dists = np.hypot(self._scan_pts_map[:, 0] - wx,
                         self._scan_pts_map[:, 1] - wy)
        return float(min(2.0, float(np.min(dists))))

    def _is_path_safe(self, rx: float, ry: float, wx: float, wy: float) -> bool:
        """Verify safety at the carrot AND along the path segment from robot to carrot."""
        dist = math.hypot(wx - rx, wy - ry)
        if dist > 0.6:
            steps = max(2, int(dist / 0.30))
            for i in range(1, steps):
                t = i / float(steps)
                if t * dist < 0.45:
                    continue
                if not self._is_safe(rx + t * (wx - rx), ry + t * (wy - ry)):
                    return False
        return self._is_safe(wx, wy)

    def _lateral_clearance(self, wx: float, wy: float) -> float:
        best = self._scan_clearance(wx, wy)
        step = 0.1
        for r in np.arange(step, best, step):
            for deg in (0, 45, 90, 135, 180, 225, 270, 315):
                a = math.radians(deg)
                c = self._road_cost(wx + r * math.cos(a), wy + r * math.sin(a))
                if c != -1 and c >= self._safe_cost_max:
                    best = min(best, r)
                    break
        return best

    def _obstacle_ahead(self, rx_map: float, ry_map: float, yaw: float,
                        max_fwd: float = 2.1, half_w: float = 0.68) -> bool:
        """Return True when LiDAR sees an obstacle inside the forward bumper corridor."""
        if self._scan_pts_map is None or len(self._scan_pts_map) == 0:
            return False
        dx = self._scan_pts_map[:, 0] - rx_map
        dy = self._scan_pts_map[:, 1] - ry_map
        c, s = math.cos(yaw), math.sin(yaw)
        fwd = dx * c + dy * s
        lat = -dx * s + dy * c
        return bool(np.any((fwd > 0.50) & (fwd < max_fwd) & (np.abs(lat) < half_w)))

    def _stabilize_carrot(self, carrot: tuple, max_step_m: float = 0.45, alpha: float = 0.40) -> tuple:
        """Clamp single-frame projection spikes and smooth lane-following carrot in map frame."""
        if carrot is None:
            return None
        if self._smooth_carrot_xy is None:
            self._smooth_carrot_xy = (float(carrot[0]), float(carrot[1]))
            return self._smooth_carrot_xy
        px, py = self._smooth_carrot_xy
        dx, dy = float(carrot[0]) - px, float(carrot[1]) - py
        jump = math.hypot(dx, dy)
        if jump > 2.0:
            # Large intentional reset (e.g. new goal or post-avoidance re-entry)
            self._smooth_carrot_xy = (float(carrot[0]), float(carrot[1]))
            return self._smooth_carrot_xy
        if jump > max_step_m:
            scale = max_step_m / jump
            dx *= scale
            dy *= scale
        nx = px + alpha * dx
        ny = py + alpha * dy
        self._smooth_carrot_xy = (nx, ny)
        return self._smooth_carrot_xy

    def _select_synced_frame_and_mask(self):
        """Pair shared /perception/semantic_mask with its exact camera frame & stamp when available."""
        now_sec = self.get_clock().now().nanoseconds / 1e9
        if self._last_semantic_mask is not None and (now_sec - self._last_sem_stamp) < self._mask_stale_sec:
            sem_stamp = self._last_sem_header_stamp
            if sem_stamp is not None:
                target_ns = self._stamp_ns(sem_stamp)
                for s_ns, s_msg, img in reversed(self._img_ring):
                    if s_ns == target_ns:
                        return img, s_msg, self._last_semantic_mask, None
                # Closest fallback frame if ring buffer wrapped
                return self._last_img, sem_stamp, self._last_semantic_mask, None
            return self._last_img, self._last_img_stamp, self._last_semantic_mask, None

        if self._tracker.compiled is None and self._last_road_mask is not None and (now_sec - self._last_mask_stamp) < self._mask_stale_sec:
            return self._last_img, self._last_img_stamp, None, self._last_road_mask

        return self._last_img, self._last_img_stamp, None, None

    # ── Lane Boundary & Road Midpoint Extraction ───────────────────────────────

    def _extract_lane_corridor(self, frame: np.ndarray, pred_classes=None, road_mask_only=None):
        """
        Extracts curved ego-lane boundaries and road midpoint centerline using
        `NeuralLaneTracker` (reusing timestamp-matched `/perception/semantic_mask`).
        """
        fh, fw = frame.shape[:2]
        roi_y = max(0, min(fh - 21, int(fh * self._roi_top)))
        roi_h = max(1, fh - roi_y)

        res = self._tracker.process_frame(
            frame, pred_classes=pred_classes, road_mask_only=road_mask_only
        )
        self._last_enhanced_frame = res['enhanced']
        self._last_pred_classes = res['pred']
        self._last_is_mark = res['is_mark']
        self._last_curvature = res['curvature']
        self._last_luma = res['luma']
        self._last_boost = res['boost']

        detection_mode = res['mode']
        if detection_mode == "NO_ROAD" or not np.any(res['valid_rows']):
            drivable_corridor = np.zeros((fh, fw), dtype=np.uint8)
            self._last_pts_l = None
            self._last_pts_r = None
            return None, None, None, drivable_corridor, [], roi_y, roi_h, "NO_ROAD"

        left_profile = res['left_profile']
        right_profile = res['right_profile']
        mid_profile = res['mid_profile']
        drivable_corridor = res['corridor_mask']
        self._last_pts_l = res['pts_l']
        self._last_pts_r = res['pts_r']
        centerline_pts = [(float(x), float(y)) for x, y in reversed(res['pts_mid'])]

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

    @staticmethod
    def _px_in_drive_zone(cam_px, drivable_corridor: np.ndarray) -> bool:
        if cam_px is None or drivable_corridor is None:
            return False
        fh, fw = drivable_corridor.shape[:2]
        u, v = int(round(cam_px[0])), int(round(cam_px[1]))
        return 0 <= u < fw and 0 <= v < fh and int(drivable_corridor[v, u]) > 0

    def _pt_in_drive_zone(self, wx: float, wy: float, cam_pos: np.ndarray,
                          R_cam: np.ndarray, drivable_corridor: np.ndarray):
        cam_px = self._map_to_cam_px(wx, wy, cam_pos, R_cam)
        if self._px_in_drive_zone(cam_px, drivable_corridor):
            return cam_px
        return None

    def _limit_carrot_heading(self, carrot: tuple, fallback_px: tuple,
                              rx_map: float, ry_map: float, yaw: float,
                              cam_pos: np.ndarray, R_cam: np.ndarray,
                              drivable_corridor: np.ndarray):
        """Blend off-center midpoint carrots toward robot heading to avoid sharp turns."""
        if carrot is None:
            return None, fallback_px
        dx = float(carrot[0]) - rx_map
        dy = float(carrot[1]) - ry_map
        c, s = math.cos(yaw), math.sin(yaw)
        fwd = dx * c + dy * s
        lat = -dx * s + dy * c
        if fwd <= 0.25:
            return carrot, fallback_px

        max_lat = fwd * math.tan(self._max_carrot_heading_rad)
        if abs(lat) <= max_lat:
            return carrot, fallback_px

        clamped_lat = math.copysign(max_lat, lat)
        cx = rx_map + fwd * c - clamped_lat * s
        cy = ry_map + fwd * s + clamped_lat * c
        if not self._is_safe(cx, cy) or not self._is_path_hazard_free(rx_map, ry_map, cx, cy):
            return carrot, fallback_px
        cam_px = self._pt_in_drive_zone(cx, cy, cam_pos, R_cam, drivable_corridor)
        if cam_px is None:
            return carrot, fallback_px
        return (cx, cy), cam_px

    def _stabilize_in_drive_zone(self, raw_carrot: tuple, fallback_px: tuple,
                                 cam_pos: np.ndarray, R_cam: np.ndarray,
                                 drivable_corridor: np.ndarray):
        stab_carrot = self._stabilize_carrot(raw_carrot)
        stab_px = self._pt_in_drive_zone(
            stab_carrot[0], stab_carrot[1], cam_pos, R_cam, drivable_corridor
        )
        if stab_px is not None:
            return stab_carrot, stab_px
        self._smooth_carrot_xy = (float(raw_carrot[0]), float(raw_carrot[1]))
        return raw_carrot, fallback_px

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

        vis = (self._last_enhanced_frame if self._last_enhanced_frame is not None else frame).copy()
        fh, fw = vis.shape[:2]

        # 1. Blended Green Corridor Strictly Between the Two Lanes + Neural Lane Markings
        if drivable_corridor is not None and "NO ROAD" not in mode:
            c_mask = drivable_corridor > 0
            if np.any(c_mask):
                green = np.zeros_like(vis)
                green[c_mask] = (0, 220, 0)
                blended = cv2.addWeighted(vis, 0.65, green, 0.35, 0)
                vis[c_mask] = blended[c_mask]
            if self._last_is_mark is not None and self._last_is_mark.shape[:2] == (fh, fw):
                vis[self._last_is_mark] = (255, 255, 0)

        # 2. Draw Left and Right Lane Boundaries (Cyan)
        if "NO ROAD" not in mode:
            if self._last_pts_l and self._last_pts_r:
                l_pts = self._last_pts_l
                r_pts = self._last_pts_r
            elif left_profile is not None and right_profile is not None:
                l_pts = [(int(np.clip(left_profile[y], 0, fw - 1)), y + roi_y)
                         for y in range(0, roi_h, 4) if right_profile[y] > left_profile[y] + 10]
                r_pts = [(int(np.clip(right_profile[y], 0, fw - 1)), y + roi_y)
                         for y in range(0, roi_h, 4) if right_profile[y] > left_profile[y] + 10]
            else:
                l_pts, r_pts = [], []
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
                if "NAV2" in mode or "HOLD" in mode or "FALLBACK" in mode:
                    suffix = "[NAV2 GOAL]"
                elif "AVOID_OBSTACLE" in mode:
                    suffix = "[LANE AVOID]"
                elif "PROXIMITY" in mode:
                    suffix = "[FINAL GOAL]"
                else:
                    suffix = "[ROAD MIDPOINT]"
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

        # 4b. Draw Last Published Nav2 Goal (actual /goal_pose sent to Nav2)
        if self._last_pub_carrot is not None and cam_pos is not None and R_cam is not None:
            pub_px = self._map_to_cam_px(self._last_pub_carrot[0], self._last_pub_carrot[1], cam_pos, R_cam)
            if pub_px is not None:
                px, py = pub_px
                if 0 <= px < fw and 0 <= py < fh:
                    cv2.circle(vis, (px, py), 9, (255, 0, 255), 2, cv2.LINE_AA)
                    cv2.circle(vis, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.putText(
                        vis,
                        f"PUB ({self._last_pub_carrot[0]:.2f}, {self._last_pub_carrot[1]:.2f})",
                        (max(8, min(fw - 140, px + 12)), max(16, min(fh - 8, py + 18))),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 0, 255), 1, cv2.LINE_AA
                    )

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
                if right_profile[y] <= left_profile[y] + 10:
                    continue
                py_pip = int(np.clip(y * scale_y, 0, pip_h - 1))
                lx_pip = int(np.clip(left_profile[y] * scale_x, 0, pip_w - 1))
                rx_pip = int(np.clip(right_profile[y] * scale_x, 0, pip_w - 1))
                mx_pip = int(np.clip(mid_profile[y] * scale_x, 0, pip_w - 1))
                pts_left_pip.append((lx_pip, py_pip))
                pts_right_pip.append((rx_pip, py_pip))
                pts_mid_pip.append((mx_pip, py_pip))

            if len(pts_left_pip) >= 2:
                corridor_poly = pts_left_pip + pts_right_pip[::-1]
                cv2.fillPoly(bev_pip, [np.array(corridor_poly, dtype=np.int32)], (0, 90, 0))
                cv2.polylines(bev_pip, [np.array(pts_left_pip, dtype=np.int32)], False, (255, 255, 0), 2)
                cv2.polylines(bev_pip, [np.array(pts_right_pip, dtype=np.int32)], False, (255, 255, 0), 2)
                cv2.polylines(bev_pip, [np.array(pts_mid_pip, dtype=np.int32)], False, (0, 255, 255), 2)

            bot_pip_x, bot_pip_y = pip_w // 2, pip_h - 10
            cv2.circle(bev_pip, (bot_pip_x, bot_pip_y), 5, (0, 0, 255), -1)
            cv2.rectangle(bev_pip, (bot_pip_x - 6, bot_pip_y - 8), (bot_pip_x + 6, bot_pip_y + 4), (0, 0, 255), 1)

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

        cv2.putText(vis, f"BOT: ({rx_map:.2f}, {ry_map:.2f}) | CURVE: {self._last_curvature:.2f} | LUMA: {self._last_luma:.0f}",
                    (hud_x + 10, hud_y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)

        # 7. Show in Single Window
        if self._show_window:
            try:
                first_open = not getattr(self, '_window_initialized', False)
                if first_open:
                    cv2.namedWindow(self._win_name, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(self._win_name, fw, fh)
                    self._window_initialized = True
                cv2.imshow(self._win_name, vis)
                cv2.waitKey(1)
                if first_open:
                    _pin_x11_window_topmost(self._win_name)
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
            if (not self._final_published) or dist_moved > 0.05:
                self._last_pub_time = now_sec
                return True
            return False

        # Intermediate carrot update:
        # Distance between robot and currently active published carrot
        dist_robot_to_carrot = math.hypot(self._last_pub_carrot[0] - rx_map,
                                          self._last_pub_carrot[1] - ry_map)
        time_elapsed = now_sec - getattr(self, '_last_pub_time', 0.0)

        # Avoid preempting Nav2 repeatedly while it executes an avoidance arc:
        on_curve = self._last_curvature > 0.35
        shift_thresh = 0.65 if on_curve else 1.00
        shift_dt = 1.8 if on_curve else 2.5
        if (dist_robot_to_carrot < 0.85 and time_elapsed >= 1.0) or (dist_moved >= shift_thresh and time_elapsed >= shift_dt):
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
        self._pub_history.append((self.get_clock().now().nanoseconds * 1e-9,
                                  bool(is_final), float(carrot[0]), float(carrot[1])))
        self._last_pub_carrot = (carrot[0], carrot[1])
        self._final_published = bool(is_final)

    # ── Main Tick ──────────────────────────────────────────────────────────────

    def _tick(self):
        if self._last_img is None:
            return
        if self._paused:
            return

        frame, sync_stamp, pred_classes, road_mask_only = self._select_synced_frame_and_mask()
        if frame is None:
            return
        if (not self._allow_standalone_nn) and pred_classes is None and road_mask_only is None:
            return

        fh, fw = frame.shape[:2]
        if fw != self._img_w or fh != self._img_h:
            self._img_w, self._img_h = fw, fh
            self._fx, self._fy, self._cx, self._cy = compute_pinhole_intrinsics(fw, fh, self._hfov)

        # ── 1. TF: Robot & Camera in Map Frame (synced to capture timestamp) ──
        rx_map, ry_map, map_yaw = self._robot_x, self._robot_y, self._robot_yaw
        try:
            base_tf = self._lookup_tf_synced('map', 'base_link', sync_stamp)
            bt = base_tf.transform.translation
            rx_map, ry_map = bt.x, bt.y
            bq = base_tf.transform.rotation
            _, _, map_yaw = tf_transformations.euler_from_quaternion([bq.x, bq.y, bq.z, bq.w])
        except tf2_ros.TransformException:
            pass
        self._robot_map_xy = (rx_map, ry_map)   # used by _nav_status_cb (map frame, same as goals)

        cam_pos, R_cam = None, None
        try:
            cam_tf = self._lookup_tf_synced('map', 'camera_link', sync_stamp)
            t = cam_tf.transform.translation
            cam_pos = np.array([t.x, t.y, t.z], dtype=np.float64)
            R_cam = _qrot(cam_tf.transform.rotation)
        except tf2_ros.TransformException:
            pass

        # Fallback to nominal URDF camera extrinsics if camera_link TF pending
        if cam_pos is None or R_cam is None:
            c_y, s_y = math.cos(map_yaw), math.sin(map_yaw)
            c_p, s_p = math.cos(0.25), math.sin(0.25)
            R_rob = np.array([[c_y, -s_y, 0.0], [s_y, c_y, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            R_pitch = np.array([[c_p, 0.0, s_p], [0.0, 1.0, 0.0], [-s_p, 0.0, c_p]], dtype=np.float64)
            cam_pos = np.array([rx_map, ry_map, 0.0], dtype=np.float64) + R_rob @ np.array([0.15, 0.0, 1.0])
            R_cam = R_rob @ R_pitch

        # ── 2. Extract Road Corridor: Lane-First, Road-Fallback ───────────────
        left_profile, right_profile, mid_profile, drivable_corridor, centerline_pts, roi_y, roi_h, detection_mode = \
            self._extract_lane_corridor(frame, pred_classes=pred_classes, road_mask_only=road_mask_only)

        self._last_centerline_pts = centerline_pts
        self._last_drivable_corridor = drivable_corridor

        carrot = None
        target_cam_px = None
        mode = "IDLE"
        dist_to_goal = None

        # ── 3. Find Projected Midpoint & In-Lane Lateral Candidates ─────────
        projected_midpoints = []
        projected_laterals = []
        if detection_mode != "NO_ROAD" and centerline_pts:
            has_profiles = (left_profile is not None and right_profile is not None)
            for u_mid, v_full in centerline_pts:
                u_i, v_i = int(round(u_mid)), int(round(v_full))
                if self._px_in_drive_zone((u_i, v_i), drivable_corridor):
                    pt_ground = self._px_to_ground(u_mid, v_full, cam_pos, R_cam)
                    if pt_ground is not None:
                        d = math.hypot(pt_ground[0] - rx_map, pt_ground[1] - ry_map)
                        projected_midpoints.append({
                            'cam_px': (u_i, v_i),
                            'ground': pt_ground,
                            'dist': d,
                            'lat_frac': 0.0,
                        })

                if has_profiles:
                    row_idx = max(0, min(roi_h - 1, v_i - roi_y))
                    half_w_px = 0.5 * max(0.0, float(right_profile[row_idx] - left_profile[row_idx]))
                    if half_w_px >= 25.0:
                        for frac in (-0.35, 0.35, -0.58, 0.58):
                            u_lat = float(np.clip(u_mid + frac * half_w_px, 0, fw - 1))
                            u_lat_i = int(round(u_lat))
                            if not self._px_in_drive_zone((u_lat_i, v_i), drivable_corridor):
                                continue
                            pt_lat = self._px_to_ground(u_lat, v_full, cam_pos, R_cam)
                            if pt_lat is not None:
                                d_lat = math.hypot(pt_lat[0] - rx_map, pt_lat[1] - ry_map)
                                projected_laterals.append({
                                    'cam_px': (u_lat_i, v_i),
                                    'ground': pt_lat,
                                    'dist': d_lat,
                                    'lat_frac': frac,
                                })

        # ── 4. Goal-Directed or Autonomous Lane Centering ───────────────────────
        if self._final_goal is not None:
            gx = self._final_goal.pose.position.x
            gy = self._final_goal.pose.position.y
            dist_to_goal = math.hypot(gx - rx_map, gy - ry_map)

            # Passed-the-goal check: goal is behind the robot, close, and we are now moving away
            # from it (closest approach already happened). MPPI cannot reverse, so treat as reached.
            along = (gx - rx_map) * math.cos(map_yaw) + (gy - ry_map) * math.sin(map_yaw)
            moving_away = dist_to_goal > self._min_goal_dist + 0.05
            self._min_goal_dist = min(self._min_goal_dist, dist_to_goal)
            passed_goal = (self._final_locked and along < 0.0 and moving_away
                           and dist_to_goal < self._goal_pass_r)

            # Check if Goal Reached (within tolerance, or just passed it)
            if dist_to_goal < self._goal_tol or passed_goal:
                source = 'carrot tolerance' if dist_to_goal < self._goal_tol else 'passed goal'
                self._finish_final_goal(gx, gy, dist_to_goal, source, cancel_nav2=True)
                mode = "GOAL REACHED"
                self._render_and_show_debug(frame, drivable_corridor, left_profile, right_profile,
                                            mid_profile, centerline_pts, None, None,
                                            mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam, roi_y, roi_h)
                return

            # Direct Final Goal Mode (use_carrot=False): send /final_goal once to Nav2 without carrot preemption
            if not self._use_carrot:
                carrot = (gx, gy)
                target_cam_px = self._map_to_cam_px(gx, gy, cam_pos, R_cam)
                mode = "DIRECT_FINAL_GOAL"
                self._avoid_mode = False
                self._avoid_target = None
                if (not self._final_published) or self._last_pub_carrot is None or math.hypot(
                    self._last_pub_carrot[0] - gx, self._last_pub_carrot[1] - gy
                ) > 0.05:
                    self._publish_carrot(carrot, rx_map, ry_map, is_final=True)
                self._render_and_show_debug(frame, drivable_corridor, left_profile, right_profile,
                                            mid_profile, centerline_pts, carrot, target_cam_px,
                                            mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam, roi_y, roi_h)
                return

            # Proximity Zone: snap carrot to final goal
            proximity_threshold = max(self._goal_tol * 2.0, self._carrot_dist * 0.8, self._final_snap_dist)
            # Goal is level with or behind the robot (lane passes it off to the side): lock on now,
            # otherwise lane carrots keep running past the goal.
            goal_abeam = along <= 0.5 and dist_to_goal < self._final_abeam_max
            if not self._final_locked and (dist_to_goal < proximity_threshold or goal_abeam):
                self.get_logger().info(
                    f'Locking onto final goal ({gx:.2f}, {gy:.2f}): dist={dist_to_goal:.2f}m '
                    f'ahead={along:.2f}m ({"goal level/behind" if goal_abeam and dist_to_goal >= proximity_threshold else "within snap zone"})')
            if dist_to_goal < proximity_threshold or goal_abeam or self._final_locked:
                # Once inside the zone, stay locked on the final goal: never go back to lane
                # carrots for this goal (prevents carrots running ahead after an overshoot).
                self._final_locked = True
                carrot = (gx, gy)
                target_cam_px = self._map_to_cam_px(gx, gy, cam_pos, R_cam)
                mode = "PROXIMITY_SNAP"
                self._avoid_mode = False
                self._avoid_target = None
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

            # Pull lookahead slightly closer on sharp curves to avoid cutting corners
            eff_carrot_dist = self._carrot_dist * (1.0 - 0.30 * min(1.0, self._last_curvature))
            avoid_carrot_dist = max(eff_carrot_dist, min(2.1, self._max_carrot_dist))
            now_sec = self.get_clock().now().nanoseconds * 1e-9
            obs_ahead = self._obstacle_ahead(rx_map, ry_map, map_yaw)

            # Hold active Nav2 avoidance plan only until lock expires so side carrots can be re-evaluated
            if self._avoid_mode and self._avoid_target is not None:
                is_avoid_final = (self._avoid_target[0] == gx and self._avoid_target[1] == gy)
                if now_sec < self._avoid_lock_until:
                    avoid_px = self._pt_in_drive_zone(
                        self._avoid_target[0], self._avoid_target[1], cam_pos, R_cam, drivable_corridor
                    )
                    if is_avoid_final or avoid_px is not None:
                        dist_avoid = math.hypot(self._avoid_target[0] - rx_map, self._avoid_target[1] - ry_map)
                        if dist_avoid > 0.65:
                            carrot = self._avoid_target
                            target_cam_px = self._map_to_cam_px(carrot[0], carrot[1], cam_pos, R_cam) if is_avoid_final else avoid_px
                            mode = "NAV2_AVOID_LOCK"
                            self._render_and_show_debug(frame, drivable_corridor, left_profile, right_profile,
                                                        mid_profile, centerline_pts, carrot, target_cam_px,
                                                        mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam, roi_y, roi_h)
                            return
                    else:
                        self._avoid_mode = False
                        self._avoid_target = None

            best_score = float('inf')
            center_blocked_by_hazard = False
            min_mid_dist = 1.35 if obs_ahead else max(self._min_proj, min(0.8, eff_carrot_dist * 0.5))
            for cand in projected_midpoints:
                pt = cand['ground']
                d = cand['dist']
                if d < min_mid_dist or d > self._max_carrot_dist or d > dist_to_goal:
                    continue
                if not self._is_path_hazard_free(rx_map, ry_map, pt[0], pt[1]):
                    center_blocked_by_hazard = True
                    continue

                # Progress along goal ray (allow slight negative projection on >90 deg curves
                # so the robot stays on the road curve instead of cutting off-road)
                c_vec = np.array([pt[0] - rx_map, pt[1] - ry_map])
                proj = float(np.dot(c_vec, goal_dir))
                if proj <= -0.25 * max(d, 0.1):
                    continue

                clearance = min(1.0, self._lateral_clearance(pt[0], pt[1]))
                progress_norm = proj / max(d, 0.1)
                wall_penalty = 0.0 if self._is_safe(pt[0], pt[1]) else 0.75
                score = abs(d - eff_carrot_dist) - 0.12 * clearance - 0.35 * progress_norm + wall_penalty
                if score < best_score:
                    best_score = score
                    carrot = pt
                    target_cam_px = cand['cam_px']
                    mode = "LANE_FOLLOW_GOAL" if detection_mode == "LANE_CENTERING" else "ROAD_FOLLOW_GOAL"

            if carrot is not None:
                carrot, target_cam_px = self._limit_carrot_heading(
                    carrot, target_cam_px, rx_map, ry_map, map_yaw,
                    cam_pos, R_cam, drivable_corridor
                )
                carrot, target_cam_px = self._stabilize_in_drive_zone(
                    carrot, target_cam_px, cam_pos, R_cam, drivable_corridor
                )

            if carrot is not None:
                if not obs_ahead:
                    self._clear_lane_streak += 1
                    if self._clear_lane_streak >= 2:
                        self._avoid_mode = False
                        self._avoid_target = None
                        self._avoid_side_sign = 0
                else:
                    self._clear_lane_streak = 0
            else:
                self._clear_lane_streak = 0

            # In-lane lateral avoidance: ONLY when a physical hazard (LiDAR obstacle or pothole) blocks centerline
            if carrot is None and (obs_ahead or center_blocked_by_hazard) and projected_laterals:
                best_lat_score = float('inf')
                chosen_side = 0
                for cand in projected_laterals:
                    pt = cand['ground']
                    d = cand['dist']
                    if d > self._max_carrot_dist or d > dist_to_goal:
                        continue
                    if not self._is_safe(pt[0], pt[1]):
                        continue
                    c_vec = np.array([pt[0] - rx_map, pt[1] - ry_map])
                    proj = float(np.dot(c_vec, goal_dir))
                    if proj <= -0.25 * max(d, 0.1):
                        continue
                    clearance = self._lateral_clearance(pt[0], pt[1])
                    progress_norm = proj / max(d, 0.1)
                    side_sign = -1 if cand['lat_frac'] < 0.0 else 1
                    side_flip_penalty = 0.0
                    if self._avoid_side_sign != 0 and now_sec < self._avoid_side_until and side_sign != self._avoid_side_sign:
                        side_flip_penalty = 0.85
                    score = (
                        abs(d - avoid_carrot_dist)
                        - 0.65 * clearance
                        - 0.30 * progress_norm
                        + 0.30 * abs(cand['lat_frac'])
                        + side_flip_penalty
                    )
                    if score < best_lat_score:
                        best_lat_score = score
                        carrot = pt
                        target_cam_px = cand['cam_px']
                        chosen_side = side_sign
                        mode = "LANE_AVOID_OBSTACLE"
                if carrot is not None and chosen_side != 0:
                    self._avoid_side_sign = chosen_side
                    self._avoid_side_until = now_sec + 4.0
                    self._avoid_mode = True
                    self._avoid_target = carrot
                    self._avoid_lock_until = now_sec + 3.5

            # Verified bypass / global Nav2 route fallback (NEVER publish unverified DIRECT_NAV_GOAL)
            if carrot is None:
                self._streak += 1
                held_px = (
                    self._pt_in_drive_zone(
                        self._last_pub_carrot[0], self._last_pub_carrot[1], cam_pos, R_cam, drivable_corridor
                    )
                    if self._last_pub_carrot is not None else None
                )
                if (
                    not (obs_ahead or center_blocked_by_hazard)
                    and self._streak < 4
                    and self._last_pub_carrot is not None
                    and held_px is not None
                    and math.hypot(self._last_pub_carrot[0] - rx_map, self._last_pub_carrot[1] - ry_map) > 0.6
                    and self._is_hazard_free(self._last_pub_carrot[0], self._last_pub_carrot[1])
                ):
                    carrot = self._last_pub_carrot
                    target_cam_px = held_px
                    mode = "HOLD_AVOID_CARROT"
                else:
                    goal_yaw = math.atan2(goal_dy, goal_dx)
                    safe_fb = self._fallback_carrot(rx_map, ry_map, goal_dir, goal_yaw, dist_to_goal)
                    fb_px = (
                        self._pt_in_drive_zone(safe_fb[0], safe_fb[1], cam_pos, R_cam, drivable_corridor)
                        if safe_fb is not None else None
                    )
                    if safe_fb is not None and fb_px is not None and not obs_ahead:
                        carrot = safe_fb
                        target_cam_px = fb_px
                        mode = "SAFE_FALLBACK_CARROT"
                    else:
                        # Hand /final_goal directly to SmacPlanner2D so Nav2 plans globally around obstacles
                        carrot = (gx, gy)
                        target_cam_px = self._map_to_cam_px(carrot[0], carrot[1], cam_pos, R_cam)
                        mode = "NAV2_GLOBAL_BYPASS"
                    if obs_ahead or center_blocked_by_hazard:
                        self._avoid_mode = True
                        self._avoid_target = carrot
                        self._avoid_lock_until = now_sec + 4.5
            else:
                self._streak = 0

            # Publish carrot to Nav2 (throttle global bypass preemptions)
            is_final = (carrot[0] == gx and carrot[1] == gy)
            if mode == "NAV2_GLOBAL_BYPASS":
                time_since_pub = now_sec - self._last_pub_time
                if (
                    self._last_pub_carrot is None
                    or (
                        math.hypot(self._last_pub_carrot[0] - gx, self._last_pub_carrot[1] - gy) > 0.10
                        and time_since_pub >= 2.0
                    )
                ):
                    self._last_pub_time = now_sec
                    self._publish_carrot(carrot, rx_map, ry_map, is_final=True)
            elif self._should_publish(carrot, rx_map, ry_map, is_final=is_final):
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
            eff_carrot_dist = self._carrot_dist * (1.0 - 0.30 * min(1.0, self._last_curvature))
            obs_ahead = self._obstacle_ahead(rx_map, ry_map, map_yaw)
            min_mid_dist = 1.35 if obs_ahead else max(self._min_proj, min(0.8, eff_carrot_dist * 0.5))
            best_score = float('inf')
            center_blocked_by_hazard = False
            for cand in projected_midpoints:
                pt = cand['ground']
                d = cand['dist']
                if d < min_mid_dist or d > self._max_carrot_dist:
                    continue
                if not self._is_path_hazard_free(rx_map, ry_map, pt[0], pt[1]):
                    center_blocked_by_hazard = True
                    continue
                wall_penalty = 0.0 if self._is_safe(pt[0], pt[1]) else 0.75
                score = abs(d - eff_carrot_dist) + wall_penalty
                if score < best_score:
                    best_score = score
                    carrot = pt
                    target_cam_px = cand['cam_px']

            if carrot is not None:
                carrot, target_cam_px = self._limit_carrot_heading(
                    carrot, target_cam_px, rx_map, ry_map, map_yaw,
                    cam_pos, R_cam, drivable_corridor
                )
                carrot, target_cam_px = self._stabilize_in_drive_zone(
                    carrot, target_cam_px, cam_pos, R_cam, drivable_corridor
                )

            # In-lane lateral avoidance in autonomous/preview mode ONLY on physical hazard
            if carrot is None and (obs_ahead or center_blocked_by_hazard) and projected_laterals:
                best_lat_score = float('inf')
                for cand in projected_laterals:
                    pt = cand['ground']
                    if not self._is_safe(pt[0], pt[1]):
                        continue
                    clearance = self._lateral_clearance(pt[0], pt[1])
                    score = abs(cand['dist'] - eff_carrot_dist) - 0.65 * clearance + 0.35 * abs(cand['lat_frac'])
                    if score < best_lat_score:
                        best_lat_score = score
                        carrot = pt
                        target_cam_px = cand['cam_px']
                        mode = "LANE_AVOID_OBSTACLE"

            # If no point passed safety, pick safe fallback along road centerline inside drive zone
            if carrot is None and len(projected_midpoints) > 0:
                mid_idx = min(len(projected_midpoints) - 1, len(projected_midpoints) // 2)
                carrot, target_cam_px = self._stabilize_in_drive_zone(
                    projected_midpoints[mid_idx]['ground'],
                    projected_midpoints[mid_idx]['cam_px'],
                    cam_pos, R_cam, drivable_corridor,
                )

            # Publish autonomous midpoint carrot if enabled and use_carrot is active
            if carrot is not None and self._publish_without_goal and self._use_carrot:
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
