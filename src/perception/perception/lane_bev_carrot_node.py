"""
lane_bev_carrot_node.py  v5
---------------------------
CHANGELOG vs v4
---------------
* Removed _publish_stop() — it published robot odom coords with frame_id='map',
  causing nav goals to land at wrong map positions (the "random ass" destinations
  visible in logs as 17.x goals when robot is at 23.x).

* Added _fallback_carrot(fwd) — when BEV lane fit finds no safe carrot, sweeps
  a grid of points directly ahead at varying distances and lateral offsets,
  returning the first that passes _is_safe().

* Added _straight_ahead_carrot(dist) — unconditional last resort: place the
  carrot dist metres ahead along the robot's current heading.  No safety check.
  This guarantees the robot always has somewhere to go and never stops dead.

* _tick() fallback chain:
    BEV lane fit carrot  →  lateral sweep fallback  →  straight-ahead crawl

Safety: TWO independent obstacle checks per candidate (unchanged from v4):
  1. road_costmap  (/perception/road_costmap, map frame, 5 Hz)
  2. LaserScan     (/scan, real-time)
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

_R_OPT = np.array([[0,0,1],[-1,0,0],[0,-1,0]], dtype=np.float64)

def _qrot(q):
    qx,qy,qz,qw = q.x,q.y,q.z,q.w
    return np.array([
        [1-2*(qy*qy+qz*qz), 2*(qx*qy-qz*qw),  2*(qx*qz+qy*qw)],
        [2*(qx*qy+qz*qw),  1-2*(qx*qx+qz*qz),  2*(qy*qz-qx*qw)],
        [2*(qx*qz-qy*qw),   2*(qy*qz+qx*qw), 1-2*(qx*qx+qy*qy)],
    ], dtype=np.float64)


class LaneBevCarrotNode(Node):

    def __init__(self):
        super().__init__('lane_bev_carrot')

        self.declare_parameter('carrot_dist_m',          2.0)
        self.declare_parameter('goal_tolerance',          0.8)
        self.declare_parameter('publish_rate',            5.0)
        self.declare_parameter('camera_hfov',             1.047)
        self.declare_parameter('image_width',             640)
        self.declare_parameter('image_height',            480)
        self.declare_parameter('min_proj_m',              0.2)
        self.declare_parameter('max_proj_m',              6.0)
        self.declare_parameter('n_bev_samples',           50)
        self.declare_parameter('fit_cache_sec',           1.0)
        self.declare_parameter('no_carrot_stop_streak',   3)   # kept for logging only
        self.declare_parameter('safe_cost_max',           50)
        self.declare_parameter('min_clear_m',             0.70) # safe clearance from laser scan for 80cm bot
        self.declare_parameter('safety_radius',           0.45) # 45cm: accommodates 40cm half-width of 80x80cm bot
        self.declare_parameter('max_carrot_dist_m',       4.0)
        self.declare_parameter('show_window',             True)
        self.declare_parameter('show_debug',              True)
        self.declare_parameter('window_name',             'Mercury UGV - Lane Carrot Tracking')
        

        # ── NEW: fallback parameters ───────────────────────────────────────────
        # Lateral sweep: distances and offsets tried when BEV carrot fails
        self.declare_parameter('fallback_dists_m',    [1.0, 0.75, 1.5])
        self.declare_parameter('fallback_laterals_m', [0.0, -0.3, 0.3, -0.6, 0.6])
        # Straight-ahead crawl distance when even lateral sweep fails
        self.declare_parameter('straight_ahead_dist_m', 0.75)

        p = lambda n: self.get_parameter(n).value
        self._carrot_dist     = float(p('carrot_dist_m'))
        self._goal_tol        = float(p('goal_tolerance'))
        rate                  = float(p('publish_rate'))
        hfov                  = float(p('camera_hfov'))
        img_w                 = int(p('image_width'))
        img_h                 = int(p('image_height'))
        self._min_proj        = float(p('min_proj_m'))
        self._max_proj        = float(p('max_proj_m'))
        self._n_samples       = int(p('n_bev_samples'))
        self._fit_cache_sec   = float(p('fit_cache_sec'))
        self._stop_max        = int(p('no_carrot_stop_streak'))
        self._safe_cost_max   = int(p('safe_cost_max'))
        self._min_clear_m     = float(p('min_clear_m'))
        self._safety_r        = float(p('safety_radius'))
        self._max_carrot_dist = float(p('max_carrot_dist_m'))
        self._show_window     = bool(p('show_window'))
        self._show_debug      = bool(p('show_debug'))
        self._win_name        = str(p('window_name'))

        self._fallback_dists    = list(p('fallback_dists_m'))
        self._fallback_laterals = list(p('fallback_laterals_m'))
        self._straight_dist     = float(p('straight_ahead_dist_m'))

        self._fx = (img_w/2.0)/math.tan(hfov/2.0)
        self._cx = img_w/2.0
        self._cy = img_h/2.0

        self._pothole_grid = None
        self._pothole_info = None

        pkg = get_package_share_directory('perception')
        def _load(n): return json.load(open(os.path.join(pkg,'config',n)))
        bev  = _load('bev_config.json')
        road = _load('road_config.json')
        sw   = _load('sliding_window_config.json')

        src = np.float32(bev['src_points'])
        dst = np.float32(bev['dst_points'])
        self._M     = cv2.getPerspectiveTransform(src, dst)
        self._M_inv = cv2.getPerspectiveTransform(dst, src)
        self._bev_w = int(np.max(dst[:,0]))
        self._bev_h = int(np.max(dst[:,1]))
        self._road_v_min = int(road['v_min'])
        self._road_v_max = int(road['v_max'])
        self._road_s_max = int(road.get('s_max',255))
        self._win_h = max(1, int(sw['window_height']))

        self._last_fit_robot = (0.0, 0.0)

        # state
        self._final_goal      = None
        self._robot_x = self._robot_y = self._robot_yaw = 0.0
        self._last_img        = None
        self._last_fit        = None
        self._last_fit_stamp  = None
        self._streak          = 0
        self._goal_reached    = False
        self._last_pub_carrot = None

        # road costmap
        self._road_grid = None
        self._road_info = None

        # laser scan points in map frame
        self._scan_pts_map: np.ndarray | None = None

        self._tf_buf = tf2_ros.Buffer()
        self._tf_lis = tf2_ros.TransformListener(self._tf_buf, self)
        self._bridge = CvBridge()

        sq = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.BEST_EFFORT,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST, depth=1)
        lq = rclpy.qos.QoSProfile(
            reliability=rclpy.qos.ReliabilityPolicy.RELIABLE,
            durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL,
            history=rclpy.qos.HistoryPolicy.KEEP_LAST, depth=1)

        self.create_subscription(PoseStamped,  '/final_goal',                   self._goal_cb,    10)
        self.create_subscription(Odometry,     '/diff_drive_controller/odom',   self._odom_cb,    10)
        self.create_subscription(Image,        '/camera/image_raw',             self._img_cb,     sq)
        self.create_subscription(Image,        '/perception/road_mask',         self._road_mask_cb, sq)
        self.create_subscription(OccupancyGrid,'/perception/road_costmap',      self._road_cb,    lq)
        self.create_subscription(LaserScan,    '/scan',                         self._scan_cb,    sq)
        self.create_subscription(OccupancyGrid, '/perception/pothole_costmap', self._pothole_cb, lq)
        self._last_road_mask = None

        self._pub = self.create_publisher(PoseStamped, '/goal_pose', 10)
        self._carrot_debug_pub = self.create_publisher(Image, '/perception/carrot_debug/image', sq)
        self.create_timer(1.0/rate, self._tick)
        self.get_logger().info(
            f'LaneBevCarrotNode v5 | safe_cost={self._safe_cost_max} '
            f'min_clear={self._min_clear_m}m | '
            f'fallback_dists={self._fallback_dists} '
            f'straight_ahead={self._straight_dist}m')
        self._paused = False
        self.create_subscription(Bool, '/start', self._start_cb, 10)
        self.create_subscription(Bool, '/done',  self._done_cb,  10)
    # ── callbacks ──────────────────────────────────────────────────────

    def _goal_cb(self, msg: PoseStamped):
        self._final_goal  = msg
        self._streak      = 0
        self._goal_reached = False
        self._last_pub_carrot = None
        self.get_logger().info(
            f'Received /final_goal at ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})')

    def _odom_cb(self, msg):
        self._robot_x = msg.pose.pose.position.x
        self._robot_y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        _,_,self._robot_yaw = tf_transformations.euler_from_quaternion(
            [q.x,q.y,q.z,q.w])

    def _img_cb(self, msg):
        try: self._last_img = self._bridge.imgmsg_to_cv2(msg,'bgr8')
        except: pass

    def _road_mask_cb(self, msg):
        try: self._last_road_mask = self._bridge.imgmsg_to_cv2(msg, 'mono8')
        except: pass

    def _road_cb(self, msg: OccupancyGrid):
        self._road_info = msg.info
        self._road_grid = msg.data
    
    def _pothole_cb(self, msg: OccupancyGrid):
        self._pothole_info = msg.info
        self._pothole_grid = msg.data

    def _scan_cb(self, msg: LaserScan):
        """Convert scan to map-frame point cloud and cache it."""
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
                pts.append((p[0]+t.x, p[1]+t.y))
            angle += msg.angle_increment

        self._scan_pts_map = np.array(pts, dtype=np.float64) if pts else None

    # ── safety checks ──────────────────────────────────────────────────

    def _road_cost(self, wx, wy) -> int:
        if self._road_grid is None: return -1
        info = self._road_info
        col = int((wx - info.origin.position.x) / info.resolution)
        row = int((wy - info.origin.position.y) / info.resolution)
        if not (0 <= col < info.width and 0 <= row < info.height): return -1
        return int(self._road_grid[row * info.width + col])
    
    def _pothole_cost(self, wx, wy) -> int:
        if self._pothole_grid is None: return -1
        info = self._pothole_info
        col = int((wx - info.origin.position.x) / info.resolution)
        row = int((wy - info.origin.position.y) / info.resolution)
        if not (0 <= col < info.width and 0 <= row < info.height): return -1
        return int(self._pothole_grid[row * info.width + col])

    def _is_safe(self, wx, wy) -> bool:
        check_pts = [(wx, wy)]
        for deg in (0, 90, 180, 270, 45, 135, 225, 315):
            a = math.radians(deg)
            check_pts.append((wx + self._safety_r * math.cos(a),
                              wy + self._safety_r * math.sin(a)))
        for px, py in check_pts:
            c = self._road_cost(px, py)
            if c != -1 and c >= self._safe_cost_max:
                return False
            
        # --- POTHOLE CHECK (larger radius — hard avoidance) ---
        pothole_r = 0.9  # metres — carrot must stay this far from any pothole cell
        for deg in range(0, 360, 30):
            a = math.radians(deg)
            pc = self._pothole_cost(wx + pothole_r * math.cos(a),
                                    wy + pothole_r * math.sin(a))
            if pc != -1 and pc >= 50:
                return False
        if self._pothole_cost(wx, wy) >= 50:
            return False
        # ------------------------------------------------------
        
        if self._scan_pts_map is not None and len(self._scan_pts_map) > 0:
            dists = np.hypot(self._scan_pts_map[:, 0] - wx,
                             self._scan_pts_map[:, 1] - wy)
            if np.any(dists < self._min_clear_m):
                return False
        return True

    # ── BEV road fit ───────────────────────────────────────────────────

    def _road_fit(self, bev):
        # 1. Primary: Neural/adaptive road corridor mask (zero-tuning)
        if self._last_road_mask is not None:
            try:
                mask = cv2.warpPerspective(self._last_road_mask, self._M, (self._bev_w, self._bev_h))
                k = np.ones((5, 5), np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
                h = mask.shape[0]
                xs, ys = [], []
                y = h
                while y > 0:
                    y0 = max(0, y - self._win_h)
                    cols = np.where(np.any(mask[y0:y, :] > 128, axis=0))[0]
                    if len(cols) >= 2:
                        xs.append(int((int(cols[0]) + int(cols[-1])) / 2))
                        ys.append((y0 + y) // 2)
                    y -= self._win_h
                if len(xs) >= 3:
                    return np.polyfit(ys, xs, 2)
            except Exception:
                pass

        # 2. Secondary Fallback: HSV thresholding from config
        hsv  = cv2.cvtColor(bev, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv,
            np.array([0,0,self._road_v_min]),
            np.array([180,self._road_s_max,self._road_v_max]))
        k = np.ones((5,5),np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
        h = mask.shape[0]
        xs,ys = [],[]
        y = h
        while y > 0:
            y0 = max(0, y-self._win_h)
            cols = np.where(np.any(mask[y0:y,:]>0, axis=0))[0]
            if len(cols) >= 2:
                xs.append(int((int(cols[0])+int(cols[-1]))/2))
                ys.append((y0+y)//2)
            y -= self._win_h
        return np.polyfit(ys,xs,2) if len(xs)>=3 else None

    # ── projection ─────────────────────────────────────────────────────

    def _bev_to_ground(self, u_bev, v_bev, cam_pos, R_cam):
        pt = cv2.perspectiveTransform(
            np.array([[[u_bev,v_bev]]],dtype=np.float32), self._M_inv)[0,0]
        ray = R_cam @ (_R_OPT @ np.array(
            [(pt[0]-self._cx)/self._fx,
             (pt[1]-self._cy)/self._fx, 1.0]))
        if ray[2] >= -1e-4: return None
        lam = -cam_pos[2]/ray[2]
        if lam <= 0: return None
        wx = cam_pos[0]+lam*ray[0]; wy = cam_pos[1]+lam*ray[1]
        if not (self._min_proj <= math.hypot(wx-cam_pos[0],wy-cam_pos[1]) <= self._max_proj):
            return None
        return wx, wy

    def _map_to_cam_px(self, wx: float, wy: float, cam_pos: np.ndarray, R_cam: np.ndarray) -> tuple | None:
        """Project a map-frame ground point (wx, wy, 0.0) into camera image pixel (u, v)."""
        if cam_pos is None or R_cam is None:
            return None
        dp_map = np.array([wx - cam_pos[0], wy - cam_pos[1], -cam_pos[2]], dtype=np.float64)
        p_link = R_cam.T @ dp_map
        p_opt = _R_OPT.T @ p_link
        if p_opt[2] <= 0.05:
            return None
        u = int(round(self._cx + (self._fx * p_opt[0]) / p_opt[2]))
        v = int(round(self._cy + (self._fx * p_opt[1]) / p_opt[2]))
        return (u, v)

    def _bev_to_cam_px(self, u_bev: float, v_bev: float) -> tuple:
        """Project BEV pixel (u, v) to camera image pixel (u, v) via M_inv."""
        pt = cv2.perspectiveTransform(
            np.array([[[u_bev, v_bev]]], dtype=np.float32), self._M_inv)[0, 0]
        return (int(round(pt[0])), int(round(pt[1])))

    def _render_and_show_debug(self, bev, fit, carrot, best_bev_pt, mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam):
        """Renders live camera view with green road corridor, fitted centerline curve, carrot bullseye, and BEV inset."""
        if not (self._show_window or self._show_debug):
            return
        if self._last_img is None:
            return

        vis = self._last_img.copy()
        fh, fw = vis.shape[:2]

        # 1. Overlay Drivable Corridor from Neural Mask
        if self._last_road_mask is not None:
            try:
                rm = self._last_road_mask
                if rm.shape[:2] != (fh, fw):
                    rm = cv2.resize(rm, (fw, fh), interpolation=cv2.INTER_NEAREST)
                green = np.zeros_like(vis)
                green[rm > 128] = (0, 220, 0)
                vis = cv2.addWeighted(vis, 0.75, green, 0.35, 0)
            except Exception:
                pass

        # 2. Draw 3D-Projected Fitted Centerline Polynomial Curve
        if fit is not None:
            poly_cam_pts = []
            for v in np.linspace(self._bev_h - 1, 0, 35):
                u = float(np.clip(fit[0] * v**2 + fit[1] * v + fit[2], 0, self._bev_w - 1))
                cu, cv = self._bev_to_cam_px(u, v)
                if -50 <= cu < fw + 50 and -50 <= cv < fh + 50:
                    poly_cam_pts.append((cu, cv))
            if len(poly_cam_pts) >= 2:
                cv2.polylines(vis, [np.array(poly_cam_pts, dtype=np.int32)], False, (255, 255, 0), 4, cv2.LINE_AA)

        # 3. Determine Carrot Location in Camera Pixels
        target_cam_px = None
        if best_bev_pt is not None:
            target_cam_px = self._bev_to_cam_px(best_bev_pt[0], best_bev_pt[1])
        elif carrot is not None and cam_pos is not None and R_cam is not None:
            target_cam_px = self._map_to_cam_px(carrot[0], carrot[1], cam_pos, R_cam)

        # 4. Draw Carrot Target & Guidance Vector
        dist_str = ""
        if carrot is not None:
            c_dist = math.hypot(carrot[0] - rx_map, carrot[1] - ry_map)
            dist_str = f" {c_dist:.1f}m"

        if target_cam_px is not None:
            tx, ty = target_cam_px
            if 0 <= tx < fw and 0 <= ty < fh:
                # Guidance arrow from robot forward bottom-center
                bot_px = (fw // 2, fh - 15)
                cv2.arrowedLine(vis, bot_px, (tx, ty), (0, 255, 255), 3, tipLength=0.04)

                # Bullseye Target
                cv2.circle(vis, (tx, ty), 22, (0, 0, 255), 3, cv2.LINE_AA)       # Outer red ring
                cv2.circle(vis, (tx, ty), 13, (0, 140, 255), -1, cv2.LINE_AA)    # Orange ring
                cv2.circle(vis, (tx, ty), 5, (255, 255, 255), -1, cv2.LINE_AA)   # White core
                # Crosshairs
                cv2.line(vis, (tx - 30, ty), (tx + 30, ty), (0, 0, 255), 2, cv2.LINE_AA)
                cv2.line(vis, (tx, ty - 30), (tx, ty + 30), (0, 0, 255), 2, cv2.LINE_AA)

                # Floating Tag
                c_lbl = f"({carrot[0]:.2f}, {carrot[1]:.2f})" if carrot else ""
                tag = f"CARROT TARGET {c_lbl}{dist_str}"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 2)
                bx0 = max(10, min(fw - tw - 20, tx + 18))
                by0 = max(th + 10, min(fh - 15, ty - 10))
                cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 0), -1)
                cv2.rectangle(vis, (bx0 - 4, by0 - th - 4), (bx0 + tw + 4, by0 + 4), (0, 0, 255), 1)
                cv2.putText(vis, tag, (bx0, by0), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
            else:
                # Target is outside screen bounds
                arrow_x = int(np.clip(tx, 40, fw - 40))
                c_lbl = f"({carrot[0]:.2f}, {carrot[1]:.2f})" if carrot else ""
                cv2.putText(vis, f"^ CARROT AHEAD {c_lbl}{dist_str} ^",
                            (max(20, arrow_x - 130), 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)

        # 5. Top-Right Picture-in-Picture (PiP) BEV Inset
        if bev is not None:
            try:
                pip_w, pip_h = 220, 110
                bev_pip = cv2.resize(bev, (pip_w, pip_h))
                if fit is not None:
                    bev_pts = []
                    for v_pip in np.linspace(pip_h - 1, 0, 25):
                        v_orig = (v_pip / float(pip_h)) * self._bev_h
                        u_orig = fit[0] * v_orig**2 + fit[1] * v_orig + fit[2]
                        u_pip = int(np.clip((u_orig / float(self._bev_w)) * pip_w, 0, pip_w - 1))
                        bev_pts.append((u_pip, int(v_pip)))
                    if len(bev_pts) >= 2:
                        cv2.polylines(bev_pip, [np.array(bev_pts, dtype=np.int32)], False, (255, 255, 0), 2)
                if best_bev_pt is not None:
                    cu_pip = int(np.clip((best_bev_pt[0] / float(self._bev_w)) * pip_w, 0, pip_w - 1))
                    cv_pip = int(np.clip((best_bev_pt[1] / float(self._bev_h)) * pip_h, 0, pip_h - 1))
                    cv2.circle(bev_pip, (cu_pip, cv_pip), 6, (0, 0, 255), -1)
                    cv2.circle(bev_pip, (cu_pip, cv_pip), 8, (255, 255, 255), 1)

                px0 = fw - pip_w - 15
                py0 = 15
                cv2.rectangle(vis, (px0 - 2, py0 - 2), (px0 + pip_w + 2, py0 + pip_h + 2), (255, 255, 255), 2)
                vis[py0:py0 + pip_h, px0:px0 + pip_w] = bev_pip
                cv2.rectangle(vis, (px0, py0), (px0 + pip_w, py0 + 18), (0, 0, 0), -1)
                cv2.putText(vis, "BEV TOP-DOWN VIEW", (px0 + 5, py0 + 13),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1)
            except Exception:
                pass

        # 6. Top-Left HUD Telemetry Overlay
        hud_x, hud_y = 15, 15
        hud_w, hud_h = 360, 105
        sub = vis[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w]
        blk = np.zeros_like(sub)
        vis[hud_y:hud_y + hud_h, hud_x:hud_x + hud_w] = cv2.addWeighted(sub, 0.35, blk, 0.65, 0)
        cv2.rectangle(vis, (hud_x, hud_y), (hud_x + hud_w, hud_y + hud_h), (80, 80, 80), 1)

        status_color = (0, 255, 0) if "LANE" in mode else ((0, 165, 255) if "FALLBACK" in mode else (0, 255, 255))
        cv2.putText(vis, f"MODE: {mode}", (hud_x + 10, hud_y + 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, status_color, 2)

        if carrot is not None:
            c_dist = math.hypot(carrot[0] - rx_map, carrot[1] - ry_map)
            cv2.putText(vis, f"CARROT: ({carrot[0]:.2f}, {carrot[1]:.2f})  dist={c_dist:.2f}m",
                        (hud_x + 10, hud_y + 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 240, 240), 1)
        else:
            cv2.putText(vis, "CARROT: SEARCHING...", (hud_x + 10, hud_y + 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 165, 255), 1)

        if dist_to_goal is not None:
            cv2.putText(vis, f"GOAL DIST: {dist_to_goal:.2f}m", (hud_x + 10, hud_y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1)
        else:
            cv2.putText(vis, "GOAL: NONE (Awaiting /final_goal)", (hud_x + 10, hud_y + 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 180), 1)

        cv2.putText(vis, f"BOT: ({rx_map:.2f}, {ry_map:.2f}) | STREAK: {self._streak}",
                    (hud_x + 10, hud_y + 92), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)

        # 7. Show in Window & Publish Topic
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

    def _lateral_clearance(self, wx, wy) -> float:
        """Returns min distance (metres) to nearest lethal cell, capped at 2.0m."""
        best = 2.0
        step = 0.1
        for r in np.arange(step, best, step):
            for deg in (0, 45, 90, 135, 180, 225, 270, 315):
                a = math.radians(deg)
                c = self._road_cost(wx + r*math.cos(a), wy + r*math.sin(a))
                if c != -1 and c >= self._safe_cost_max:
                    best = min(best, r)
                    break
        return best

    # ── fallback carrot helpers ────────────────────────────────────────

    def _fallback_carrot(self, rx_map: float, ry_map: float,
                         goal_fwd: np.ndarray, goal_yaw: float,
                         dist_to_goal: float) -> tuple | None:
        """
        Sweep a grid of MAP-FRAME points towards _final_goal with lateral offsets.
        Uses the goal vector (goal_yaw), NOT map_yaw, so candidate carrots NEVER
        point away or backward when the robot rotates to avoid obstacles.
        """
        lat_x = -math.sin(goal_yaw)
        lat_y =  math.cos(goal_yaw)

        for dist in self._fallback_dists:
            if dist > dist_to_goal:
                continue
            for lateral in self._fallback_laterals:
                cx = rx_map + dist * goal_fwd[0] + lateral * lat_x
                cy = ry_map + dist * goal_fwd[1] + lateral * lat_y

                # Candidate vector must make positive forward progress along goal ray
                dp = (cx - rx_map) * goal_fwd[0] + (cy - ry_map) * goal_fwd[1]
                if dp <= 0.0:
                    continue

                if self._is_safe(cx, cy):
                    self.get_logger().info(
                        f'[fallback] carrot ({cx:.2f},{cy:.2f}) '
                        f'dist={dist:.2f}m lat={lateral:+.2f}m',
                        throttle_duration_sec=1.0)
                    return (cx, cy)
        return None

    def _start_cb(self, msg: Bool):
        if msg.data:
            self._paused = True
            self.get_logger().info('Carrot paused — face task running.')

    def _done_cb(self, msg: Bool):
        if msg.data:
            self._paused = False
            self.get_logger().info('Carrot resumed — face task complete.')

    # ── main tick & publishing ─────────────────────────────────────────

    def _should_publish(self, carrot: tuple, is_final: bool = False) -> bool:
        if self._last_pub_carrot is None:
            return True
        dist_moved = math.hypot(carrot[0] - self._last_pub_carrot[0],
                                carrot[1] - self._last_pub_carrot[1])
        # If it is the final goal and already published, do NOT spam Nav2
        if is_final:
            return dist_moved > 0.05
        # If intermediate carrot moved significantly (> 0.25m), update Nav2
        return dist_moved >= 0.25

    def _publish_carrot(self, carrot: tuple, rx_map: float, ry_map: float, is_final: bool = False):
        msg = PoseStamped()
        msg.header.stamp    = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = carrot[0]
        msg.pose.position.y = carrot[1]

        if is_final and self._final_goal is not None:
            # Preserve user's exact goal orientation requested in RViz / GPS mission
            msg.pose.orientation = self._final_goal.pose.orientation
        else:
            dx  = carrot[0] - rx_map
            dy  = carrot[1] - ry_map
            yaw = math.atan2(dy, dx)
            msg.pose.orientation.z = math.sin(yaw / 2.0)
            msg.pose.orientation.w = math.cos(yaw / 2.0)

        self._pub.publish(msg)
        self._last_pub_carrot = (carrot[0], carrot[1])

    def _tick(self):
        if self._last_img is None:
            return
        if self._paused:
            return

        # ── TF: robot in map frame ─────────────────────────────────────
        rx_map, ry_map, map_yaw = self._robot_x, self._robot_y, self._robot_yaw
        try:
            base_tf = self._tf_buf.lookup_transform(
                'map', 'base_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            bt = base_tf.transform.translation
            rx_map, ry_map = bt.x, bt.y
            bq = base_tf.transform.rotation
            _, _, map_yaw = tf_transformations.euler_from_quaternion(
                [bq.x, bq.y, bq.z, bq.w])
        except tf2_ros.TransformException:
            pass

        fwd = np.array([math.cos(map_yaw), math.sin(map_yaw)])

        # ── Camera TF ──────────────────────────────────────────────────
        cam_pos, R_cam = None, None
        try:
            cam_tf = self._tf_buf.lookup_transform(
                'map', 'camera_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            t = cam_tf.transform.translation
            cam_pos = np.array([t.x, t.y, t.z])
            R_cam   = _qrot(cam_tf.transform.rotation)
        except tf2_ros.TransformException:
            pass

        # ── BEV lane fit ───────────────────────────────────────────────
        bev   = cv2.warpPerspective(self._last_img, self._M, (self._bev_w, self._bev_h))
        fresh = self._road_fit(bev)
        if fresh is not None:
            self._last_fit       = fresh
            self._last_fit_stamp = self.get_clock().now()
            self._last_fit_robot = (self._robot_x, self._robot_y)

        fit = self._last_fit
        if fit is not None and self._last_fit_stamp is not None:
            age   = (self.get_clock().now() - self._last_fit_stamp).nanoseconds / 1e9
            drift = math.hypot(self._robot_x - self._last_fit_robot[0],
                            self._robot_y - self._last_fit_robot[1])
            if age > self._fit_cache_sec or drift > 0.3:
                fit = None

        carrot      = None
        best_bev_pt = None
        best_score  = float('inf')
        mode        = "IDLE"
        dist_to_goal = None

        if self._final_goal is not None:
            gx = self._final_goal.pose.position.x
            gy = self._final_goal.pose.position.y
            dist_to_goal = math.hypot(gx - rx_map, gy - ry_map)

            # ── Goal reached ───────────────────────────────────────────
            if dist_to_goal < self._goal_tol:
                self.get_logger().info(
                    f'Goal reached! (dist={dist_to_goal:.2f}m < {self._goal_tol:.2f}m)')
                self._final_goal = None
                self._streak = 0
                self._goal_reached = True
                self._last_pub_carrot = None
                mode = "GOAL REACHED"
                self._render_and_show_debug(bev, fit, None, None, mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam)
                return

            if self._goal_reached:
                mode = "GOAL REACHED"
                self._render_and_show_debug(bev, fit, None, None, mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam)
                return

            # ── PROXIMITY ZONE: skip all BEV/fallback, pin carrot to goal ──
            proximity_threshold = max(self._goal_tol * 2.5, self._carrot_dist * 0.8)
            if dist_to_goal < proximity_threshold:
                carrot = (gx, gy)
                mode = "PROXIMITY_SNAP"
                self.get_logger().info(
                    f'[proximity] dist={dist_to_goal:.2f}m < {proximity_threshold:.2f}m → pinning carrot to goal',
                    throttle_duration_sec=1.0)
                if self._should_publish(carrot, is_final=True):
                    self._publish_carrot(carrot, rx_map, ry_map, is_final=True)
                self._render_and_show_debug(bev, fit, carrot, None, mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam)
                return

            # ── BEV lane fit sampling ───────────────────────────────────
            if fit is not None and cam_pos is not None and R_cam is not None:
                for v in np.linspace(self._bev_h-1, 0, self._n_samples):
                    u  = float(np.clip(fit[0]*v**2 + fit[1]*v + fit[2], 0, self._bev_w-1))
                    pt = self._bev_to_ground(u, v, cam_pos, R_cam)
                    if pt is None: continue
                    dp          = np.array([pt[0]-rx_map, pt[1]-ry_map])
                    dist_to_pt  = math.hypot(*dp)
                    dp_from_cam = np.array([pt[0]-cam_pos[0], pt[1]-cam_pos[1]])
                    if np.dot(fwd, dp_from_cam) <= 0:      continue
                    if dist_to_pt < self._min_proj:         continue
                    if dist_to_pt > self._max_carrot_dist:  continue
                    if dist_to_pt > dist_to_goal:           continue  # never past goal
                    if not self._is_safe(pt[0], pt[1]):     continue
                    clearance = self._lateral_clearance(pt[0], pt[1])
                    score = abs(dist_to_pt - self._carrot_dist) - 0.5 * clearance
                    if score < best_score:
                        best_score = score
                        carrot = pt
                        best_bev_pt = (u, v)
                        mode = "LANE_FIT"

            # ── Fallback chain towards _final_goal ─────────────────────
            goal_dx = gx - rx_map
            goal_dy = gy - ry_map
            goal_dist = math.hypot(goal_dx, goal_dy)

            if carrot is None:
                self._streak += 1
                if goal_dist > 1e-3:
                    goal_yaw = math.atan2(goal_dy, goal_dx)
                    goal_fwd = np.array([math.cos(goal_yaw), math.sin(goal_yaw)])
                    carrot = self._fallback_carrot(rx_map, ry_map, goal_fwd, goal_yaw, goal_dist)
                    if carrot is not None:
                        mode = "FALLBACK_SWEEP"

                # If still no safe intermediate carrot, only use final goal if it is inside the safe track
                if carrot is None:
                    if self._is_safe(gx, gy):
                        carrot = (gx, gy)
                        mode = "DIRECT_GOAL"
                    else:
                        # Final goal is currently blocked or outside track: hold last safe carrot or straight crawl
                        if self._last_pub_carrot is not None and self._is_safe(self._last_pub_carrot[0], self._last_pub_carrot[1]):
                            carrot = self._last_pub_carrot
                            mode = "HOLD_LAST_SAFE"
                        else:
                            carrot = (rx_map, ry_map)
                            mode = "HOLD_POSITION"
            else:
                self._streak = 0

            # ── GATE: ensure carrot makes progress towards goal and does not overshoot ──
            if goal_dist > 1e-3 and carrot is not None:
                goal_dir = np.array([goal_dx / goal_dist, goal_dy / goal_dist])
                c_vec = np.array([carrot[0] - rx_map, carrot[1] - ry_map])
                c_dist = math.hypot(c_vec[0], c_vec[1])
                proj_dist = float(np.dot(c_vec, goal_dir))

                # If carrot is in opposite hemisphere (behind robot relative to goal), snap to goal
                if proj_dist <= 0.0:
                    self.get_logger().warn(
                        f'[gate] Candidate carrot ({carrot[0]:.2f}, {carrot[1]:.2f}) was behind goal vector! '
                        f'Snapping to goal ({gx:.2f}, {gy:.2f}).',
                        throttle_duration_sec=1.0)
                    carrot = (gx, gy)
                    mode = "GATE_SNAP_GOAL"
                # If carrot overshoots the goal distance, snap to exact goal
                elif proj_dist > goal_dist or c_dist > goal_dist:
                    carrot = (gx, gy)
                    mode = "GATE_SNAP_GOAL"
            elif carrot is None:
                carrot = (gx, gy)
                mode = "DIRECT_GOAL"

            is_final = (carrot[0] == gx and carrot[1] == gy)
            if self._should_publish(carrot, is_final=is_final):
                self._publish_carrot(carrot, rx_map, ry_map, is_final=is_final)
        else:
            # No final goal set yet: preview prospective carrot along fitted lane centerline
            mode = "PREVIEW (NO GOAL)"
            if fit is not None:
                v_prev = self._bev_h * 0.45
                u_prev = float(np.clip(fit[0]*v_prev**2 + fit[1]*v_prev + fit[2], 0, self._bev_w-1))
                best_bev_pt = (u_prev, v_prev)
                if cam_pos is not None and R_cam is not None:
                    carrot = self._bev_to_ground(u_prev, v_prev, cam_pos, R_cam)

        # ── Render Visual Debug Window ─────────────────────────────────
        self._render_and_show_debug(bev, fit, carrot, best_bev_pt, mode, rx_map, ry_map, dist_to_goal, cam_pos, R_cam)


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