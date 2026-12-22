#!/usr/bin/env python3
"""
telemetry_window.py
===================
Live Tkinter telemetry & diagnostic window for Mercury UGV.
Displays motor RPMs, motion state, why the bot stopped/turned, Nav2 recovery
status, sensor liveness, and a filtered event log from /rosout.
"""

from datetime import datetime
import math
import os
import re
import signal
import threading
import time
import tkinter as tk
from tkinter import scrolledtext

from geometry_msgs.msg import PoseStamped, Twist
from nav2_msgs.msg import BehaviorTreeLog
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Log
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, Imu, LaserScan, NavSatFix
from std_msgs.msg import Float32MultiArray, String


_ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')
_STATUS_RE = re.compile(r'L=([-+]?\d+(?:\.\d+)?)\s+R=([-+]?\d+(?:\.\d+)?)')
_RECOVERY_KEYWORDS = (
    'clear', 'spin', 'backup', 'wait', 'recovery', 'costmap',
)
_NOISE_PATTERNS = (
    'Wrote ',
    'Received cmd_vel:',
    '[ESP32] [STATUS]',
    '[STATUS]',
    'Timed out waiting for transform',
    'Reached the goal!',          # controller_server says this for every carrot too
    'FINAL GOAL REACHED',         # shown via /perception/goal_event instead
    'carrot goal succeeded',      # shown via /perception/goal_event instead
    'FINAL GOAL FAILED',          # shown via /perception/goal_event instead
    'carrot goal failed',         # shown via /perception/goal_event instead
)
_WATCHED_NODES = (
    'planner_server',
    'controller_server',
    'bt_navigator',
    'behavior_server',
    'lane_bev_carrot',
    'lane_costmap',
    'esp32_s3',
    'rplidar_composition',
    'global_costmap',
    'local_costmap',
    'lifecycle_manager_navigation',
    'video_cam_node',
)


def _sector_from_angle(angle_rad: float) -> str:
    deg = math.degrees(angle_rad)
    if -25.0 <= deg <= 25.0:
        return 'FRONT'
    if 25.0 < deg <= 75.0:
        return 'FRONT-LEFT'
    if -75.0 <= deg < -25.0:
        return 'FRONT-RIGHT'
    if 75.0 < deg <= 135.0:
        return 'LEFT'
    if -135.0 <= deg < -75.0:
        return 'RIGHT'
    return 'REAR'


class TelemetryState:
    """Thread-safe container shared between ROS 2 callbacks and Tkinter UI."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cmd_v = 0.0
        self.cmd_w = 0.0
        self.cmd_time = 0.0
        self.cmd_rpm_l = 0.0
        self.cmd_rpm_r = 0.0
        self.esp_rpm_l = None
        self.esp_rpm_r = None
        self.esp_time = 0.0
        self.enc_rpm_l = None
        self.enc_rpm_r = None
        self.serial_note = 'Waiting...'

        self.odom_x = 0.0
        self.odom_y = 0.0
        self.odom_yaw = 0.0
        self.odom_v = 0.0
        self.odom_w = 0.0
        self.odom_time = 0.0

        self.carrot_xy = None
        self.final_goal_xy = None
        self.final_reached = False
        self.final_failed = False
        self.carrot_success_count = 0
        self.carrot_fail_count = 0
        self.last_carrot_success_xy = None

        self.min_obs_dist = None
        self.min_obs_sector = '—'

        self.scan_time = 0.0
        self.imu_time = 0.0
        self.gps_time = 0.0
        self.cam_time = 0.0

        self.recovery_active = False
        self.recovery_name = 'None'
        self.recovery_until = 0.0
        self.nav_state = 'IDLE'
        self.last_reason = 'Waiting for commands or goal...'
        self.last_reason_level = 'INFO'

        self.events = []
        self.event_seq = 0

    def add_event(self, level: str, node: str, msg: str):
        ts = datetime.now().strftime('%H:%M:%S')
        self.events.append((ts, level, node, msg))
        self.event_seq += 1


class TelemetryNode(Node):

    def __init__(self, state: TelemetryState):
        super().__init__('telemetry_window')
        self._s = state

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )

        self.create_subscription(Twist, '/cmd_vel', self._cmd_vel_cb, 10)
        self.create_subscription(Float32MultiArray, '/wheel_speeds', self._wheel_speeds_cb, 10)
        self.create_subscription(Float32MultiArray, '/wheel_encoders', self._enc_cb, 10)
        self.create_subscription(String, '/esp32_s3_status', self._esp_status_cb, 10)
        self.create_subscription(Odometry, '/odometry/filtered', self._odom_cb, 10)
        self.create_subscription(PoseStamped, '/goal_pose', self._carrot_cb, 10)
        self.create_subscription(PoseStamped, '/final_goal', self._final_goal_cb, 10)
        self.create_subscription(String, '/perception/goal_event', self._goal_event_cb, 10)
        self.create_subscription(BehaviorTreeLog, '/behavior_tree_log', self._bt_log_cb, 10)
        self.create_subscription(Log, '/rosout', self._rosout_cb, 50)

        self.create_subscription(LaserScan, '/scan', self._scan_cb, sensor_qos)
        self.create_subscription(Imu, '/imu', self._imu_cb, sensor_qos)
        self.create_subscription(NavSatFix, '/gps', self._gps_cb, sensor_qos)
        self.create_subscription(Image, '/camera/image_raw', self._cam_cb, sensor_qos)

    def _cmd_vel_cb(self, msg: Twist):
        with self._s.lock:
            self._s.cmd_v = float(msg.linear.x)
            self._s.cmd_w = float(msg.angular.z)
            self._s.cmd_time = time.time()

    def _wheel_speeds_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 2:
            with self._s.lock:
                self._s.cmd_rpm_l = float(msg.data[0])
                self._s.cmd_rpm_r = float(msg.data[1])

    def _enc_cb(self, msg: Float32MultiArray):
        if len(msg.data) >= 2:
            with self._s.lock:
                self._s.enc_rpm_l = float(msg.data[0])
                self._s.enc_rpm_r = float(msg.data[1])

    def _esp_status_cb(self, msg: String):
        text = msg.data.strip()
        with self._s.lock:
            m = _STATUS_RE.search(text)
            if m:
                self._s.esp_rpm_l = float(m.group(1))
                self._s.esp_rpm_r = float(m.group(2))
                self._s.esp_time = time.time()
                self._s.serial_note = 'Connected'
            elif 'Sent to ESP32-S3:' in text:
                self._s.serial_note = 'Connected'
            elif 'ERROR' in text or 'not available' in text:
                self._s.serial_note = text[:60]

    def _odom_cb(self, msg: Odometry):
        q = msg.pose.pose.orientation
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        yaw = math.atan2(siny, cosy)
        with self._s.lock:
            self._s.odom_x = float(msg.pose.pose.position.x)
            self._s.odom_y = float(msg.pose.pose.position.y)
            self._s.odom_yaw = yaw
            self._s.odom_v = float(msg.twist.twist.linear.x)
            self._s.odom_w = float(msg.twist.twist.angular.z)
            self._s.odom_time = time.time()

    def _carrot_cb(self, msg: PoseStamped):
        with self._s.lock:
            self._s.carrot_xy = (float(msg.pose.position.x), float(msg.pose.position.y))

    def _final_goal_cb(self, msg: PoseStamped):
        with self._s.lock:
            self._s.final_goal_xy = (float(msg.pose.position.x), float(msg.pose.position.y))
            self._s.final_reached = False
            self._s.final_failed = False
            self._s.carrot_success_count = 0
            self._s.carrot_fail_count = 0
            self._s.last_carrot_success_xy = None
            self._s.nav_state = 'NAVIGATING'
            self._s.last_reason = (
                f'New final goal ({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})'
            )
            self._s.last_reason_level = 'INFO'
            self._s.add_event('INFO', 'goal', self._s.last_reason)

    def _goal_event_cb(self, msg: String):
        parts = msg.data.split('|')
        with self._s.lock:
            if parts[0] == 'FINAL_REACHED' and len(parts) >= 5:
                x, y, d, src = float(parts[1]), float(parts[2]), float(parts[3]), parts[4]
                self._s.final_reached = True
                self._s.final_failed = False
                self._s.nav_state = 'FINAL GOAL REACHED'
                self._s.last_reason = (
                    f'*** FINAL GOAL REACHED *** ({x:.2f}, {y:.2f})  dist={d:.2f} m  '
                    f'via {src}  after {self._s.carrot_success_count} carrot(s)')
                self._s.last_reason_level = 'FINAL'
                self._s.add_event('FINAL', 'goal', self._s.last_reason)
            elif parts[0] == 'CARROT_SUCCEEDED' and len(parts) >= 4:
                n, x, y = int(parts[1]), float(parts[2]), float(parts[3])
                self._s.carrot_success_count = n
                self._s.last_carrot_success_xy = (x, y)
                if not self._s.final_reached:
                    self._s.nav_state = 'NAVIGATING'
                self._s.last_reason = (
                    f'Carrot #{n} succeeded at ({x:.2f}, {y:.2f}) - continuing to final goal')
                self._s.last_reason_level = 'CARROT'
                self._s.add_event('CARROT', 'carrot', self._s.last_reason)
            elif parts[0] == 'FINAL_FAILED' and len(parts) >= 3:
                x, y = float(parts[1]), float(parts[2])
                self._s.final_failed = True
                self._s.nav_state = 'FINAL GOAL FAILED'
                self._s.last_reason = (
                    f'*** FINAL GOAL FAILED *** ({x:.2f}, {y:.2f})  Nav2 aborted the final goal')
                self._s.last_reason_level = 'FINAL_FAIL'
                self._s.add_event('FINAL_FAIL', 'goal', self._s.last_reason)
            elif parts[0] == 'CARROT_FAILED' and len(parts) >= 4:
                n, x, y = int(parts[1]), float(parts[2]), float(parts[3])
                self._s.carrot_fail_count = n
                if not self._s.final_reached:
                    self._s.nav_state = 'CARROT GOAL FAILED'
                self._s.last_reason = (
                    f'Carrot fail #{n} at ({x:.2f}, {y:.2f}) - Nav2 aborted it, waiting for next carrot')
                self._s.last_reason_level = 'CARROT_FAIL'
                self._s.add_event('CARROT_FAIL', 'carrot', self._s.last_reason)

    def _bt_log_cb(self, msg: BehaviorTreeLog):
        now = time.time()
        with self._s.lock:
            for ev in msg.event_log:
                name_low = ev.node_name.lower()
                is_recovery = any(k in name_low for k in _RECOVERY_KEYWORDS)
                if is_recovery and ev.current_status == 'RUNNING':
                    self._s.recovery_active = True
                    self._s.recovery_name = ev.node_name
                    self._s.recovery_until = now + 3.0
                    self._s.nav_state = 'RECOVERY'
                    self._s.last_reason = f'Nav2 recovery running: {ev.node_name}'
                    self._s.last_reason_level = 'WARN'
                    self._s.add_event('WARN', 'bt_recovery', f'{ev.node_name}: {ev.previous_status} -> {ev.current_status}')
                elif is_recovery and ev.current_status in ('SUCCESS', 'FAILURE', 'IDLE'):
                    self._s.recovery_active = False
                    self._s.add_event('INFO', 'bt_recovery', f'{ev.node_name}: {ev.current_status}')
                elif ev.node_name == 'NavigateWithReplanning':
                    if ev.current_status == 'RUNNING':
                        self._s.nav_state = 'NAVIGATING'
                    elif ev.current_status == 'SUCCESS' and self._s.final_goal_xy is None:
                        # No /final_goal in play (goal sent straight to Nav2). With a final goal,
                        # Nav2 SUCCESS may just be a carrot -> /perception/goal_event decides.
                        self._s.nav_state = 'GOAL REACHED'
                    elif ev.current_status == 'FAILURE' and self._s.final_goal_xy is None:
                        # With a final goal, /perception/goal_event says whether it was the
                        # final goal or a carrot that failed.
                        self._s.nav_state = 'GOAL FAILED'

    def _scan_cb(self, msg: LaserScan):
        best_r = None
        best_a = 0.0
        angle = msg.angle_min
        min_valid = max(msg.range_min, 0.40)
        for r in msg.ranges:
            if math.isfinite(r) and min_valid <= r <= msg.range_max:
                if best_r is None or r < best_r:
                    best_r = r
                    best_a = angle
            angle += msg.angle_increment

        with self._s.lock:
            self._s.scan_time = time.time()
            self._s.min_obs_dist = best_r
            self._s.min_obs_sector = _sector_from_angle(best_a) if best_r is not None else 'CLEAR'

    def _imu_cb(self, _msg: Imu):
        with self._s.lock:
            self._s.imu_time = time.time()

    def _gps_cb(self, _msg: NavSatFix):
        with self._s.lock:
            self._s.gps_time = time.time()

    def _cam_cb(self, _msg: Image):
        with self._s.lock:
            self._s.cam_time = time.time()

    def _rosout_cb(self, msg: Log):
        node_name = msg.name.strip()
        if not any(node_name.startswith(w) for w in _WATCHED_NODES):
            return

        text = _ANSI_RE.sub('', msg.msg).strip()
        if not text or any(p in text for p in _NOISE_PATTERNS):
            return

        if msg.level >= 40:
            lvl = 'ERROR'
        elif msg.level >= 30:
            lvl = 'WARN'
        else:
            lvl = 'INFO'

        # Only log key INFO milestones so the panel stays readable.
        if lvl == 'INFO':
            keywords = (
                'Goal', 'clear', 'Stopping', 'Serial', 'ready', 'failed',
                'Cancelling', 'Spin', 'BackUp', 'Wait', 'Streaming', 'VideoCamNode',
            )
            if not any(k.lower() in text.lower() for k in keywords):
                return

        now = time.time()
        with self._s.lock:
            self._s.add_event(lvl, node_name, text)
            low = text.lower()
            if 'starting point in lethal space' in low:
                self._s.nav_state = 'BLOCKED (LETHAL)'
                self._s.last_reason = 'Planner failed: Robot footprint is inside lethal costmap space'
                self._s.last_reason_level = 'ERROR'
            elif 'failed to generate a valid path' in low or 'goal failed' in low:
                if self._s.final_goal_xy is None:
                    self._s.nav_state = 'GOAL FAILED'
                self._s.last_reason = f'{node_name}: {text}'
                self._s.last_reason_level = 'ERROR'
            elif 'clear entirely the global_costmap' in low or 'clear entirely the local_costmap' in low:
                self._s.recovery_active = True
                self._s.recovery_name = 'ClearCostmap'
                self._s.recovery_until = now + 3.0
                self._s.nav_state = 'RECOVERY'
                self._s.last_reason = f'Recovery: {text}'
                self._s.last_reason_level = 'WARN'
            elif 'goal was canceled' in low or 'stopping the robot' in low:
                self._s.last_reason = 'Controller stopped robot: goal canceled/aborted'
                self._s.last_reason_level = 'WARN'
            elif lvl in ('WARN', 'ERROR'):
                self._s.last_reason = f'{node_name}: {text}'
                self._s.last_reason_level = lvl


class TelemetryApp:

    def __init__(self, state: TelemetryState, on_close):
        self._s = state
        self._on_close = on_close
        self._rendered_seq = 0

        self.root = tk.Tk()
        self.root.title('Mercury UGV - Live Bot Telemetry')
        self.root.geometry('760x720')
        self.root.configure(bg='#11161d')
        self.root.attributes('-topmost', True)
        self.root.protocol('WM_DELETE_WINDOW', self._handle_close)

        self._vars = {
            'pin_top': tk.BooleanVar(value=True),
            'status_badge': tk.StringVar(value='IDLE'),
            'motion_state': tk.StringVar(value='STOPPED'),
            'reason': tk.StringVar(value='Waiting for data...'),
            'cmd_l_rpm': tk.StringVar(value='0.0 RPM'),
            'cmd_r_rpm': tk.StringVar(value='0.0 RPM'),
            'esp_l_rpm': tk.StringVar(value='-- RPM'),
            'esp_r_rpm': tk.StringVar(value='-- RPM'),
            'cmd_vel': tk.StringVar(value='v=0.00 m/s   w=0.00 rad/s'),
            'odom_vel': tk.StringVar(value='v=0.00 m/s   w=0.00 rad/s'),
            'pose': tk.StringVar(value='x=0.00 m   y=0.00 m   yaw=0.0 deg'),
            'recovery': tk.StringVar(value='None'),
            'goal_info': tk.StringVar(value='Final: None  |  Carrot: None'),
            'goal_progress': tk.StringVar(value='Carrots succeeded: 0  |  Final: --'),
            'obstacle': tk.StringVar(value='No /scan data'),
            'sensors': tk.StringVar(value='SCAN: --  IMU: --  GPS: --  CAM: --  ESP32: --'),
        }

        self._build_ui()
        self.root.after(120, self._refresh)

    def _card(self, parent, title: str):
        frame = tk.LabelFrame(
            parent, text=f' {title} ', bg='#18202a', fg='#7ec8ff',
            font=('Monospace', 10, 'bold'), bd=1, relief='groove', padx=10, pady=6
        )
        frame.pack(fill='x', padx=10, pady=5)
        return frame

    def _build_ui(self):
        # Top Status Banner
        top = tk.Frame(self.root, bg='#18202a', bd=1, relief='groove', padx=10, pady=8)
        top.pack(fill='x', padx=10, pady=(10, 5))

        self._badge_lbl = tk.Label(
            top, textvariable=self._vars['status_badge'], bg='#2d3b4d', fg='#ffffff',
            font=('Monospace', 13, 'bold'), padx=12, pady=4
        )
        self._badge_lbl.pack(side='left')

        self._motion_lbl = tk.Label(
            top, textvariable=self._vars['motion_state'], bg='#18202a', fg='#4ee48e',
            font=('Monospace', 12, 'bold'), padx=14
        )
        self._motion_lbl.pack(side='left')

        tk.Checkbutton(
            top, text='Pin on Top', variable=self._vars['pin_top'],
            command=lambda: self.root.attributes('-topmost', bool(self._vars['pin_top'].get())),
            bg='#18202a', fg='#cbd5e1', selectcolor='#11161d',
            activebackground='#18202a', activeforeground='#ffffff',
            font=('Monospace', 9, 'bold')
        ).pack(side='right')

        # Reason Banner (Why it stopped / turned / recovered)
        reason_f = self._card(self.root, 'WHY IT STOPPED / TURNED / STATUS')
        self._reason_lbl = tk.Label(
            reason_f, textvariable=self._vars['reason'], bg='#18202a', fg='#ffd166',
            font=('Monospace', 10, 'bold'), anchor='w', justify='left', wraplength=700
        )
        self._reason_lbl.pack(fill='x')

        # Motors Card (Left vs Right)
        motors_f = self._card(self.root, 'MOTORS (RPM)')
        grid = tk.Frame(motors_f, bg='#18202a')
        grid.pack(fill='x')
        grid.columnconfigure(0, weight=1)
        grid.columnconfigure(1, weight=1)

        left_box = tk.Frame(grid, bg='#11161d', padx=10, pady=6)
        left_box.grid(row=0, column=0, sticky='ew', padx=(0, 6))
        tk.Label(left_box, text='LEFT MOTOR', bg='#11161d', fg='#9fb3c8', font=('Monospace', 9, 'bold')).pack(anchor='w')
        tk.Label(left_box, textvariable=self._vars['cmd_l_rpm'], bg='#11161d', fg='#5ce1e6', font=('Monospace', 15, 'bold')).pack(anchor='w')
        tk.Label(left_box, textvariable=self._vars['esp_l_rpm'], bg='#11161d', fg='#cbd5e1', font=('Monospace', 10)).pack(anchor='w')

        right_box = tk.Frame(grid, bg='#11161d', padx=10, pady=6)
        right_box.grid(row=0, column=1, sticky='ew', padx=(6, 0))
        tk.Label(right_box, text='RIGHT MOTOR', bg='#11161d', fg='#9fb3c8', font=('Monospace', 9, 'bold')).pack(anchor='w')
        tk.Label(right_box, textvariable=self._vars['cmd_r_rpm'], bg='#11161d', fg='#5ce1e6', font=('Monospace', 15, 'bold')).pack(anchor='w')
        tk.Label(right_box, textvariable=self._vars['esp_r_rpm'], bg='#11161d', fg='#cbd5e1', font=('Monospace', 10)).pack(anchor='w')

        # Velocity & Pose Card
        vel_f = self._card(self.root, 'VELOCITY, POSE & NAVIGATION')
        for label, key in (
            ('Cmd Vel : ', 'cmd_vel'),
            ('Odom Vel: ', 'odom_vel'),
            ('Pose    : ', 'pose'),
            ('Recovery: ', 'recovery'),
            ('Targets : ', 'goal_info'),
            ('Progress: ', 'goal_progress'),
            ('LiDAR   : ', 'obstacle'),
            ('Links   : ', 'sensors'),
        ):
            row = tk.Frame(vel_f, bg='#18202a')
            row.pack(fill='x', pady=1)
            tk.Label(row, text=label, bg='#18202a', fg='#9fb3c8', font=('Monospace', 10, 'bold')).pack(side='left')
            tk.Label(row, textvariable=self._vars[key], bg='#18202a', fg='#e2e8f0', font=('Monospace', 10)).pack(side='left')

        # Filtered Event Log
        log_f = self._card(self.root, 'FILTERED NODE EVENTS (PLANNER / CONTROLLER / BT / ESP32)')
        self._log_box = scrolledtext.ScrolledText(
            log_f, height=12, bg='#0d1117', fg='#d1d5db',
            font=('Monospace', 9), state='disabled', wrap='word'
        )
        self._log_box.pack(fill='both', expand=True)
        self._log_box.tag_config('ERROR', foreground='#ff6b6b')
        self._log_box.tag_config('WARN', foreground='#ffd166')
        self._log_box.tag_config('INFO', foreground='#7ee787')
        self._log_box.tag_config('CARROT', foreground='#22d3ee')
        self._log_box.tag_config('FINAL', foreground='#ffffff', background='#15803d',
                                 font=('Monospace', 10, 'bold'))
        self._log_box.tag_config('CARROT_FAIL', foreground='#fb923c')
        self._log_box.tag_config('FINAL_FAIL', foreground='#ffffff', background='#b91c1c',
                                 font=('Monospace', 10, 'bold'))

    def _refresh(self):
        now = time.time()
        with self._s.lock:
            cmd_fresh = (now - self._s.cmd_time) < 1.0
            v = self._s.cmd_v if cmd_fresh else 0.0
            w = self._s.cmd_w if cmd_fresh else 0.0
            cmd_l = self._s.cmd_rpm_l if cmd_fresh else 0.0
            cmd_r = self._s.cmd_rpm_r if cmd_fresh else 0.0

            esp_fresh = (now - self._s.esp_time) < 2.0
            esp_l_str = f'ESP32 Echo: {self._s.esp_rpm_l:.1f} RPM' if (self._s.esp_rpm_l is not None and esp_fresh) else f'ESP32 Echo: -- ({self._s.serial_note})'
            esp_r_str = f'ESP32 Echo: {self._s.esp_rpm_r:.1f} RPM' if (self._s.esp_rpm_r is not None and esp_fresh) else f'ESP32 Echo: -- ({self._s.serial_note})'

            if self._s.recovery_active and now < self._s.recovery_until:
                rec_str = f'ACTIVE -> {self._s.recovery_name}'
                badge = f'RECOVERY ({self._s.recovery_name})'
                badge_bg = '#b45309'
            else:
                self._s.recovery_active = False
                rec_str = 'Inactive'
                badge = self._s.nav_state
                if 'CARROT GOAL FAILED' in badge:
                    badge_bg = '#c2410c'
                elif 'FAILED' in badge or 'BLOCKED' in badge:
                    badge_bg = '#b91c1c'
                elif 'REACHED' in badge:
                    badge_bg = '#15803d'
                elif 'NAVIGATING' in badge:
                    badge_bg = '#1d4ed8'
                else:
                    badge_bg = '#2d3b4d'

            if not cmd_fresh or (abs(v) < 0.005 and abs(w) < 0.01):
                motion = 'STOPPED'
                motion_fg = '#f87171'
                why_motion = self._s.last_reason if self._s.last_reason_level in ('WARN', 'ERROR', 'FINAL', 'CARROT', 'FINAL_FAIL', 'CARROT_FAIL') or 'Goal' in self._s.last_reason else 'STOPPED (cmd_vel = 0 or idle)'
            elif abs(v) < 0.01 and abs(w) >= 0.01:
                direction = 'LEFT' if w > 0 else 'RIGHT'
                motion = f'SPINNING {direction}'
                motion_fg = '#facc15'
                why_motion = f'Spinning {direction} in place (w={w:+.2f} rad/s)' + (f' | {self._s.last_reason}' if self._s.recovery_active else '')
            elif abs(w) > 0.03:
                direction = 'LEFT' if w > 0 else 'RIGHT'
                motion = f'TURNING {direction}'
                motion_fg = '#38bdf8'
                why_motion = f'Driving + turning {direction} (v={v:.2f} m/s, w={w:+.2f} rad/s)'
            else:
                motion = 'MOVING FORWARD' if v > 0 else 'REVERSING'
                motion_fg = '#4ee48e'
                why_motion = f'Tracking forward path (v={v:.2f} m/s, w={w:+.2f} rad/s)'

            if self._s.last_reason_level == 'FINAL':
                reason_fg = '#4ade80'
            elif self._s.last_reason_level == 'CARROT':
                reason_fg = '#22d3ee'
            elif self._s.last_reason_level == 'FINAL_FAIL':
                reason_fg = '#f87171'
            elif self._s.last_reason_level == 'CARROT_FAIL':
                reason_fg = '#fb923c'
            elif self._s.last_reason_level == 'ERROR':
                reason_fg = '#ff6b6b'
            elif self._s.last_reason_level == 'WARN':
                reason_fg = '#ffd166'
            else:
                reason_fg = '#a7f3d0'

            fg_txt = f'({self._s.final_goal_xy[0]:.2f}, {self._s.final_goal_xy[1]:.2f})' if self._s.final_goal_xy else 'None'
            cg_txt = f'({self._s.carrot_xy[0]:.2f}, {self._s.carrot_xy[1]:.2f})' if self._s.carrot_xy else 'None'
            if self._s.final_reached:
                fg_txt += ' REACHED'
            elif self._s.final_failed:
                fg_txt += ' FAILED'
            lcs = self._s.last_carrot_success_xy
            progress_txt = (
                f'Carrots succeeded: {self._s.carrot_success_count}'
                + (f' (last {lcs[0]:.2f}, {lcs[1]:.2f})' if lcs else '')
                + f', failed: {self._s.carrot_fail_count}'
                + '  |  Final: '
                + ('REACHED' if self._s.final_reached
                   else 'FAILED' if self._s.final_failed
                   else ('pending' if self._s.final_goal_xy else '--'))
            )

            if self._s.min_obs_dist is not None and (now - self._s.scan_time) < 2.0:
                obs_txt = f'Closest {self._s.min_obs_dist:.2f} m ({self._s.min_obs_sector})'
            elif (now - self._s.scan_time) < 2.0:
                obs_txt = 'Clear (>0.40 m)'
            else:
                obs_txt = 'No /scan data'

            def _ok(t):
                return 'OK' if (now - t) < 2.5 else 'STALE'

            sensors_txt = (
                f'SCAN:{_ok(self._s.scan_time)}  '
                f'IMU:{_ok(self._s.imu_time)}  '
                f'GPS:{_ok(self._s.gps_time)}  '
                f'CAM:{_ok(self._s.cam_time)}  '
                f'ESP32:{_ok(self._s.esp_time)}'
            )

            self._vars['status_badge'].set(badge)
            self._vars['motion_state'].set(motion)
            self._vars['reason'].set(why_motion)
            self._vars['cmd_l_rpm'].set(f'Cmd: {cmd_l:.1f} RPM')
            self._vars['cmd_r_rpm'].set(f'Cmd: {cmd_r:.1f} RPM')
            self._vars['esp_l_rpm'].set(esp_l_str)
            self._vars['esp_r_rpm'].set(esp_r_str)
            self._vars['cmd_vel'].set(f'v={v:.2f} m/s   w={w:+.2f} rad/s')
            self._vars['odom_vel'].set(f'v={self._s.odom_v:.2f} m/s   w={self._s.odom_w:+.2f} rad/s')
            self._vars['pose'].set(
                f'x={self._s.odom_x:.2f} m   y={self._s.odom_y:.2f} m   yaw={math.degrees(self._s.odom_yaw):.1f} deg'
            )
            self._vars['recovery'].set(rec_str)
            self._vars['goal_info'].set(f'Final: {fg_txt}  |  Carrot: {cg_txt}')
            self._vars['goal_progress'].set(progress_txt)
            self._vars['obstacle'].set(obs_txt)
            self._vars['sensors'].set(sensors_txt)

            self._badge_lbl.configure(bg=badge_bg)
            self._motion_lbl.configure(fg=motion_fg)
            self._reason_lbl.configure(fg=reason_fg)

            new_events = self._s.events[self._rendered_seq:]
            event_seq = self._s.event_seq

        if new_events:
            at_bottom = self._log_box.yview()[1] >= 0.99
            self._log_box.configure(state='normal')
            for ts, lvl, node_n, msg_txt in new_events:
                self._log_box.insert(tk.END, f'[{ts}] [{lvl}] [{node_n}] {msg_txt}\n', lvl)
            if at_bottom:
                self._log_box.see(tk.END)
            self._log_box.configure(state='disabled')
            self._rendered_seq = event_seq

        self.root.after(120, self._refresh)

    def _handle_close(self):
        self._on_close()
        self.root.destroy()

    def run(self):
        self.root.mainloop()


def main():
    if not os.environ.get('DISPLAY'):
        print('[telemetry_window] No DISPLAY found; telemetry GUI disabled.', flush=True)
        return

    rclpy.init()
    state = TelemetryState()
    node = TelemetryNode(state)
    stop_evt = threading.Event()

    def _spin():
        while rclpy.ok() and not stop_evt.is_set():
            rclpy.spin_once(node, timeout_sec=0.1)

    spin_thread = threading.Thread(target=_spin, daemon=True)
    spin_thread.start()

    app = TelemetryApp(state, on_close=stop_evt.set)

    def _sig_handler(_signum, _frame):
        stop_evt.set()
        try:
            app.root.after(0, app.root.destroy)
        except Exception:
            pass

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)

    try:
        app.run()
    finally:
        stop_evt.set()
        spin_thread.join(timeout=1.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
