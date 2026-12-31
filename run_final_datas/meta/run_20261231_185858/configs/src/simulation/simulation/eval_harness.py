#!/usr/bin/env python3
"""
eval_harness.py
---------------
Closed-loop benchmark & calibration runner for controller-guided lane memory in Gazebo Harmonic.
Supports:
  --calibrate-drift : measure EKF odom drift sigma(d) vs /ground_truth/odom over blind distances
  --policies        : comma-separated list from {fixed, fixed_long, path_distance,
                      prob_no_influence, prob_kl_now, prob_kl_future}
  --scenarios       : comma-separated list from T1..T10
  --seeds           : e.g. 0..19 or 0,1,2
  --ablation        : none | no_keep_nearby | no_clear_view | no_slowdown | no_cmd_check
  --out             : output CSV path matching results_template.csv
  --resume          : skip (policy, scenario, seed, ablation) tuples already present in CSV
"""

import argparse
import csv
import datetime
import json
import math
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from lane_memory_msgs.msg import LaneInfluence, LaneSegmentArray
from lifecycle_msgs.msg import State as LifecycleState
from lifecycle_msgs.srv import GetState
from nav2_msgs.action import NavigateToPose
from nav2_msgs.msg import SpeedLimit
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from robot_localization.srv import SetPose
from rosgraph_msgs.msg import Clock
from std_msgs.msg import String
from std_srvs.srv import Trigger

from simulation.scenario_gen import RandomScenario, generate_scenario
from simulation.track_geometry import TrackGeometry
from simulation.watch_observer import WatchObserver

CSV_FIELDS = [
    'run_id', 'commit', 'date', 'where', 'policy', 'scenario', 'seed',
    'crossings', 'max_crossing_m', 'completed', 'avg_speed_mps',
    'false_lane_time_s', 'mppi_failures', 'critic_ms_median', 'critic_ms_p95',
    'missed_deadlines_pct', 'real_time_factor', 'notes',
]

# Scenario configs: (start_x, start_y, start_yaw, goal_x, goal_y, obs_box=(x,y,lx,ly,lz) or None)
SCENARIOS: Dict[str, Tuple[float, float, float, float, float, Optional[Tuple[float, float, float, float, float]]]] = {
    'T1':  (0.0,  0.0,  0.00,  6.5,  0.0, None),
    'T2':  (0.0, -1.2,  0.00,  6.2, -1.4, (3.2, -0.35, 0.8, 2.6, 0.6)),
    'T2A': (0.0, -1.2,  0.00,  6.2, -1.4, (3.2, -0.35, 0.8, 2.6, 0.6)),
    'T2B': (0.0, -1.2,  0.00,  6.2, -1.4, (3.2,  0.75, 0.8, 4.10, 0.6)),
    'T3':  (16.0, 0.0,  0.00, 21.5, -0.6, None),
    'T4':  (2.0,  0.0,  0.00,  8.0, -0.4, None),
    'T5':  (2.0, -0.8,  0.00,  8.0, -1.0, None),
    'T6':  (0.0,  0.0,  0.00,  6.5,  0.0, None),
    'T7':  (0.0, -1.4, -0.05,  6.5, -1.7, None),
    'T8':  (2.0, -1.3,  0.00,  7.5, -1.5, None),
    'T9':  (0.0, -1.0,  0.00,  6.8, -1.2, (3.8, -0.05, 0.8, 1.8, 0.6)),
    'T10': (1.0, -0.5,  0.00,  7.5, -0.8, (4.2,  0.20, 0.8, 1.6, 0.6)),
}


def count_mppi_failures(log_chunk: str) -> int:
    """Count distinct MPPI/progress failure events without double-counting paired progress+abort lines."""
    count = 0
    last_progress_idx = -999
    for idx, line in enumerate(log_chunk.splitlines()):
        if 'Failed to make progress' in line:
            count += 1
            last_progress_idx = idx
        elif 'Aborting' in line and (idx - last_progress_idx) > 2:
            count += 1
    return count


def has_false_segment(segments, tg: TrackGeometry, max_stripe_dist_m: float = 0.35) -> bool:
    """True iff any remembered segment's midpoint sits > max_stripe_dist_m from all GT white stripes."""
    for s in segments:
        mx = 0.5 * (s.start.x + s.end.x)
        my = 0.5 * (s.start.y + s.end.y)
        if tg.dist_to_stripes(mx, my) > max_stripe_dist_m:
            return True
    return False


def scenario_start_pose(scenario: str, seed: int) -> Tuple[float, float, float]:
    """Return start pose; adds slight seeded continuous perturbation on T1 (same for all methods)."""
    sx, sy, syaw, _, _, _ = SCENARIOS[scenario]
    if scenario == 'T1':
        rng = random.Random(30_000 + int(seed))
        sx += rng.uniform(-0.15, 0.15)
        sy += rng.uniform(-0.15, 0.15)
        syaw += rng.uniform(-0.08, 0.08)
    return sx, sy, syaw


def balanced_policy_order(policies: List[str], seed: int) -> List[str]:
    """Deterministic per-seed policy order so run order is balanced across methods."""
    ordered = list(policies)
    random.Random(40_000 + int(seed)).shuffle(ordered)
    return ordered


def save_episode_log(ep_log_dir: str, stem: str, sim_chunk: str, extra_lines: List[str]) -> str:
    """Save a unique per-episode log file (never overwriting prior attempts)."""
    os.makedirs(ep_log_dir, exist_ok=True)
    path = os.path.join(ep_log_dir, f'{stem}_a1.log')
    attempt = 1
    while os.path.exists(path):
        attempt += 1
        path = os.path.join(ep_log_dir, f'{stem}_a{attempt}.log')
    with open(path, 'w', encoding='utf-8') as f:
        if extra_lines:
            f.write('\n'.join(extra_lines) + '\n--- SIM LOG ---\n')
        f.write(sim_chunk)
    return path


def start_sim_with_retries(start_once_fn, cleanup_fn, max_retries: int = 2,
                           log_fn=None) -> Tuple[object, int]:
    """Start sim stack with at most max_retries restarts on startup failure (never retries robot failures)."""
    total = max(1, 1 + int(max_retries))
    last_err: Optional[Exception] = None
    for attempt in range(1, total + 1):
        try:
            handle = start_once_fn(attempt)
            if attempt > 1 and log_fn is not None:
                log_fn(f'[STARTUP OK] succeeded on attempt {attempt}/{total}')
            return handle, attempt
        except Exception as exc:
            last_err = exc
            if log_fn is not None:
                log_fn(f'[STARTUP FAIL] attempt {attempt}/{total}: {exc}')
            cleanup_fn()
            if attempt < total:
                if log_fn is not None:
                    log_fn(f'[STARTUP RETRY] restarting simulator ({attempt}/{max_retries})')
    raise RuntimeError(f'Sim stack failed to start after {total} attempts: {last_err}')


def evaluate_completion(goal_status: int, gt_goal_dist_m: Optional[float],
                        max_goal_dist_m: float = 1.0) -> Tuple[int, bool]:
    """Return (completed, false_success) requiring both Nav2 SUCCEEDED and GT pose within max_goal_dist_m."""
    if goal_status != GoalStatus.STATUS_SUCCEEDED:
        return 0, False
    if gt_goal_dist_m is None or not math.isfinite(gt_goal_dist_m):
        return 0, True
    if gt_goal_dist_m > max_goal_dist_m:
        return 0, True
    return 1, False


def is_nav2_startup_glitch(sim_dt: float, log_chunk: str, false_success: bool) -> bool:
    """True iff Nav2 aborted/falsely-succeeded at episode start before motion (stale plan/state glitch)."""
    if sim_dt >= 1.5:
        return False
    if false_success:
        return True
    return 'Resulting plan has 0 poses in it.' in (log_chunk or '')


NAV2_LIFECYCLE_NODES = ('planner_server', 'controller_server', 'bt_navigator', 'behavior_server')


class StartupError(RuntimeError):
    """Raised only BEFORE the robot starts driving (Nav2 inactive, EKF mismatch, or goal rejected)."""


def ekf_matches_pose(ekf_pose: Optional[Tuple[float, float, float]],
                     x: float, y: float, yaw: float,
                     max_pos_err_m: float = 0.10,
                     max_yaw_err_rad: float = 0.05) -> bool:
    """True iff EKF pose matches target start pose within position and yaw tolerances."""
    if ekf_pose is None:
        return False
    ex, ey, eyaw = ekf_pose
    return (math.hypot(ex - x, ey - y) < max_pos_err_m
            and abs(_angle_diff(eyaw, yaw)) < max_yaw_err_rad)


def wait_for_nav2_active(get_state_fn,
                         nodes: Tuple[str, ...] = NAV2_LIFECYCLE_NODES,
                         timeout_sec: float = 20.0,
                         poll_sec: float = 0.25,
                         time_fn=time.monotonic,
                         sleep_fn=time.sleep) -> bool:
    """Poll Nav2 lifecycle nodes until all report PRIMARY_STATE_ACTIVE, or raise StartupError."""
    active_id = int(LifecycleState.PRIMARY_STATE_ACTIVE)
    deadline = time_fn() + timeout_sec
    last_states: Dict[str, Optional[int]] = {n: None for n in nodes}
    while True:
        all_active = True
        for n in nodes:
            st = get_state_fn(n)
            last_states[n] = st
            if st != active_id:
                all_active = False
        if all_active:
            return True
        if time_fn() >= deadline:
            raise StartupError(f'Nav2 lifecycle nodes not active before goal: {last_states}')
        sleep_fn(poll_sec)


def run_episode_with_startup_retries(start_sim_fn, run_once_fn, stop_sim_fn,
                                     max_restarts: int = 2,
                                     log_fn=None) -> Tuple[Optional[Dict], Optional[str]]:
    """Run one episode with up to max_restarts simulator restarts on pre-drive StartupError only.

    Returns (res, None) on success, or (None, err_msg) if startup never succeeded (mark invalid).
    Never retries any exception raised after the robot has started driving.
    """
    total = max(1, 1 + int(max_restarts))
    last_err: Optional[str] = None
    for attempt in range(1, total + 1):
        try:
            start_sim_fn(attempt)
            res = run_once_fn()
            if attempt > 1 and log_fn is not None:
                log_fn(f'[STARTUP OK] run started on attempt {attempt}/{total}')
            return res, None
        except StartupError as exc:
            last_err = str(exc)
            if log_fn is not None:
                log_fn(f'[STARTUP FAIL] attempt {attempt}/{total}: {last_err}')
            stop_sim_fn()
            if attempt < total:
                if log_fn is not None:
                    log_fn(f'[STARTUP RETRY] restarting simulator ({attempt}/{max_restarts})')
    if log_fn is not None:
        log_fn(f'[INVALID RUN] never started after {total} attempts: {last_err}')
    return None, last_err


def _angle_diff(a: float, b: float) -> float:
    return math.atan2(math.sin(a - b), math.cos(a - b))


def load_resume_keys(out_path: str) -> set:
    """Return completed (policy, scenario, seed, notes_key) tuples already saved in CSV."""
    keys = set()
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        return keys
    with open(out_path, 'r', newline='') as f:
        for row in csv.DictReader(f):
            # Strip trailing diagnostic suffix so fault_triggered telemetry doesn't break resume matching
            notes = row.get('notes', '')
            if ';faults_seen=' in notes:
                notes = notes.split(';faults_seen=', 1)[0]
            keys.add((row['policy'], row['scenario'], int(row['seed']), notes))
    return keys


def build_csv_row(policy: str, scen: str, seed: int, ablation: str,
                  commit: str, date_str: str, res: Dict) -> Dict:
    return {
        'run_id': f'{policy}_{scen}_s{seed}_{ablation}',
        'commit': commit or 'unknown',
        'date': date_str,
        'where': 'sim',
        **res,
    }


def _quat_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class EvalHarnessNode(Node):
    def __init__(self):
        super().__init__('eval_harness')
        rel = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        best = QoSProfile(depth=10, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)

        self.gt_odom: Optional[Odometry] = None
        self.ekf_odom: Optional[Odometry] = None
        self._wheel_odom_count: int = 0
        self.infs: List[LaneInfluence] = []
        self.segs: List[LaneSegmentArray] = []
        self._sim_sec: float = 0.0
        self._clock_count: int = 0
        self._lock = threading.Lock()
        self._ep_active = False
        self._ep_crossings = 0
        self._ep_in_crossing = False
        self._ep_max_cross_m = 0.0
        self._ep_path_dist = 0.0
        self._ep_last_xy: Optional[Tuple[float, float]] = None
        self._ep_last_gt_s = -1e9
        self._ep_tg: Optional[TrackGeometry] = None
        self._ep_fault_modes: set = set()
        self._ep_mem_diag: str = ''
        self._ep_max_ekf_err_m: float = 0.0
        self._last_cmd_raw: Optional[Twist] = None
        self._last_cmd_out: Optional[Twist] = None
        self._last_speed_limit: float = 100.0
        self._last_plan: Optional[NavPath] = None
        self._last_local_cm: Optional[OccupancyGrid] = None
        self.watch_obs: Optional[WatchObserver] = None

        self.create_subscription(Odometry, '/ground_truth/odom', self._gt_cb, best)
        self.create_subscription(Odometry, '/odometry/filtered', self._ekf_cb, best)
        self.create_subscription(Odometry, '/odom', self._wheel_odom_cb, best)
        self.create_subscription(LaneInfluence, '/lane_memory/influence', self._inf_cb, rel)
        self.create_subscription(LaneSegmentArray, '/lane_memory/segments', self._seg_cb, rel)
        self.create_subscription(String, '/lane_fault/status', self._flt_status_cb, rel)
        self.create_subscription(String, '/lane_memory/diag', self._mem_diag_cb, rel)
        self.create_subscription(Twist, '/cmd_vel_raw', self._cmd_raw_cb, best)
        self.create_subscription(Twist, '/cmd_vel', self._cmd_out_cb, best)
        self.create_subscription(SpeedLimit, '/speed_limit', self._spd_lim_cb, rel)
        self.create_subscription(NavPath, '/plan', self._plan_cb, rel)
        self.create_subscription(OccupancyGrid, '/local_costmap/costmap', self._cm_cb, rel)

        self.ekf_pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/set_pose', 5)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 5)

        self.nav_client = None
        self.mem_param_cli = None
        self.cmd_param_cli = None
        self.flt_param_cli = None
        self.mem_reset_cli = None
        self.flt_reset_cli = None
        self.ekf_set_pose_cli = None
        self.g_clear_cli = None
        self.l_clear_cli = None
        self.lifecycle_clis: Dict[str, object] = {}
        self._recreate_clients()

    def _recreate_clients(self):
        """Destroy and recreate all service/action clients to avoid stale FastDDS endpoints across sim restarts."""
        if getattr(self, 'nav_client', None) is not None:
            try:
                self.nav_client.destroy()
            except Exception:
                pass
        for attr in (
            'mem_param_cli', 'cmd_param_cli', 'flt_param_cli',
            'mem_reset_cli', 'flt_reset_cli', 'ekf_set_pose_cli',
            'g_clear_cli', 'l_clear_cli',
        ):
            old = getattr(self, attr, None)
            if old is not None:
                try:
                    self.destroy_client(old)
                except Exception:
                    pass
        for old in getattr(self, 'lifecycle_clis', {}).values():
            try:
                self.destroy_client(old)
            except Exception:
                pass
        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.mem_param_cli = self.create_client(SetParameters, '/lane_memory/set_parameters')
        self.cmd_param_cli = self.create_client(SetParameters, '/cmd_safety/set_parameters')
        self.flt_param_cli = self.create_client(SetParameters, '/lane_fault_node/set_parameters')
        self.mem_reset_cli = self.create_client(Trigger, '/lane_memory/reset')
        self.flt_reset_cli = self.create_client(Trigger, '/lane_fault/reset')
        self.ekf_set_pose_cli = self.create_client(SetPose, '/set_pose')
        self.g_clear_cli = self.create_client(ClearEntireCostmap, '/global_costmap/clear_entirely_global_costmap')
        self.l_clear_cli = self.create_client(ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap')
        self.lifecycle_clis = {
            name: self.create_client(GetState, f'/{name}/get_state')
            for name in NAV2_LIFECYCLE_NODES
        }

    def get_lifecycle_state(self, node_name: str, timeout_wall: float = 2.0) -> Optional[int]:
        cli = self.lifecycle_clis.get(node_name)
        if cli is None or not cli.wait_for_service(timeout_sec=min(1.0, timeout_wall)):
            return None
        fut = cli.call_async(GetState.Request())
        self.wait_future(fut, timeout_wall=timeout_wall)
        if not fut.done() or fut.result() is None:
            return None
        return int(fut.result().current_state.id)

    def wait_for_nav2_active(self, timeout_sec: float = 20.0) -> bool:
        return wait_for_nav2_active(self.get_lifecycle_state, timeout_sec=timeout_sec)

    def _refresh_client(self, cli):
        """Recreate a single service client after a FastDDS None/timeout response."""
        srv_type = getattr(cli, 'srv_type', None)
        srv_name = getattr(cli, 'srv_name', None)
        if srv_type is None or srv_name is None or not hasattr(self, 'create_client'):
            return cli
        try:
            new_cli = self.create_client(srv_type, srv_name)
        except Exception:
            return cli
        for attr in (
            'mem_param_cli', 'cmd_param_cli', 'flt_param_cli',
            'mem_reset_cli', 'flt_reset_cli', 'ekf_set_pose_cli',
            'g_clear_cli', 'l_clear_cli',
        ):
            if getattr(self, attr, None) is cli:
                setattr(self, attr, new_cli)
                break
        try:
            self.destroy_client(cli)
        except Exception:
            pass
        return new_cli

    def _gt_cb(self, m):
        with self._lock:
            self._sim_sec = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
            self._clock_count += 1
            self.gt_odom = m
            if self._ep_active and self._ep_tg is not None:
                now_s = self._sim_sec
                if (now_s - self._ep_last_gt_s) >= 0.08:
                    self._ep_last_gt_s = now_s
                    p = m.pose.pose.position
                    yaw = _quat_to_yaw(m.pose.pose.orientation)
                    if self._ep_last_xy is not None:
                        self._ep_path_dist += math.hypot(p.x - self._ep_last_xy[0], p.y - self._ep_last_xy[1])
                    self._ep_last_xy = (p.x, p.y)
                    crossed, pen = self._ep_tg.crossing_depth(p.x, p.y, yaw)
                    if crossed and not self._ep_in_crossing:
                        self._ep_crossings += 1
                    self._ep_in_crossing = crossed
                    if pen > self._ep_max_cross_m:
                        self._ep_max_cross_m = pen
                    if self.ekf_odom is not None:
                        ep = self.ekf_odom.pose.pose.position
                        ekf_err = math.hypot(p.x - ep.x, p.y - ep.y)
                        if ekf_err > self._ep_max_ekf_err_m:
                            self._ep_max_ekf_err_m = ekf_err

    def _ekf_cb(self, m):
        with self._lock:
            self.ekf_odom = m

    def _wheel_odom_cb(self, _m):
        with self._lock:
            self._wheel_odom_count += 1

    def _inf_cb(self, m):
        with self._lock:
            self.infs.append(m)

    def _seg_cb(self, m):
        with self._lock:
            self.segs.append(m)

    def _flt_status_cb(self, m):
        if not self._ep_active:
            return
        d = m.data or ''
        with self._lock:
            for part in d.split('|'):
                if '=' not in part:
                    continue
                k, v = part.split('=', 1)
                if k == 'mode' and v != 'none':
                    self._ep_fault_modes.add(v)
                elif k in ('fake', 'clutter', 'bias') and v == '1':
                    self._ep_fault_modes.add(k)

    def _mem_diag_cb(self, m):
        if not self._ep_active:
            return
        with self._lock:
            self._ep_mem_diag = m.data or ''

    def _cmd_raw_cb(self, m):
        with self._lock:
            self._last_cmd_raw = m

    def _cmd_out_cb(self, m):
        with self._lock:
            self._last_cmd_out = m

    def _spd_lim_cb(self, m):
        with self._lock:
            self._last_speed_limit = float(m.speed_limit) if m.percentage else float(m.speed_limit)

    def _plan_cb(self, m):
        with self._lock:
            self._last_plan = m

    def _cm_cb(self, m):
        with self._lock:
            self._last_local_cm = m

    def _snapshot_trace_tick(self, sim_t: float) -> Dict:
        """Read-only per-tick diagnostic snapshot (zero effect on control or memory)."""
        with self._lock:
            gt = self.gt_odom
            ekf = self.ekf_odom
            cr = self._last_cmd_raw
            co = self._last_cmd_out
            slim = self._last_speed_limit
            plan = self._last_plan
            cm = self._last_local_cm
            segs_msg = self.segs[-1] if self.segs else None

        def _pose(o):
            if o is None:
                return None
            p = o.pose.pose.position
            return [round(p.x, 3), round(p.y, 3), round(_quat_to_yaw(o.pose.pose.orientation), 3)]

        def _tw(t):
            return None if t is None else [round(t.linear.x, 4), round(t.angular.z, 4)]

        gt_p = _pose(gt)
        ekf_p = _pose(ekf)
        cr_v = _tw(cr)
        co_v = _tw(co)

        zero_src = 'none'
        if cr_v is not None and abs(cr_v[0]) < 1e-3 and abs(cr_v[1]) < 1e-2:
            zero_src = 'nav2_raw_zero'
        elif co_v is not None and abs(co_v[0]) < 1e-3 and abs(co_v[1]) < 1e-2:
            zero_src = 'safety_filter_zero' if (cr_v is not None and (abs(cr_v[0]) >= 1e-3 or abs(cr_v[1]) >= 1e-2)) else 'cmd_out_zero'

        plan_info = None
        if plan is not None and plan.poses:
            p0 = plan.poses[0].pose.position
            p1 = plan.poses[-1].pose.position
            plan_info = {'n': len(plan.poses), 'p0': [round(p0.x, 2), round(p0.y, 2)], 'p1': [round(p1.x, 2), round(p1.y, 2)]}

        cm_info = None
        if cm is not None and ekf_p is not None and cm.info.width > 0 and cm.info.height > 0:
            res = float(cm.info.resolution)
            ox = float(cm.info.origin.position.x)
            oy = float(cm.info.origin.position.y)
            gw, gh = int(cm.info.width), int(cm.info.height)
            rx, ry = ekf_p[0], ekf_p[1]
            c_r = int(math.floor((rx - ox) / res))
            r_r = int(math.floor((ry - oy) / res))
            center_val = int(cm.data[r_r * gw + c_r]) if (0 <= c_r < gw and 0 <= r_r < gh) else None
            # Scan 1.0 m half-window around robot for lethal/inscribed cells
            rad_c = max(1, int(round(1.0 / res)))
            c0, c1 = max(0, c_r - rad_c), min(gw - 1, c_r + rad_c)
            r0, r1 = max(0, r_r - rad_c), min(gh - 1, r_r + rad_c)
            lethal_cnt = 0
            min_ld = 99.0
            for rr in range(r0, r1 + 1):
                base = rr * gw
                wy = oy + (rr + 0.5) * res
                for cc in range(c0, c1 + 1):
                    v = cm.data[base + cc]
                    if v >= 99:
                        lethal_cnt += 1
                        wx = ox + (cc + 0.5) * res
                        d = math.hypot(wx - rx, wy - ry)
                        if d < min_ld:
                            min_ld = d
            cm_info = {'under': center_val, 'lethal_1m': lethal_cnt, 'min_lethal_m': round(min_ld, 3) if min_ld < 90 else None}

        seg_info = None
        if segs_msg is not None:
            sl = segs_msg.segments
            near_l = near_r = 99.0
            samples = []
            for s in sl:
                mx = 0.5 * (s.start.x + s.end.x)
                my = 0.5 * (s.start.y + s.end.y)
                if ekf_p is not None:
                    d = math.hypot(mx - ekf_p[0], my - ekf_p[1])
                    if int(s.side) == 0 and d < near_l:
                        near_l = d
                    elif int(s.side) == 1 and d < near_r:
                        near_r = d
                if len(samples) < 6:
                    samples.append([int(s.side), round(mx, 2), round(my, 2), round(s.existence_prob, 2), round(s.sigma_m, 2)])
            seg_info = {
                'n': len(sl),
                'near_l': round(near_l, 2) if near_l < 90 else None,
                'near_r': round(near_r, 2) if near_r < 90 else None,
                's': samples,
            }

        return {
            't': round(sim_t, 2),
            'gt': gt_p,
            'ekf': ekf_p,
            'cmd_raw': cr_v,
            'cmd_out': co_v,
            'spd_lim': round(slim, 1),
            'zero_src': zero_src,
            'plan': plan_info,
            'cm': cm_info,
            'segs': seg_info,
        }

    def _clk_cb(self, m):
        self._sim_sec = m.clock.sec + m.clock.nanosec * 1e-9
        self._clock_count += 1

    def sim_now(self) -> float:
        return self._sim_sec

    def _sim_stamp(self) -> TimeMsg:
        s = max(0.0, self._sim_sec)
        sec = int(math.floor(s))
        nsec = int(round((s - sec) * 1e9))
        if nsec >= 1_000_000_000:
            sec += 1
            nsec -= 1_000_000_000
        return TimeMsg(sec=sec, nanosec=nsec)

    def wait_future(self, fut, timeout_wall: float = 15.0):
        t0 = time.monotonic()
        while not fut.done() and (time.monotonic() - t0) < timeout_wall:
            time.sleep(0.01)

    def spin_for(self, sec: float):
        time.sleep(sec)

    def spin_sim(self, sim_sec: float, timeout_wall: float = 20.0):
        t0 = time.monotonic()
        while self._clock_count == 0 and (time.monotonic() - t0) < 5.0:
            time.sleep(0.01)
        s0 = self.sim_now()
        while (self.sim_now() - s0) < sim_sec and (time.monotonic() - t0) < timeout_wall:
            time.sleep(0.01)

    def set_params(self, cli, kv: Dict, retries: int = 3):
        last_err = None
        for attempt in range(retries):
            if not cli.wait_for_service(timeout_sec=5.0):
                last_err = RuntimeError(f'service {cli.srv_name} not ready')
                continue
            req = SetParameters.Request()
            for k, v in kv.items():
                p = Parameter()
                p.name = str(k)
                if isinstance(v, bool):
                    p.value = ParameterValue(type=ParameterType.PARAMETER_BOOL, bool_value=v)
                elif isinstance(v, int):
                    p.value = ParameterValue(type=ParameterType.PARAMETER_INTEGER, integer_value=v)
                elif isinstance(v, float):
                    p.value = ParameterValue(type=ParameterType.PARAMETER_DOUBLE, double_value=v)
                else:
                    p.value = ParameterValue(type=ParameterType.PARAMETER_STRING, string_value=str(v))
                req.parameters.append(p)
            fut = cli.call_async(req)
            self.wait_future(fut, timeout_wall=8.0)
            res = fut.result() if fut.done() else None
            if res is None:
                last_err = RuntimeError(f'service {cli.srv_name} returned None (attempt {attempt + 1}/{retries})')
                cli = self._refresh_client(cli)
                time.sleep(0.3)
                continue
            for r in res.results:
                assert r.successful, r.reason
            return
        raise last_err if last_err is not None else RuntimeError(f'set_params failed on {cli.srv_name}')

    def call_trigger(self, cli, retries: int = 3):
        last_err = None
        for attempt in range(retries):
            if not cli.wait_for_service(timeout_sec=5.0):
                last_err = RuntimeError(f'service {cli.srv_name} not ready')
                continue
            fut = cli.call_async(Trigger.Request())
            self.wait_future(fut, timeout_wall=8.0)
            res = fut.result() if fut.done() else None
            if res is None:
                last_err = RuntimeError(f'service {cli.srv_name} returned None (attempt {attempt + 1}/{retries})')
                cli = self._refresh_client(cli)
                time.sleep(0.3)
                continue
            assert res.success, res.message
            return
        raise last_err if last_err is not None else RuntimeError(f'call_trigger failed on {cli.srv_name}')

    def spawn_box(self, name: str, x: float, y: float, lx: float, ly: float, lz: float) -> bool:
        sdf = (
            f'<?xml version="1.0"?><sdf version="1.9">'
            f'<model name="{name}"><static>true</static>'
            f'<pose>{x} {y} {0.5 * lz} 0 0 0</pose>'
            f'<link name="link"><collision name="col"><geometry><box><size>{lx} {ly} {lz}</size></box></geometry></collision>'
            f'<visual name="vis"><geometry><box><size>{lx} {ly} {lz}</size></box></geometry>'
            f'<material><ambient>0.8 0.2 0.1 1</ambient><diffuse>0.8 0.2 0.1 1</diffuse></material></visual>'
            f'</link></model></sdf>'
        )
        req = f'sdf: "{sdf.replace(chr(34), chr(92)+chr(34))}"'
        for _ in range(2):
            cp = subprocess.run(
                ['gz', 'service', '-s', '/world/mercury_world/create',
                 '--reqtype', 'gz.msgs.EntityFactory', '--reptype', 'gz.msgs.Boolean',
                 '--timeout', '3000', '--req', req],
                check=False, capture_output=True, text=True,
            )
            if cp.returncode == 0 and 'true' in (cp.stdout or '').lower():
                return True
            self.spin_sim(0.3)
        print(f'[WARN] spawn_box({name}) failed: rc={cp.returncode} out={cp.stdout.strip()} err={cp.stderr.strip()}', flush=True)
        return False

    def remove_entity(self, name: str) -> bool:
        req = f'name: "{name}" type: MODEL'
        cp = subprocess.run(
            ['gz', 'service', '-s', '/world/mercury_world/remove',
             '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean',
             '--timeout', '3000', '--req', req],
            check=False, capture_output=True, text=True,
        )
        return cp.returncode == 0 and 'true' in (cp.stdout or '').lower()

    def _gt_pose_and_speed(self) -> Optional[Tuple[float, float, float, float, float]]:
        with self._lock:
            gt = self.gt_odom
        if gt is None:
            return None
        p = gt.pose.pose.position
        yaw = _quat_to_yaw(gt.pose.pose.orientation)
        v = math.hypot(gt.twist.twist.linear.x, gt.twist.twist.linear.y)
        w = abs(gt.twist.twist.angular.z)
        return float(p.x), float(p.y), float(yaw), float(v), float(w)

    def _ekf_pose(self) -> Optional[Tuple[float, float, float]]:
        with self._lock:
            ekf = self.ekf_odom
        if ekf is None:
            return None
        p = ekf.pose.pose.position
        return float(p.x), float(p.y), float(_quat_to_yaw(ekf.pose.pose.orientation))

    def reset_robot(self, x: float, y: float, yaw: float,
                    restore_slowdown: bool = True) -> Tuple[float, float]:
        """Reset robot pose, EKF, lane memory, faults, and costmaps; return (gt_err_m, ekf_err_m)."""
        # Suppress blind-stop goal cancellation during the teleport jump (restored right after /lane_memory/reset)
        if self.mem_param_cli.service_is_ready():
            self.set_params(self.mem_param_cli, {'enable_unseen_slowdown': False})
        zero = Twist()
        for _ in range(5):
            self.cmd_pub.publish(zero)
            self.spin_for(0.05)
        qz = math.sin(0.5 * yaw)
        qw = math.cos(0.5 * yaw)
        # Only teleport in Gazebo if robot is not already resting cleanly at target start pose
        need_tp = True
        gt_now = self._gt_pose_and_speed()
        if gt_now is not None:
            gx0, gy0, gyaw0, gv0, gw0 = gt_now
            if (math.hypot(gx0 - x, gy0 - y) < 0.12
                    and abs(_angle_diff(gyaw0, yaw)) < 0.05
                    and gv0 < 0.02 and gw0 < 0.05):
                need_tp = False
        if need_tp:
            req_str = (
                f'name: "skid_steer_bot" position: {{x: {x} y: {y} z: 0.02}} '
                f'orientation: {{x: 0 y: 0 z: {qz} w: {qw}}}'
            )
            for tp_try in range(3):
                self.cmd_pub.publish(zero)
                subprocess.run(
                    ['gz', 'service', '-s', '/world/mercury_world/set_pose',
                     '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                     '--timeout', '3000', '--req', req_str],
                    check=True, capture_output=True, text=True,
                )
                self.spin_sim(0.35)
                gt_chk = self._gt_pose_and_speed()
                if gt_chk is not None:
                    gx0, gy0, gyaw0, gv0, gw0 = gt_chk
                    if (math.hypot(gx0 - x, gy0 - y) < 0.15
                            and abs(_angle_diff(gyaw0, yaw)) < 0.06
                            and gv0 < 0.03 and gw0 < 0.08):
                        break
                if tp_try == 2:
                    print(f'[WARN] reset_robot GT settle incomplete for ({x:.2f},{y:.2f},{yaw:.2f}): {gt_chk}', flush=True)

        # Reset EKF via reliable SetPose service (fallback to topic) and verify convergence
        ekf_ok = False
        for ekf_try in range(4):
            msg = PoseWithCovarianceStamped()
            msg.header.stamp = self._sim_stamp()
            msg.header.frame_id = 'odom'
            msg.pose.pose.position.x = float(x)
            msg.pose.pose.position.y = float(y)
            msg.pose.pose.orientation.z = float(qz)
            msg.pose.pose.orientation.w = float(qw)
            for idx in (0, 7, 14, 21, 28, 35):
                msg.pose.covariance[idx] = 1e-4
            if self.ekf_set_pose_cli.wait_for_service(timeout_sec=2.0):
                sreq = SetPose.Request()
                sreq.pose = msg
                sfut = self.ekf_set_pose_cli.call_async(sreq)
                self.wait_future(sfut, timeout_wall=5.0)
                if not sfut.done() or sfut.result() is None:
                    self.ekf_set_pose_cli = self._refresh_client(self.ekf_set_pose_cli)
            else:
                self.ekf_set_pose_cli = self._refresh_client(self.ekf_set_pose_cli)
                self.ekf_pose_pub.publish(msg)
            self.cmd_pub.publish(zero)
            self.spin_sim(0.30)
            ep_chk = self._ekf_pose()
            if ekf_matches_pose(ep_chk, x, y, yaw, max_pos_err_m=0.10, max_yaw_err_rad=0.05):
                ekf_ok = True
                break
        if not ekf_ok:
            raise StartupError(
                f'EKF pose did not match start pose ({x:.2f},{y:.2f},{yaw:.2f}): {self._ekf_pose()}'
            )

        self.call_trigger(self.mem_reset_cli)
        self.call_trigger(self.flt_reset_cli)
        if self.mem_param_cli.service_is_ready():
            self.set_params(self.mem_param_cli, {'enable_unseen_slowdown': bool(restore_slowdown)})
        for cli in (self.g_clear_cli, self.l_clear_cli):
            if cli.service_is_ready():
                self.wait_future(cli.call_async(ClearEntireCostmap.Request()), timeout_wall=5.0)
        self.spin_sim(1.8)
        # Ensure rolling local_costmap actually re-centered on the reset start pose before sending goal
        t_cm = time.monotonic()
        while (time.monotonic() - t_cm) < 4.0:
            with self._lock:
                cm = self._last_local_cm
            if cm is not None and cm.info.width > 0 and cm.info.height > 0:
                cx = float(cm.info.origin.position.x) + 0.5 * float(cm.info.width) * float(cm.info.resolution)
                cy = float(cm.info.origin.position.y) + 0.5 * float(cm.info.height) * float(cm.info.resolution)
                if math.hypot(cx - x, cy - y) < 1.0:
                    break
            self.spin_sim(0.15)
        gt_f = self._gt_pose_and_speed()
        ep_f = self._ekf_pose()
        gt_err = math.hypot(gt_f[0] - x, gt_f[1] - y) if gt_f is not None else float('nan')
        ekf_err = math.hypot(ep_f[0] - x, ep_f[1] - y) if ep_f is not None else float('nan')
        return gt_err, ekf_err

    def calibrate_drift(self) -> Tuple[float, float]:
        """Drive open-loop forward segments and fit sigma(d)^2 = sigma_0^2 + c1*d."""
        dists = []
        err2s = []
        for trial in range(3):
            self.reset_robot(0.0, 0.0, 0.0)
            p0 = self.gt_odom.pose.pose.position
            e0 = self.ekf_odom.pose.pose.position
            off_x, off_y = e0.x - p0.x, e0.y - p0.y
            tw = Twist()
            tw.linear.x = 0.12
            tw.angular.z = 0.03 * (1 if trial % 2 == 0 else -1)
            s_start = self.sim_now()
            last_gt = (p0.x, p0.y)
            d_cum = 0.0
            while (self.sim_now() - s_start) < 25.0:
                self.cmd_pub.publish(tw)
                self.spin_for(0.08)
                gp = self.gt_odom.pose.pose.position
                ep = self.ekf_odom.pose.pose.position
                d_cum += math.hypot(gp.x - last_gt[0], gp.y - last_gt[1])
                last_gt = (gp.x, gp.y)
                ex = (ep.x - off_x) - gp.x
                ey = (ep.y - off_y) - gp.y
                if d_cum >= 0.5:
                    dists.append(d_cum)
                    err2s.append(ex * ex + ey * ey)
            self.cmd_pub.publish(Twist())
        if not dists:
            return 0.01, 0.0
        d_arr = np.asarray(dists)
        y_arr = np.maximum(0.0, np.asarray(err2s) - 0.05 * 0.05)
        slope = float(np.sum(d_arr * y_arr) / max(1e-6, np.sum(d_arr * d_arr)))
        print(f'DRIFT_CALIBRATION samples={len(dists)} max_d={max(dists):.2f}m fitted_drift_linear={slope:.5f}')
        return max(1e-4, slope), 0.0

    def run_episode(
        self,
        tg: TrackGeometry,
        policy: str,
        scenario: str,
        seed: int,
        ablation: str,
        timeout_sim_sec: float = 95.0,
        log_path: str = '/tmp/eval_harness_sim.log',
        enable_faults: bool = True,
        random_scenario: Optional[RandomScenario] = None,
        ep_log_dir: Optional[str] = None,
        trace_dir: Optional[str] = None,
    ) -> Dict:
        if random_scenario is not None:
            sx, sy, syaw = random_scenario.start
            gx, gy = random_scenario.goal
            obs = random_scenario.obs_box
            flt_params = {
                'scenario': 'CUSTOM',
                'seed': int(seed),
                'enable_faults': bool(enable_faults),
                'custom_occlude_side': random_scenario.occlude_side,
                'custom_occlude_start_x': float(random_scenario.occlude_start_x),
                'custom_occlude_len_m': float(random_scenario.occlude_len_m),
                'custom_clutter_count': int(random_scenario.clutter_count),
            }
        else:
            _, _, _, gx, gy, obs = SCENARIOS[scenario]
            sx, sy, syaw = scenario_start_pose(scenario, seed)
            flt_params = {'scenario': scenario, 'seed': int(seed), 'enable_faults': bool(enable_faults)}

        keep_nearby = (ablation != 'no_keep_nearby')
        clear_view = (ablation != 'no_clear_view')
        slowdown = (ablation != 'no_slowdown')
        cmd_check = (ablation != 'no_cmd_check')

        self.set_params(self.mem_param_cli, {
            'memory_policy': policy,
            'enable_keep_nearby': keep_nearby,
            'enable_clear_view_delete': clear_view,
            'enable_unseen_slowdown': slowdown,
        })
        self.set_params(self.cmd_param_cli, {'enable_final_cmd_check': cmd_check})
        self.set_params(self.flt_param_cli, flt_params)

        self.remove_entity('eval_obs')
        if obs is not None:
            self.spin_sim(0.15)
            self.spawn_box('eval_obs', *obs)

        reset_gt_err, reset_ekf_err = self.reset_robot(sx, sy, syaw, restore_slowdown=slowdown)
        with self._lock:
            self.infs.clear()
            self.segs.clear()
            self._ep_tg = tg
            self._ep_crossings = 0
            self._ep_in_crossing = False
            self._ep_max_cross_m = 0.0
            self._ep_path_dist = 0.0
            self._ep_last_xy = None
            self._ep_last_gt_s = -1e9
            self._ep_fault_modes.clear()
            self._ep_mem_diag = ''
            self._ep_max_ekf_err_m = 0.0
            self._last_cmd_raw = None
            self._last_cmd_out = None
            self._last_speed_limit = 100.0
            self._last_plan = None
            self._last_local_cm = None
            self._ep_active = True

        self.wait_for_nav2_active(timeout_sec=20.0)
        if not self.nav_client.wait_for_server(timeout_sec=10.0):
            raise StartupError('NavigateToPose action server not ready')
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self._sim_stamp()
        goal.pose.pose.position.x = float(gx)
        goal.pose.pose.position.y = float(gy)
        goal.pose.pose.orientation.w = 1.0

        log_off_before = os.path.getsize(log_path) if os.path.exists(log_path) else 0
        wall_start = time.monotonic()
        sim_start = self.sim_now()
        if self.watch_obs is not None:
            self.watch_obs.start_episode(scenario, policy, seed, (float(gx), float(gy)), obs, sim_start)

        gh = None
        for _ in range(8):
            fut = self.nav_client.send_goal_async(goal)
            self.wait_future(fut)
            gh = fut.result()
            if gh is not None and gh.accepted:
                break
            time.sleep(1.0)
        if gh is None or not gh.accepted:
            raise StartupError('NavigateToPose goal rejected')
        rf = gh.get_result_async()

        last_seg_t: Optional[float] = None
        last_watch_wall = 0.0
        last_trace_sim = -1e9
        trace_lines: List[str] = []
        false_lane_time = 0.0
        false_logged = False
        ep_diag_lines: List[str] = []
        while not rf.done() and (self.sim_now() - sim_start) < timeout_sim_sec:
            time.sleep(0.05)
            now_s = self.sim_now()
            if trace_dir and (now_s - last_trace_sim) >= 0.5:
                last_trace_sim = now_s
                trace_lines.append(json.dumps(self._snapshot_trace_tick(now_s - sim_start)))
            with self._lock:
                latest = self.segs[-1] if self.segs else None
                gt_snap = self.gt_odom
            if self.watch_obs is not None:
                now_wall = time.monotonic()
                if (now_wall - last_watch_wall) >= 0.1:
                    last_watch_wall = now_wall
                    self.watch_obs.update(self._sim_stamp(), now_s, gt_snap, latest)
            if latest is not None:
                is_false = has_false_segment(latest.segments, tg, max_stripe_dist_m=0.35)
                if is_false and not false_logged:
                    false_logged = True
                    s0 = next(s for s in latest.segments if tg.dist_to_stripes(0.5*(s.start.x+s.end.x), 0.5*(s.start.y+s.end.y)) > 0.35)
                    d0 = tg.dist_to_stripes(0.5*(s0.start.x+s0.end.x), 0.5*(s0.start.y+s0.end.y))
                    msg_dbg = f'[DEBUG FALSE {policy}_{scenario}] id={s0.id} side={s0.side} d={d0:.2f} p=({s0.start.x:.2f},{s0.start.y:.2f})->({s0.end.x:.2f},{s0.end.y:.2f})'
                    ep_diag_lines.append(msg_dbg)
                    print(msg_dbg, flush=True)
                if last_seg_t is not None and is_false:
                    false_lane_time += max(0.0, min(0.25, now_s - last_seg_t))
                last_seg_t = now_s

        if self.watch_obs is not None:
            with self._lock:
                latest = self.segs[-1] if self.segs else None
                gt_snap = self.gt_odom
            self.watch_obs.update(self._sim_stamp(), self.sim_now(), gt_snap, latest)

        with self._lock:
            self._ep_active = False
            crossings = self._ep_crossings
            max_cross_m = self._ep_max_cross_m
            path_dist = self._ep_path_dist
            faults_seen = '+'.join(sorted(self._ep_fault_modes)) if self._ep_fault_modes else 'none'
            mem_diag = self._ep_mem_diag or 'pre_kmax_max=0|evictions=0|dfut_diff_max=0|dfut_diff_events=0'
            max_ekf_err_m = self._ep_max_ekf_err_m
            gt_end_msg = self.gt_odom
            ekf_end_msg = self.ekf_odom

        gt_goal_dist_m: Optional[float] = None
        if gt_end_msg is not None:
            gp_end = gt_end_msg.pose.pose.position
            gt_goal_dist_m = math.hypot(gp_end.x - gx, gp_end.y - gy)
        ekf_goal_dist_m: Optional[float] = None
        if ekf_end_msg is not None:
            ep_end = ekf_end_msg.pose.pose.position
            ekf_goal_dist_m = math.hypot(ep_end.x - gx, ep_end.y - gy)

        completed = 0
        false_success = False
        if rf.done():
            st = rf.result().status
            completed, false_success = evaluate_completion(st, gt_goal_dist_m, max_goal_dist_m=1.0)
            if false_success:
                gd_s = f'{gt_goal_dist_m:.2f}' if gt_goal_dist_m is not None else 'none'
                ed_s = f'{ekf_goal_dist_m:.2f}' if ekf_goal_dist_m is not None else 'none'
                msg_fs = f'[DEBUG FALSE_SUCCESS {policy}_{scenario}] status={st} gt_goal_d={gd_s} ekf_goal_d={ed_s} path_d={path_dist:.2f}'
                ep_diag_lines.append(msg_fs)
                print(msg_fs, flush=True)
            elif completed == 0:
                with self._lock:
                    gp = self.gt_odom.pose.pose.position if self.gt_odom else None
                    seg_dump = [(round(0.5*(s.start.x+s.end.x),2), round(0.5*(s.start.y+s.end.y),2)) for s in (self.segs[-1].segments if self.segs else [])]
                if gp is not None:
                    msg_st = f'[DEBUG {policy}_{scenario}] status={st} gt_end=({gp.x:.2f},{gp.y:.2f}) seg_mids={seg_dump[:15]}'
                    ep_diag_lines.append(msg_st)
                    print(msg_st, flush=True)
        else:
            cf = gh.cancel_goal_async()
            self.wait_future(cf, timeout_wall=5.0)
            # Wait for bt_navigator to actually finish halting FollowPath before resetting next episode
            self.wait_future(rf, timeout_wall=5.0)
            self.spin_sim(0.5)

        wall_end = time.monotonic()
        sim_end = self.sim_now()
        if obs is not None:
            self.remove_entity('eval_obs')

        sim_dt = max(1e-3, sim_end - sim_start)
        wall_dt = max(1e-3, wall_end - wall_start)
        rtf = sim_dt / wall_dt
        avg_spd = path_dist / sim_dt

        with self._lock:
            valid_ms = [m.compute_ms for m in self.infs if m.valid]
        med_ms = float(statistics.median(valid_ms)) if valid_ms else 0.0
        p95_ms = float(np.percentile(valid_ms, 95)) if valid_ms else 0.0

        mppi_failures = 0
        missed_warn = 0
        chunk = ''
        if os.path.exists(log_path):
            with open(log_path, 'rb') as f:
                f.seek(log_off_before)
                chunk = f.read().decode('utf-8', errors='ignore')
                mppi_failures = count_mppi_failures(chunk)
                missed_warn = chunk.count('Control loop missed its desired rate')
        # Nav2 Humble controller_server logs "Control loop missed" on wall-clock 10 Hz ticks, not sim time.
        total_ticks = max(1, int(round(wall_dt * 10.0)))
        missed_pct = 100.0 * missed_warn / total_ticks
        ep_log_path = ''
        full_sim_path = ''
        tag = f'{policy}_{scenario}_s{seed}_{ablation}{"" if enable_faults else "_off"}'
        if ep_log_dir:
            ep_log_path = save_episode_log(ep_log_dir, tag, chunk, ep_diag_lines)
            if os.path.exists(log_path):
                try:
                    full_dir = os.path.join(ep_log_dir, 'full_sim')
                    os.makedirs(full_dir, exist_ok=True)
                    full_sim_path = os.path.join(full_dir, f'{tag}_a1.log')
                    att = 1
                    while os.path.exists(full_sim_path):
                        att += 1
                        full_sim_path = os.path.join(full_dir, f'{tag}_a{att}.log')
                    with open(log_path, 'rb') as sf, open(full_sim_path, 'wb') as df:
                        df.write(sf.read())
                except Exception:
                    full_sim_path = ''
        trace_path = ''
        if trace_dir and trace_lines:
            os.makedirs(trace_dir, exist_ok=True)
            tpath = os.path.join(trace_dir, f'{tag}_a1.jsonl')
            attempt = 1
            while os.path.exists(tpath):
                attempt += 1
                tpath = os.path.join(trace_dir, f'{tag}_a{attempt}.jsonl')
            # Annotate blind_stop if lane_memory canceled the active goal due to blind distance
            if 'exceeded max_blind_stop_dist_m' in chunk:
                trace_lines.append(json.dumps({'event': 'blind_stop'}))
            with open(tpath, 'w', encoding='utf-8') as tf:
                tf.write('\n'.join(trace_lines) + '\n')
            trace_path = tpath

        return {
            'policy': policy,
            'scenario': scenario,
            'seed': seed,
            'crossings': crossings,
            'max_crossing_m': round(max_cross_m, 4),
            'completed': completed,
            'avg_speed_mps': round(avg_spd, 4),
            'false_lane_time_s': round(false_lane_time, 3),
            'mppi_failures': mppi_failures,
            'critic_ms_median': round(med_ms, 3),
            'critic_ms_p95': round(p95_ms, 3),
            'missed_deadlines_pct': round(missed_pct, 2),
            'real_time_factor': round(rtf, 3),
            'notes': (
                f'{"watch=1;" if self.watch_obs is not None else ""}'
                f'ablation={ablation}'
                f'{"" if enable_faults else ";faults=off"}'
                f';faults_seen={faults_seen}'
                f';mem_diag={mem_diag}'
                f';gt_goal_d={f"{gt_goal_dist_m:.3f}" if gt_goal_dist_m is not None else "na"}'
                f';ekf_goal_d={f"{ekf_goal_dist_m:.3f}" if ekf_goal_dist_m is not None else "na"}'
                f';ekf_err_max={max_ekf_err_m:.3f}'
                f';sim_dt={sim_dt:.2f}'
                f';reset_err={reset_gt_err:.3f}/{reset_ekf_err:.3f}'
                f'{";false_success=1" if false_success else ""}'
                f'{";infra_glitch=1" if is_nav2_startup_glitch(sim_dt, chunk, false_success) else ""}'
                f'{f";ep_log={os.path.basename(ep_log_path)}" if ep_log_path else ""}'
                f'{f";full_sim={os.path.basename(full_sim_path)}" if full_sim_path else ""}'
                f'{f";trace={os.path.basename(trace_path)}" if trace_path else ""}'
            ),
        }


_SIM_PROC_RE = re.compile(
    r'gz sim|rviz2|parameter_bridge|clock_throttle|controller_server|planner_server|'
    r'bt_navigator|behavior_server|lifecycle_manager|lib/perception/lane_costmap|'
    r'__node:=lane_costmap|lane_memory_node|cmd_safety_node|lane_fault_node|'
    r'ekf_node|navsat_transform|robot_state_publisher|static_transform_publisher|'
    r'gps_relay|twist_to_stamped|lane_bev_carrot|spawner|ros2 launch'
)


def _sim_pids() -> List[int]:
    """Return PIDs matching _SIM_PROC_RE excluding self and ancestor shells."""
    ancestors = set()
    cur = os.getpid()
    while cur > 1 and cur not in ancestors:
        ancestors.add(cur)
        try:
            with open(f'/proc/{cur}/stat', 'r') as f:
                rest = f.read().rsplit(')', 1)[1].split()
                cur = int(rest[1])
        except Exception:
            break
    matched: List[int] = []
    for entry in os.listdir('/proc'):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid in ancestors:
            continue
        try:
            with open(f'/proc/{pid}/cmdline', 'rb') as f:
                cmd = f.read().replace(b'\x00', b' ').decode('utf-8', errors='ignore')
            if cmd and _SIM_PROC_RE.search(cmd):
                matched.append(pid)
        except Exception:
            pass
    return matched


def _kill_sim_procs():
    """Gracefully SIGTERM leftover sim processes so FastDDS cleans /dev/shm, then SIGKILL survivors."""
    pids = _sim_pids()
    if not pids:
        return
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except Exception:
            pass
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        pids = _sim_pids()
        if not pids:
            return
        time.sleep(0.15)
    for pid in _sim_pids():
        try:
            os.kill(pid, signal.SIGKILL)
        except Exception:
            pass


def _cleanup_orphan_fastrtps_shm():
    """Remove orphaned FastDDS SHM/semaphore files when no sim/ROS processes are active."""
    if _sim_pids():
        return
    shm_dir = '/dev/shm'
    if not os.path.isdir(shm_dir):
        return
    for name in os.listdir(shm_dir):
        if name.startswith('fastrtps_') or name.startswith('sem.fastrtps_'):
            try:
                os.unlink(os.path.join(shm_dir, name))
            except Exception:
                pass


def parse_seeds(spec: str) -> List[int]:
    if '..' in spec:
        a, b = spec.split('..', 1)
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(',') if x.strip()]


def main(args=None):
    parser = argparse.ArgumentParser(description='Phase 5 Gazebo evaluation harness')
    parser.add_argument('--policies', default='fixed,fixed_long,path_distance,prob_no_influence,prob_kl_now,prob_kl_future')
    parser.add_argument('--scenarios', default=','.join(f'T{i}' for i in range(1, 11)))
    parser.add_argument('--seeds', default='0..2')
    parser.add_argument('--ablation', default='none',
                        choices=['none', 'no_keep_nearby', 'no_clear_view', 'no_slowdown', 'no_cmd_check'])
    parser.add_argument('--out', default=None,
                        help='Output CSV path (default: /tmp/lane_memory_watch.csv with --watch, else /tmp/lane_memory_eval.csv)')
    parser.add_argument('--watch', action='store_true',
                        help='Open Gazebo GUI and RViz live overlay (headless stays default; writes to separate CSV)')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--faults-off', action='store_true',
                        help='Run with fault injection disabled (reachability check)')
    parser.add_argument('--random-suite', action='store_true',
                        help='Use scenario_gen.generate_scenario(seed) instead of fixed SCENARIOS')
    parser.add_argument('--allow-final', action='store_true',
                        help='Allow FINAL_SEEDS (100..119) with --random-suite after protocol approval')
    parser.add_argument('--balanced', action='store_true',
                        help='Iterate outer loop by seed with deterministic shuffled policy order')
    parser.add_argument('--ep-log-dir', default=None,
                        help='Directory for per-episode controller/sim logs (default: <out_dir>/logs)')
    parser.add_argument('--sim-log', default=None,
                        help='Path for active simulator stdout/stderr log (default: /tmp/eval_harness_sim.log)')
    parser.add_argument('--trace-dir', default=None,
                        help='Optional directory for read-only per-tick JSONL diagnostic traces')
    parser.add_argument('--fresh-sim', action='store_true',
                        help='Run each episode in a fresh OS process + fresh Gazebo/Nav2/EKF/perception stack for strict i.i.d. isolation')
    parser.add_argument('--_worker', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--calibrate-drift', action='store_true')
    parsed, _ = parser.parse_known_args()

    out_path = parsed.out or ('/tmp/lane_memory_watch.csv' if parsed.watch else '/tmp/lane_memory_eval.csv')
    if parsed.watch:
        stem, ext = os.path.splitext(out_path)
        ext = ext or '.csv'
        redirect = (os.path.basename(out_path) == 'lane_memory_eval.csv')
        if not redirect and os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            with open(out_path, 'r', newline='') as f:
                rows = list(csv.DictReader(f))
                if rows and any('watch=1' not in (r.get('notes') or '') for r in rows):
                    redirect = True
        if redirect:
            safe_out = f'{stem}_watch{ext}' if 'watch' not in os.path.basename(stem).lower() else '/tmp/lane_memory_watch.csv'
            print(f'[WATCH] Redirecting output from eval CSV "{out_path}" to "{safe_out}" so watch and eval results never mix.', flush=True)
            out_path = safe_out

    commit = 'unknown'
    try:
        commit = subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], text=True).strip()
    except Exception:
        pass

    log_path = parsed.sim_log or ('/tmp/eval_harness_watch_sim.log' if parsed.watch else '/tmp/eval_harness_sim.log')
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ep_log_dir = parsed.ep_log_dir or os.path.join(os.path.dirname(os.path.abspath(out_path)), 'logs')
    os.makedirs(ep_log_dir, exist_ok=True)
    startup_log_path = os.path.join(ep_log_dir, 'startup_events.log')

    def _log_startup(msg: str):
        line = f'{datetime.datetime.now().isoformat(timespec="seconds")} {msg}'
        print(line, flush=True)
        with open(startup_log_path, 'a', encoding='utf-8') as sf:
            sf.write(line + '\n')

    launch_cmd = [
        'ros2', 'launch', 'bringup', 'bringup_sim.launch.py',
        f'headless:={"false" if parsed.watch else "true"}',
        'enable_fault_injector:=true',
        'memory_policy:=prob_kl_future',
    ]
    if parsed.watch:
        launch_cmd.extend(['use_rviz:=true', 'show_carrot_window:=false', 'rviz_config:=watch.rviz'])

    active_proc = {'proc': None, 'log_f': None}

    def _stop_sim():
        p = active_proc.get('proc')
        if p is not None:
            try:
                os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                p.wait(timeout=5)
            except Exception:
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    pass
            active_proc['proc'] = None
        lf = active_proc.get('log_f')
        if lf is not None:
            try:
                lf.close()
            except Exception:
                pass
            active_proc['log_f'] = None
        _kill_sim_procs()

    # Orchestrator mode: when --fresh-sim is set, spawn a brand-new OS process per episode
    # so rclpy/FastDDS DomainParticipant state is 100% fresh and zero stale endpoints persist.
    if parsed.fresh_sim and not parsed._worker and not parsed.calibrate_drift:
        done_keys = load_resume_keys(out_path) if parsed.resume else set()
        policies = [p.strip() for p in parsed.policies.split(',') if p.strip()]
        scenarios = ['RANDOM'] if parsed.random_suite else [s.strip().upper() for s in parsed.scenarios.split(',') if s.strip()]
        seeds = parse_seeds(parsed.seeds)
        enable_faults = not parsed.faults_off

        schedule: List[Tuple[str, str, int]] = []
        if parsed.balanced:
            for seed in seeds:
                for policy in balanced_policy_order(policies, seed):
                    for scen in scenarios:
                        schedule.append((policy, scen, seed))
        else:
            for policy in policies:
                for scen in scenarios:
                    for seed in seeds:
                        schedule.append((policy, scen, seed))

        for policy, scen, seed in schedule:
            rand_sc = generate_scenario(seed, allow_final=parsed.allow_final) if parsed.random_suite else None
            scen_label = f'R{seed}' if rand_sc is not None else scen
            note_key = (
                f'{"watch=1;" if parsed.watch else ""}'
                f'ablation={parsed.ablation}'
                f'{"" if enable_faults else ";faults=off"}'
            )
            if (policy, scen_label, seed, note_key) in done_keys:
                continue
            _kill_sim_procs()
            _cleanup_orphan_fastrtps_shm()
            cmd = [
                sys.executable, sys.argv[0],
                '--_worker', '--fresh-sim',
                '--policies', policy,
                '--seeds', str(seed),
                '--ablation', parsed.ablation,
                '--out', out_path,
                '--ep-log-dir', ep_log_dir,
            ]
            if parsed.random_suite:
                cmd.append('--random-suite')
                if parsed.allow_final:
                    cmd.append('--allow-final')
            else:
                cmd.extend(['--scenarios', scen])
            if parsed.watch:
                cmd.append('--watch')
            if parsed.faults_off:
                cmd.append('--faults-off')
            if parsed.trace_dir:
                cmd.extend(['--trace-dir', parsed.trace_dir])
            if parsed.sim_log:
                cmd.extend(['--sim-log', parsed.sim_log])
            worker_proc = subprocess.Popen(cmd, preexec_fn=os.setsid)
            try:
                rc = worker_proc.wait(timeout=420.0)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(os.getpgid(worker_proc.pid), signal.SIGTERM)
                    worker_proc.wait(timeout=3.0)
                except Exception:
                    try:
                        os.killpg(os.getpgid(worker_proc.pid), signal.SIGKILL)
                        worker_proc.wait(timeout=2.0)
                    except Exception:
                        pass
                _kill_sim_procs()
                _cleanup_orphan_fastrtps_shm()
                if (policy, scen_label, seed, note_key) in load_resume_keys(out_path):
                    _log_startup(
                        f'[WORKER TIMEOUT AFTER SAVE] {policy}_{scen_label}_s{seed} '
                        f'hung during exit after writing CSV row; continuing'
                    )
                    continue
                _log_startup(
                    f'[WORKER TIMEOUT] {policy}_{scen_label}_s{seed} exceeded 420s without saving CSV row'
                )
                raise SystemExit(124)
            _kill_sim_procs()
            _cleanup_orphan_fastrtps_shm()
            if rc != 0:
                raise SystemExit(rc)
        return

    rclpy.init()
    node = EvalHarnessNode()
    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()
    tg = TrackGeometry()
    if parsed.watch:
        node.watch_obs = WatchObserver(node, tg.stripe_segments())

    def _start_sim_once(attempt: int):
        _stop_sim()
        # Allow DDS/gz_ros2_control endpoints to clear between restarts (proven response-timeout race)
        time.sleep(2.5)
        node._recreate_clients()
        with node._lock:
            node.segs.clear()
            node.infs.clear()
            node._wheel_odom_count = 0
            node.gt_odom = None
            node.ekf_odom = None
            node._last_local_cm = None
            node._last_plan = None
            node._last_cmd_raw = None
            node._last_cmd_out = None
            node._last_speed_limit = 100.0
            node._sim_sec = 0.0
            node._clock_count = 0
        lf = open(log_path, 'w')
        p = subprocess.Popen(
            launch_cmd,
            stdout=lf, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
        )
        active_proc['proc'] = p
        active_proc['log_f'] = lf
        t0 = time.monotonic()
        wait_limit = 60.0 if parsed.watch else 45.0
        while time.monotonic() - t0 < wait_limit:
            time.sleep(0.2)
            # Fail fast if gz_ros2_control plugin failed to load (never run episodes with dead wheels)
            if os.path.exists(log_path):
                try:
                    with open(log_path, 'r', encoding='utf-8', errors='ignore') as chk_f:
                        head = chk_f.read(65536)
                    if ('Failed to load system plugin [libgz_ros2_control-system.so]' in head
                            or 'No plugins detected in library' in head):
                        raise RuntimeError('libgz_ros2_control-system.so failed to load in Gazebo (source ~/gz_control_ws/install/setup.bash)')
                except RuntimeError:
                    raise
                except Exception:
                    pass
            with node._lock:
                wheel_ok = node._wheel_odom_count > 0
                segs_ok = bool(node.segs)
            if (segs_ok and wheel_ok
                    and node.nav_client.server_is_ready()
                    and node.mem_param_cli.service_is_ready()
                    and node.cmd_param_cli.service_is_ready()
                    and node.flt_param_cli.service_is_ready()
                    and node.mem_reset_cli.service_is_ready()
                    and node.flt_reset_cli.service_is_ready()
                    and node.ekf_set_pose_cli.service_is_ready()):
                node.wait_for_nav2_active(timeout_sec=max(5.0, wait_limit - (time.monotonic() - t0)))
                node.spin_sim(6.0)
                return p
        with node._lock:
            wheel_ok = node._wheel_odom_count > 0
            segs_ok = bool(node.segs)
        raise StartupError(
            f'Sim stack failed to start (segs={segs_ok}, '
            f'odom={wheel_ok}, '
            f'nav={node.nav_client.server_is_ready()}, '
            f'mem={node.mem_param_cli.service_is_ready()}, '
            f'cmd={node.cmd_param_cli.service_is_ready()}, '
            f'flt={node.flt_param_cli.service_is_ready()}, '
            f'flt_rst={node.flt_reset_cli.service_is_ready()}, '
            f'ekf_srv={node.ekf_set_pose_cli.service_is_ready()})'
        )

    worker_exit_code = 0
    try:
        need_initial_start = (parsed.calibrate_drift or not parsed.fresh_sim)
        if need_initial_start:
            try:
                start_sim_with_retries(_start_sim_once, _stop_sim, max_retries=2, log_fn=_log_startup)
            except RuntimeError as exc:
                _log_startup(f'[STARTUP ABORT] {exc}')
                raise SystemExit(1)

        if parsed.calibrate_drift:
            node.calibrate_drift()
            return

        done_keys = load_resume_keys(out_path) if parsed.resume else set()
        write_header = not (os.path.exists(out_path) and os.path.getsize(out_path) > 0)

        policies = [p.strip() for p in parsed.policies.split(',') if p.strip()]
        scenarios = ['RANDOM'] if parsed.random_suite else [s.strip().upper() for s in parsed.scenarios.split(',') if s.strip()]
        seeds = parse_seeds(parsed.seeds)
        date_str = datetime.date.today().isoformat()
        enable_faults = not parsed.faults_off

        schedule: List[Tuple[str, str, int]] = []
        if parsed.balanced:
            for seed in seeds:
                for policy in balanced_policy_order(policies, seed):
                    for scen in scenarios:
                        schedule.append((policy, scen, seed))
        else:
            for policy in policies:
                for scen in scenarios:
                    for seed in seeds:
                        schedule.append((policy, scen, seed))

        with open(out_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
                f.flush()

            for policy, scen, seed in schedule:
                rand_sc = generate_scenario(seed, allow_final=parsed.allow_final) if parsed.random_suite else None
                scen_label = f'R{seed}' if rand_sc is not None else scen
                note_key = (
                    f'{"watch=1;" if parsed.watch else ""}'
                    f'ablation={parsed.ablation}'
                    f'{"" if enable_faults else ";faults=off"}'
                )
                if (policy, scen_label, seed, note_key) in done_keys:
                    continue
                def _start_for_run(attempt: int):
                    if parsed.fresh_sim or attempt > 1:
                        _start_sim_once(attempt)

                def _run_once():
                    return node.run_episode(
                        tg, policy, scen_label, seed, parsed.ablation,
                        log_path=log_path,
                        enable_faults=enable_faults,
                        random_scenario=rand_sc,
                        ep_log_dir=ep_log_dir,
                        trace_dir=parsed.trace_dir,
                    )

                def _stop_and_archive():
                    if os.path.exists(log_path) and os.path.getsize(log_path) > 0:
                        try:
                            full_dir = os.path.join(ep_log_dir, 'full_sim')
                            os.makedirs(full_dir, exist_ok=True)
                            ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                            ftag = f'failed_{policy}_{scen_label}_s{seed}_{parsed.ablation}_{ts}.log'
                            with open(log_path, 'rb') as sf, open(os.path.join(full_dir, ftag), 'wb') as df:
                                df.write(sf.read())
                        except Exception:
                            pass
                    _stop_sim()

                try:
                    res, startup_err = run_episode_with_startup_retries(
                        _start_for_run, _run_once, _stop_and_archive,
                        max_restarts=2, log_fn=_log_startup,
                    )
                    if res is None:
                        safe_err = (startup_err or 'startup_failed').replace(';', ',').replace('\n', ' ')
                        res = {
                            'policy': policy, 'scenario': scen_label, 'seed': seed,
                            'crossings': -1, 'max_crossing_m': -1.0, 'completed': 0,
                            'avg_speed_mps': 0.0, 'false_lane_time_s': -1.0, 'mppi_failures': -1,
                            'critic_ms_median': 0.0, 'critic_ms_p95': 0.0,
                            'missed_deadlines_pct': 0.0, 'real_time_factor': 0.0,
                            'notes': f'{note_key};invalid=1;startup_error={safe_err}'
                                     f'{";fresh_sim=1" if parsed.fresh_sim else ""}',
                        }
                    elif parsed.fresh_sim:
                        res['notes'] = res['notes'] + ';fresh_sim=1'
                except Exception as exc:
                    print(f'[CRASH {policy}_{scen_label}_s{seed}] {exc}', flush=True)
                    res = {
                        'policy': policy, 'scenario': scen_label, 'seed': seed,
                        'crossings': -1, 'max_crossing_m': -1.0, 'completed': 0,
                        'avg_speed_mps': 0.0, 'false_lane_time_s': -1.0, 'mppi_failures': -1,
                        'critic_ms_median': 0.0, 'critic_ms_p95': 0.0,
                        'missed_deadlines_pct': 0.0, 'real_time_factor': 0.0,
                        'notes': f'{note_key};crash={type(exc).__name__}',
                    }
                    row = build_csv_row(policy, scen_label, seed, parsed.ablation, commit, date_str, res)
                    writer.writerow(row)
                    f.flush()
                    raise
                row = build_csv_row(policy, scen_label, seed, parsed.ablation, commit, date_str, res)
                writer.writerow(row)
                f.flush()
                print(
                    f'[{row["run_id"]}] cross={row["crossings"]} max_pen={row["max_crossing_m"]:.3f} '
                    f'done={row["completed"]} spd={row["avg_speed_mps"]:.3f} '
                    f'false_t={row["false_lane_time_s"]:.2f} miss={row["missed_deadlines_pct"]:.2f}% '
                    f'rtf={row["real_time_factor"]:.3f} '
                    f'ms=({row["critic_ms_median"]:.2f}/{row["critic_ms_p95"]:.2f}) '
                    f'[{row["notes"]}]',
                    flush=True,
                )
    except SystemExit as exc:
        if isinstance(exc.code, int):
            worker_exit_code = exc.code
        elif exc.code is None:
            worker_exit_code = 0
        else:
            worker_exit_code = 1
        raise
    except Exception:
        worker_exit_code = 1
        if parsed._worker:
            traceback.print_exc()
        raise
    except BaseException:
        worker_exit_code = 1
        raise
    finally:
        _stop_sim()
        try:
            rclpy.shutdown()
        except Exception:
            pass
        try:
            spin_thread.join(timeout=2.0)
        except Exception:
            pass
        if not spin_thread.is_alive():
            try:
                node.destroy_node()
            except Exception:
                pass
        if parsed._worker:
            try:
                sys.stdout.flush()
                sys.stderr.flush()
            except Exception:
                pass
            os._exit(worker_exit_code)


if __name__ == '__main__':
    main()
