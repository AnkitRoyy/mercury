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
import math
import os
import re
import signal
import statistics
import subprocess
import threading
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from lane_memory_msgs.msg import LaneInfluence, LaneSegmentArray
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import SetParameters
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Trigger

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
    'T3':  (16.0, 0.0,  0.00, 21.5, -0.6, None),
    'T4':  (2.0,  0.0,  0.00,  8.0, -0.4, None),
    'T5':  (2.0, -0.8,  0.00,  8.0, -1.0, None),
    'T6':  (0.0,  0.0,  0.00,  6.5,  0.0, None),
    'T7':  (0.0, -1.4, -0.05,  6.5, -1.7, None),
    'T8':  (2.0, -1.3,  0.00,  7.5, -1.5, None),
    'T9':  (0.0, -1.0,  0.00,  6.8, -1.2, (3.8, -0.05, 0.8, 1.8, 0.6)),
    'T10': (1.0, -0.5,  0.00,  7.5, -0.8, (4.2,  0.20, 0.8, 1.6, 0.6)),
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
        self.watch_obs: Optional[WatchObserver] = None

        self.create_subscription(Odometry, '/ground_truth/odom', self._gt_cb, best)
        self.create_subscription(Odometry, '/odometry/filtered', self._ekf_cb, best)
        self.create_subscription(LaneInfluence, '/lane_memory/influence', self._inf_cb, rel)
        self.create_subscription(LaneSegmentArray, '/lane_memory/segments', self._seg_cb, rel)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.ekf_pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/set_pose', 5)
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 5)

        self.mem_param_cli = self.create_client(SetParameters, '/lane_memory/set_parameters')
        self.cmd_param_cli = self.create_client(SetParameters, '/cmd_safety/set_parameters')
        self.flt_param_cli = self.create_client(SetParameters, '/lane_fault_node/set_parameters')
        self.mem_reset_cli = self.create_client(Trigger, '/lane_memory/reset')
        self.flt_reset_cli = self.create_client(Trigger, '/lane_fault/reset')
        self.g_clear_cli = self.create_client(ClearEntireCostmap, '/global_costmap/clear_entirely_global_costmap')
        self.l_clear_cli = self.create_client(ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap')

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

    def _ekf_cb(self, m):
        with self._lock:
            self.ekf_odom = m

    def _inf_cb(self, m):
        with self._lock:
            self.infs.append(m)

    def _seg_cb(self, m):
        with self._lock:
            self.segs.append(m)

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

    def set_params(self, cli, kv: Dict):
        assert cli.wait_for_service(timeout_sec=5.0)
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
        self.wait_future(fut)
        for r in fut.result().results:
            assert r.successful, r.reason

    def call_trigger(self, cli):
        assert cli.wait_for_service(timeout_sec=5.0)
        fut = cli.call_async(Trigger.Request())
        self.wait_future(fut)
        assert fut.result().success

    def spawn_box(self, name: str, x: float, y: float, lx: float, ly: float, lz: float):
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
        subprocess.run(
            ['gz', 'service', '-s', '/world/mercury_world/create',
             '--reqtype', 'gz.msgs.EntityFactory', '--reptype', 'gz.msgs.Boolean',
             '--timeout', '3000', '--req', req],
            check=False, capture_output=True, text=True,
        )

    def remove_entity(self, name: str):
        req = f'name: "{name}" type: MODEL'
        subprocess.run(
            ['gz', 'service', '-s', '/world/mercury_world/remove',
             '--reqtype', 'gz.msgs.Entity', '--reptype', 'gz.msgs.Boolean',
             '--timeout', '3000', '--req', req],
            check=False, capture_output=True, text=True,
        )

    def reset_robot(self, x: float, y: float, yaw: float):
        zero = Twist()
        for _ in range(4):
            self.cmd_pub.publish(zero)
            self.spin_for(0.05)
        qz = math.sin(0.5 * yaw)
        qw = math.cos(0.5 * yaw)
        # Only teleport in Gazebo if robot is not already resting cleanly at target start pose
        need_tp = True
        if self.gt_odom is not None:
            gp = self.gt_odom.pose.pose.position
            gyaw = _quat_to_yaw(self.gt_odom.pose.pose.orientation)
            if math.hypot(gp.x - x, gp.y - y) < 0.15 and abs(math.atan2(math.sin(gyaw - yaw), math.cos(gyaw - yaw))) < 0.05:
                need_tp = False
        if need_tp:
            req_str = (
                f'name: "skid_steer_bot" position: {{x: {x} y: {y} z: 0.01}} '
                f'orientation: {{x: 0 y: 0 z: {qz} w: {qw}}}'
            )
            subprocess.run(
                ['gz', 'service', '-s', '/world/mercury_world/set_pose',
                 '--reqtype', 'gz.msgs.Pose', '--reptype', 'gz.msgs.Boolean',
                 '--timeout', '3000', '--req', req_str],
                check=True, capture_output=True, text=True,
            )
        for _ in range(3):
            msg = PoseWithCovarianceStamped()
            msg.header.stamp = self._sim_stamp()
            msg.header.frame_id = 'odom'
            msg.pose.pose.position.x = float(x)
            msg.pose.pose.position.y = float(y)
            msg.pose.pose.orientation.z = float(qz)
            msg.pose.pose.orientation.w = float(qw)
            for idx in (0, 7, 14, 21, 28, 35):
                msg.pose.covariance[idx] = 1e-4
            self.ekf_pose_pub.publish(msg)
            self.cmd_pub.publish(zero)
            self.spin_sim(0.15)
        self.call_trigger(self.mem_reset_cli)
        self.call_trigger(self.flt_reset_cli)
        for cli in (self.g_clear_cli, self.l_clear_cli):
            if cli.service_is_ready():
                self.wait_future(cli.call_async(ClearEntireCostmap.Request()), timeout_wall=5.0)
        self.spin_sim(1.5)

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
    ) -> Dict:
        sx, sy, syaw, gx, gy, obs = SCENARIOS[scenario]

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
        self.set_params(self.flt_param_cli, {'scenario': scenario, 'seed': int(seed), 'enable_faults': True})

        self.remove_entity('eval_obs')
        if obs is not None:
            self.spawn_box('eval_obs', *obs)

        self.reset_robot(sx, sy, syaw)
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
            self._ep_active = True

        assert self.nav_client.wait_for_server(timeout_sec=10.0)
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
        assert gh is not None and gh.accepted, 'NavigateToPose goal rejected'
        rf = gh.get_result_async()

        last_seg_t: Optional[float] = None
        last_watch_wall = 0.0
        false_lane_time = 0.0
        false_logged = False
        while not rf.done() and (self.sim_now() - sim_start) < timeout_sim_sec:
            time.sleep(0.05)
            now_s = self.sim_now()
            with self._lock:
                latest = self.segs[-1] if self.segs else None
                gt_snap = self.gt_odom
            if self.watch_obs is not None:
                now_wall = time.monotonic()
                if (now_wall - last_watch_wall) >= 0.1:
                    last_watch_wall = now_wall
                    self.watch_obs.update(self._sim_stamp(), now_s, gt_snap, latest)
            if latest is not None:
                false_segs = [
                    s for s in latest.segments
                    if (abs(0.5 * (s.start.y + s.end.y)) < 1.8) and (0.0 <= 0.5 * (s.start.x + s.end.x) <= 18.0)
                ]
                if false_segs and not false_logged and scenario == 'T1':
                    false_logged = True
                    s0 = false_segs[0]
                    print(f'[DEBUG T1] unexpected interior seg: id={s0.id} p=({s0.start.x:.2f},{s0.start.y:.2f})->({s0.end.x:.2f},{s0.end.y:.2f})', flush=True)
                if last_seg_t is not None and false_segs:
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

        completed = 0
        if rf.done():
            st = rf.result().status
            completed = 1 if st == GoalStatus.STATUS_SUCCEEDED else 0
            if completed == 0:
                with self._lock:
                    gp = self.gt_odom.pose.pose.position if self.gt_odom else None
                    seg_dump = [(round(0.5*(s.start.x+s.end.x),2), round(0.5*(s.start.y+s.end.y),2)) for s in (self.segs[-1].segments if self.segs else [])]
                if gp is not None:
                    print(f'[DEBUG {policy}_{scenario}] status={st} gt_end=({gp.x:.2f},{gp.y:.2f}) seg_mids={seg_dump[:15]}', flush=True)
        else:
            cf = gh.cancel_goal_async()
            self.wait_future(cf, timeout_wall=5.0)

        wall_end = time.monotonic()
        sim_end = self.sim_now()
        if obs is not None:
            self.remove_entity('eval_obs')

        sim_dt = max(1e-3, sim_end - sim_start)
        wall_dt = max(1e-3, wall_end - wall_start)
        rtf = sim_dt / wall_dt
        avg_spd = path_dist / sim_dt

        valid_ms = [m.compute_ms for m in self.infs if m.valid]
        med_ms = float(statistics.median(valid_ms)) if valid_ms else 0.0
        p95_ms = float(np.percentile(valid_ms, 95)) if valid_ms else 0.0

        mppi_failures = 0
        missed_warn = 0
        if os.path.exists(log_path):
            with open(log_path, 'rb') as f:
                f.seek(log_off_before)
                chunk = f.read().decode('utf-8', errors='ignore')
                mppi_failures = chunk.count('Failed to make progress') + chunk.count('Aborting')
                missed_warn = chunk.count('Control loop missed its desired rate')
        total_ticks = max(1, int(round(sim_dt * 10.0)))
        missed_pct = 100.0 * missed_warn / total_ticks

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
            'notes': f'watch=1;ablation={ablation}' if self.watch_obs is not None else f'ablation={ablation}',
        }


_SIM_PROC_RE = re.compile(
    r'gz sim|rviz2|parameter_bridge|clock_throttle|controller_server|planner_server|'
    r'bt_navigator|behavior_server|lifecycle_manager|lane_costmap_node|lane_memory_node|'
    r'cmd_safety_node|lane_fault_node|ekf_node|navsat_transform|robot_state_publisher|'
    r'static_transform_publisher|gps_relay|twist_to_stamped|lane_bev_carrot|ros2 launch'
)


def _kill_sim_procs():
    """Kill leftover Gazebo/Nav2/RViz/lane processes without ever killing self or ancestor shells."""
    ancestors = set()
    cur = os.getpid()
    while cur > 1 and cur not in ancestors:
        ancestors.add(cur)
        try:
            with open(f'/proc/{cur}/stat', 'r') as f:
                # Field 4 (after ')') is ppid; split at last ')' safely
                rest = f.read().rsplit(')', 1)[1].split()
                cur = int(rest[1])
        except Exception:
            break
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
                os.kill(pid, signal.SIGKILL)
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

    log_path = '/tmp/eval_harness_watch_sim.log' if parsed.watch else '/tmp/eval_harness_sim.log'
    _kill_sim_procs()
    time.sleep(0.5)
    log_f = open(log_path, 'w')
    launch_cmd = [
        'ros2', 'launch', 'bringup', 'bringup_sim.launch.py',
        f'headless:={"false" if parsed.watch else "true"}',
        'enable_fault_injector:=true',
        'memory_policy:=prob_kl_future',
    ]
    if parsed.watch:
        launch_cmd.extend(['use_rviz:=true', 'show_carrot_window:=false', 'rviz_config:=watch.rviz'])
    proc = subprocess.Popen(
        launch_cmd,
        stdout=log_f, stderr=subprocess.STDOUT, preexec_fn=os.setsid,
    )

    try:
        rclpy.init()
        node = EvalHarnessNode()
        spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
        spin_thread.start()
        tg = TrackGeometry()
        if parsed.watch:
            node.watch_obs = WatchObserver(node, tg.stripe_segments())

        t0 = time.monotonic()
        wait_limit = 60.0 if parsed.watch else 45.0
        while time.monotonic() - t0 < wait_limit:
            time.sleep(0.2)
            if node.segs and node.nav_client.server_is_ready() and node.mem_param_cli.service_is_ready():
                break
        assert node.segs and node.nav_client.server_is_ready(), 'Sim stack failed to start'
        node.spin_sim(6.0)

        if parsed.calibrate_drift:
            node.calibrate_drift()
            return

        done_keys = set()
        write_header = not (parsed.resume and os.path.exists(out_path) and os.path.getsize(out_path) > 0)
        if parsed.resume and os.path.exists(out_path):
            with open(out_path, 'r', newline='') as f:
                for row in csv.DictReader(f):
                    done_keys.add((row['policy'], row['scenario'], int(row['seed']), row['notes']))

        policies = [p.strip() for p in parsed.policies.split(',') if p.strip()]
        scenarios = [s.strip().upper() for s in parsed.scenarios.split(',') if s.strip()]
        seeds = parse_seeds(parsed.seeds)
        date_str = datetime.date.today().isoformat()

        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            if write_header:
                writer.writeheader()
                f.flush()

            for policy in policies:
                for scen in scenarios:
                    for seed in seeds:
                        note_tag = f'watch=1;ablation={parsed.ablation}' if parsed.watch else f'ablation={parsed.ablation}'
                        if (policy, scen, seed, note_tag) in done_keys:
                            continue
                        res = node.run_episode(
                            tg, policy, scen, seed, parsed.ablation, log_path=log_path,
                        )
                        row = {
                            'run_id': f'{policy}_{scen}_s{seed}_{parsed.ablation}',
                            'commit': commit,
                            'date': date_str,
                            'where': 'sim',
                            **res,
                        }
                        writer.writerow(row)
                        f.flush()
                        print(
                            f'[{row["run_id"]}] cross={row["crossings"]} max_pen={row["max_crossing_m"]:.3f} '
                            f'done={row["completed"]} spd={row["avg_speed_mps"]:.3f} '
                            f'false_t={row["false_lane_time_s"]:.2f} rtf={row["real_time_factor"]:.3f} '
                            f'ms=({row["critic_ms_median"]:.2f}/{row["critic_ms_p95"]:.2f})',
                            flush=True,
                        )
    finally:
        try:
            rclpy.shutdown()
        except Exception:
            pass
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            proc.wait(timeout=5)
        except Exception:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                pass
        _kill_sim_procs()
        log_f.close()


if __name__ == '__main__':
    main()
