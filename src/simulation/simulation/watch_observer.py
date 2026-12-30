"""Read-only RViz watch observer for eval_harness (--watch mode)."""

import math
from typing import Dict, List, Optional, Tuple

from builtin_interfaces.msg import Time as TimeMsg
from geometry_msgs.msg import Point, Point32, PolygonStamped, PoseStamped
from lane_memory_msgs.msg import LaneSegmentArray
from nav_msgs.msg import Odometry, Path
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray


def _yaw_of(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class WatchObserver:
    """
    Pure passive observer for --watch mode.
    Never modifies parameters, fault streams, or control commands.
    Publishes:
      /watch/markers     (MarkerArray: GT white stripes, memory+confidence, hidden/fake, obstacle, goal, HUD+legend)
      /watch/actual_path (nav_msgs/Path)
      /watch/footprint   (geometry_msgs/PolygonStamped)
    """

    def __init__(self, node: Node, gt_stripes: List[Tuple[float, float, float, float]]):
        self._node = node
        self._gt_stripes = gt_stripes

        rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        self._marker_pub = node.create_publisher(MarkerArray, '/watch/markers', rel)
        self._path_pub = node.create_publisher(Path, '/watch/actual_path', rel)
        self._fp_pub = node.create_publisher(PolygonStamped, '/watch/footprint', rel)

        self._raw_obs: Optional[LaneSegmentArray] = None
        self._filt_obs: Optional[LaneSegmentArray] = None
        self._fault_status: str = 'mode=none|fake=0|clutter=0|bias=0'
        node.create_subscription(LaneSegmentArray, '/perception/lane_observations_raw', self._raw_cb, rel)
        node.create_subscription(LaneSegmentArray, '/perception/lane_observations', self._filt_cb, rel)
        node.create_subscription(String, '/lane_fault/status', self._status_cb, rel)

        # Episode display metadata
        self.scenario = 'T1'
        self.policy = 'prob_kl_future'
        self.seed = 0
        self.goal_xy = (0.0, 0.0)
        self.obs_box: Optional[Tuple[float, float, float, float, float]] = None
        self._ep_start_s = 0.0
        self._actual_poses: List[PoseStamped] = []
        self._last_path_xy: Optional[Tuple[float, float]] = None
        self._fault_active = False
        self._fault_label = 'none'
        self._fault_start_s: Optional[float] = None
        self._fault_end_s: Optional[float] = None

    def _raw_cb(self, msg: LaneSegmentArray):
        self._raw_obs = msg

    def _filt_cb(self, msg: LaneSegmentArray):
        self._filt_obs = msg

    def _status_cb(self, msg: String):
        self._fault_status = msg.data

    def start_episode(
        self,
        scenario: str,
        policy: str,
        seed: int,
        goal_xy: Tuple[float, float],
        obs_box: Optional[Tuple[float, float, float, float, float]],
        sim_start_s: float,
    ):
        self.scenario = scenario
        self.policy = policy
        self.seed = seed
        self.goal_xy = goal_xy
        self.obs_box = obs_box
        self._ep_start_s = sim_start_s
        self._actual_poses.clear()
        self._last_path_xy = None
        self._fault_active = False
        self._fault_label = 'none'
        self._fault_start_s = None
        self._fault_end_s = None
        self._raw_obs = None
        self._filt_obs = None

    def _parse_fault(self, elapsed_s: float) -> Tuple[bool, str]:
        parts: Dict[str, str] = {}
        for kv in self._fault_status.split('|'):
            if '=' in kv:
                k, v = kv.split('=', 1)
                parts[k] = v
        mode = parts.get('mode', 'none')
        active_tags = []
        if mode != 'none':
            active_tags.append(mode)
        if parts.get('fake') == '1':
            active_tags.append('fake_line')
        if parts.get('clutter') == '1':
            active_tags.append('clutter')
        if parts.get('bias') == '1':
            active_tags.append('drift_bias')
        is_active = len(active_tags) > 0
        label = '+'.join(active_tags) if active_tags else 'none'

        if is_active and not self._fault_active:
            self._fault_active = True
            self._fault_label = label
            self._fault_start_s = elapsed_s
            self._fault_end_s = None
            print(f'[WATCH t={elapsed_s:.2f}s] FAULT STARTED: {label}', flush=True)
        elif not is_active and self._fault_active:
            self._fault_active = False
            self._fault_end_s = elapsed_s
            print(f'[WATCH t={elapsed_s:.2f}s] FAULT ENDED (was {self._fault_label})', flush=True)
        elif is_active:
            self._fault_label = label
        return is_active, label

    def _split_hidden_and_faked(self):
        hidden: List[Tuple[float, float, float, float]] = []
        faked: List[Tuple[float, float, float, float]] = []
        raw_segs = self._raw_obs.segments if self._raw_obs is not None else []
        filt_segs = self._filt_obs.segments if self._filt_obs is not None else []

        filt_mids = [
            (int(s.side), 0.5 * (s.start.x + s.end.x), 0.5 * (s.start.y + s.end.y))
            for s in filt_segs if int(s.id) < 8000
        ]
        for rs in raw_segs:
            rx = 0.5 * (rs.start.x + rs.end.x)
            ry = 0.5 * (rs.start.y + rs.end.y)
            matched = any(
                side == int(rs.side) and math.hypot(rx - fx, ry - fy) < 0.25
                for side, fx, fy in filt_mids
            )
            if not matched:
                hidden.append((float(rs.start.x), float(rs.start.y), float(rs.end.x), float(rs.end.y)))

        raw_mids = [
            (int(s.side), 0.5 * (s.start.x + s.end.x), 0.5 * (s.start.y + s.end.y))
            for s in raw_segs
        ]
        for fs in filt_segs:
            fx = 0.5 * (fs.start.x + fs.end.x)
            fy = 0.5 * (fs.start.y + fs.end.y)
            is_synth = int(fs.id) >= 8000 or not any(
                side == int(fs.side) and math.hypot(fx - rx, fy - ry) < 0.25
                for side, rx, ry in raw_mids
            )
            if is_synth:
                faked.append((float(fs.start.x), float(fs.start.y), float(fs.end.x), float(fs.end.y)))

        return hidden, faked

    def update(
        self,
        stamp: TimeMsg,
        sim_now_s: float,
        gt_odom: Optional[Odometry],
        mem_msg: Optional[LaneSegmentArray],
    ):
        elapsed = max(0.0, sim_now_s - self._ep_start_s)
        fault_on, fault_label = self._parse_fault(elapsed)

        rx, ry, ryaw, speed = 0.0, 0.0, 0.0, 0.0
        if gt_odom is not None:
            p = gt_odom.pose.pose.position
            rx, ry = float(p.x), float(p.y)
            ryaw = _yaw_of(gt_odom.pose.pose.orientation)
            tw = gt_odom.twist.twist
            speed = math.hypot(float(tw.linear.x), float(tw.linear.y))

            if self._last_path_xy is None or math.hypot(rx - self._last_path_xy[0], ry - self._last_path_xy[1]) >= 0.05:
                ps = PoseStamped()
                ps.header.frame_id = 'map'
                ps.header.stamp = stamp
                ps.pose = gt_odom.pose.pose
                self._actual_poses.append(ps)
                self._last_path_xy = (rx, ry)

            path_msg = Path()
            path_msg.header.frame_id = 'map'
            path_msg.header.stamp = stamp
            path_msg.poses = self._actual_poses
            self._path_pub.publish(path_msg)

            c, s = math.cos(ryaw), math.sin(ryaw)
            fp = PolygonStamped()
            fp.header.frame_id = 'map'
            fp.header.stamp = stamp
            for bx, by in ((0.305, 0.330), (0.305, -0.330), (-0.340, -0.330), (-0.340, 0.330)):
                fp.polygon.points.append(Point32(
                    x=float(rx + c * bx - s * by),
                    y=float(ry + s * bx + c * by),
                    z=0.05,
                ))
            self._fp_pub.publish(fp)

        ma = MarkerArray()

        # 1. Real GT white lines from jaiblender.dae (bright WHITE)
        gt_m = Marker()
        gt_m.header.frame_id = 'map'
        gt_m.header.stamp = stamp
        gt_m.ns = 'gt_white_lines'
        gt_m.id = 0
        gt_m.type = Marker.LINE_LIST
        gt_m.action = Marker.ADD
        gt_m.scale.x = 0.06
        gt_m.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.95)
        for x0, y0, x1, y1 in self._gt_stripes:
            # Show nearby 40 m track window cleanly around robot
            if abs(x0 - rx) <= 22.0 and abs(y0 - ry) <= 18.0:
                gt_m.points.append(Point(x=x0, y=y0, z=0.03))
                gt_m.points.append(Point(x=x1, y=y1, z=0.03))
        ma.markers.append(gt_m)

        # 2. Remembered lines + confidence color (CYAN=1.0 -> ORANGE=0.2) + text labels
        mem_m = Marker()
        mem_m.header.frame_id = 'map'
        mem_m.header.stamp = stamp
        mem_m.ns = 'memory_segments'
        mem_m.id = 0
        mem_m.type = Marker.LINE_LIST
        mem_m.action = Marker.ADD
        mem_m.scale.x = 0.08
        mem_segs = mem_msg.segments if mem_msg is not None else []
        for sg in mem_segs:
            p_val = max(0.0, min(1.0, float(sg.existence_prob)))
            col = ColorRGBA(
                r=float(1.0 - p_val),
                g=float(0.45 + 0.55 * p_val),
                b=float(p_val),
                a=float(max(0.35, p_val)),
            )
            p0 = Point(x=float(sg.start.x), y=float(sg.start.y), z=0.07)
            p1 = Point(x=float(sg.end.x), y=float(sg.end.y), z=0.07)
            mem_m.points.extend([p0, p1])
            mem_m.colors.extend([col, col])
        ma.markers.append(mem_m)

        # Clear old confidence text markers then show nearest 10 labels cleanly
        del_lbl = Marker()
        del_lbl.header.frame_id = 'map'
        del_lbl.header.stamp = stamp
        del_lbl.ns = 'memory_conf'
        del_lbl.action = Marker.DELETEALL
        ma.markers.append(del_lbl)

        near_segs = sorted(
            mem_segs,
            key=lambda s: math.hypot(0.5 * (s.start.x + s.end.x) - rx, 0.5 * (s.start.y + s.end.y) - ry),
        )[:8]
        for idx, sg in enumerate(near_segs):
            tm = Marker()
            tm.header.frame_id = 'map'
            tm.header.stamp = stamp
            tm.ns = 'memory_conf'
            tm.id = idx + 1
            tm.type = Marker.TEXT_VIEW_FACING
            tm.action = Marker.ADD
            tm.pose.position = Point(
                x=0.5 * (float(sg.start.x) + float(sg.end.x)),
                y=0.5 * (float(sg.start.y) + float(sg.end.y)),
                z=0.30,
            )
            tm.pose.orientation.w = 1.0
            tm.scale.z = 0.22
            tm.color = ColorRGBA(r=0.2, g=1.0, b=1.0, a=0.95)
            tm.text = f'p={sg.existence_prob:.2f}'
            ma.markers.append(tm)

        # 3. Fault hidden (RED) and faked (MAGENTA) segments
        hidden, faked = self._split_hidden_and_faked()
        for ns_name, seg_list, col in (
            ('fault_hidden', hidden, ColorRGBA(r=1.0, g=0.12, b=0.12, a=0.95)),
            ('fault_fake', faked, ColorRGBA(r=1.0, g=0.0, b=1.0, a=0.95)),
        ):
            fm = Marker()
            fm.header.frame_id = 'map'
            fm.header.stamp = stamp
            fm.ns = ns_name
            fm.id = 0
            fm.type = Marker.LINE_LIST
            fm.action = Marker.ADD if seg_list else Marker.DELETE
            fm.scale.x = 0.09
            fm.color = col
            for x0, y0, x1, y1 in seg_list:
                fm.points.append(Point(x=x0, y=y0, z=0.11))
                fm.points.append(Point(x=x1, y=y1, z=0.11))
            ma.markers.append(fm)

        # 4. Obstacle box (ORANGE CUBE)
        obs_m = Marker()
        obs_m.header.frame_id = 'map'
        obs_m.header.stamp = stamp
        obs_m.ns = 'obstacle'
        obs_m.id = 0
        obs_m.type = Marker.CUBE
        if self.obs_box is not None:
            ox, oy, lx, ly, lz = self.obs_box
            obs_m.action = Marker.ADD
            obs_m.pose.position = Point(x=ox, y=oy, z=0.5 * lz)
            obs_m.pose.orientation.w = 1.0
            obs_m.scale.x, obs_m.scale.y, obs_m.scale.z = lx, ly, lz
            obs_m.color = ColorRGBA(r=1.0, g=0.45, b=0.0, a=0.80)
        else:
            obs_m.action = Marker.DELETE
        ma.markers.append(obs_m)

        # 5. Goal sphere (GREEN)
        gm = Marker()
        gm.header.frame_id = 'map'
        gm.header.stamp = stamp
        gm.ns = 'goal'
        gm.id = 0
        gm.type = Marker.SPHERE
        gm.action = Marker.ADD
        gm.pose.position = Point(x=float(self.goal_xy[0]), y=float(self.goal_xy[1]), z=0.25)
        gm.pose.orientation.w = 1.0
        gm.scale.x = gm.scale.y = gm.scale.z = 0.40
        gm.color = ColorRGBA(r=0.1, g=1.0, b=0.2, a=0.95)
        ma.markers.append(gm)

        # 6. On-screen HUD + Color Legend floating clearly above corridor
        if fault_on:
            f_txt = f'ACTIVE [{fault_label}] (start t={self._fault_start_s:.1f}s)'
        elif self._fault_end_s is not None:
            f_txt = f'ENDED @ t={self._fault_end_s:.1f}s (start {self._fault_start_s:.1f}s)'
        else:
            f_txt = 'NONE'

        hud = Marker()
        hud.header.frame_id = 'map'
        hud.header.stamp = stamp
        hud.ns = 'hud'
        hud.id = 0
        hud.type = Marker.TEXT_VIEW_FACING
        hud.action = Marker.ADD
        hud.pose.position = Point(x=rx + 1.5, y=ry + 3.0, z=1.5)
        hud.pose.orientation.w = 1.0
        hud.scale.z = 0.22
        hud.color = ColorRGBA(r=1.0, g=1.0, b=0.85, a=1.0)
        hud.text = (
            f'TEST: {self.scenario} | METHOD: {self.policy} | SEED: {self.seed}\n'
            f'TIME: {elapsed:.1f} s | SPEED: {speed:.3f} m/s | MEM: {len(mem_segs)} segs\n'
            f'FAULT: {f_txt}\n'
            f'LEGEND: WHITE=Real Lines | CYAN/AMBER=Remembered(p)\n'
            f'RED=Fault Hidden | MAGENTA=Fault Faked | ORANGE=Obstacle\n'
            f'GREEN=Goal & Plan | YELLOW=MPPI & Footprint | BLUE=Actual Path'
        )
        ma.markers.append(hud)

        self._marker_pub.publish(ma)
