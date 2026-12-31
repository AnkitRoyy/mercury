#!/usr/bin/env python3
"""
lane_fault_node.py
------------------
Deterministic seeded fault injector for Phase 5 simulation scenarios T1..T10.
Proxies:
  /camera/image_raw_sim          -> /camera/image_raw
  /perception/lane_observations_raw -> /perception/lane_observations
  /perception/visibility_mask_raw   -> /perception/visibility_mask
Triggered by robot ground-truth x/odom + simulation time with deterministic RNG.
"""

import array
import math
import random
from typing import Optional

from geometry_msgs.msg import Point
from lane_memory_msgs.msg import LaneSegment, LaneSegmentArray
from nav_msgs.msg import OccupancyGrid, Odometry
import numpy as np
from rcl_interfaces.msg import SetParametersResult
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import String
from std_srvs.srv import Trigger

OBSERVED = 0
LEFT = 0
RIGHT = 1


class LaneFaultNode(Node):

    def __init__(self):
        super().__init__('lane_fault_node')

        self.declare_parameter('scenario', 'T1')
        self.declare_parameter('seed', 0)
        self.declare_parameter('enable_faults', True)
        self.declare_parameter('custom_occlude_side', 'none')
        self.declare_parameter('custom_occlude_start_x', 0.0)
        self.declare_parameter('custom_occlude_len_m', 0.0)
        self.declare_parameter('custom_clutter_count', 0)

        self._scenario = str(self.get_parameter('scenario').value).upper()
        self._seed = int(self.get_parameter('seed').value)
        self._enabled = bool(self.get_parameter('enable_faults').value)
        self._custom_occ_side = str(self.get_parameter('custom_occlude_side').value).lower()
        self._custom_occ_start = float(self.get_parameter('custom_occlude_start_x').value)
        self._custom_occ_len = float(self.get_parameter('custom_occlude_len_m').value)
        self._custom_clutter = int(self.get_parameter('custom_clutter_count').value)

        self._rng = random.Random(self._seed)
        self._np_rng = np.random.default_rng(self._seed)
        self._jitter = 0.0
        self._t5_phase = 0.0
        self._t6_fx_off = 0.0
        self._t8_phase = 0.0
        self._sample_seed_jitter()
        self._gt_x = 0.0
        self._gt_y = 0.0
        self._trigger_t: Optional[float] = None
        self._false_frames_sent = 0
        self._clutter_ids_phase = 0
        self._cam_frame_idx = 0

        rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        best = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)

        self._cam_pub = self.create_publisher(Image, '/camera/image_raw', best)
        self._obs_pub = self.create_publisher(LaneSegmentArray, '/perception/lane_observations', rel)
        self._vis_pub = self.create_publisher(OccupancyGrid, '/perception/visibility_mask', rel)
        # Read-only status telemetry for --watch display (zero effect on fault behavior)
        self._status_pub = self.create_publisher(String, '/lane_fault/status', rel)

        self.create_subscription(Image, '/camera/image_raw_sim', self._cam_cb, best)
        self.create_subscription(LaneSegmentArray, '/perception/lane_observations_raw', self._obs_cb, rel)
        self.create_subscription(OccupancyGrid, '/perception/visibility_mask_raw', self._vis_cb, rel)
        self.create_subscription(Odometry, '/ground_truth/odom', self._gt_cb, best)

        self.create_service(Trigger, '/lane_fault/reset', self._reset_cb)
        self.add_on_set_parameters_callback(self._on_params)

        self.get_logger().info(
            f'LaneFaultNode ready | scenario={self._scenario} seed={self._seed} enabled={self._enabled}'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _sample_seed_jitter(self):
        # Continuous seeded randomness (same ranges as legacy mod-5/mod-3/mod-7, same for all methods)
        jrng = random.Random(20_000 + int(self._seed))
        self._jitter = jrng.uniform(-0.24, 0.24)
        self._t5_phase = jrng.uniform(0.0, 1.05)
        self._t6_fx_off = jrng.uniform(-0.15, 0.15)
        self._t8_phase = jrng.uniform(0.0, 2.0 * math.pi)

    def _reset_state(self):
        self._rng = random.Random(self._seed)
        self._np_rng = np.random.default_rng(self._seed)
        self._sample_seed_jitter()
        self._trigger_t = None
        self._false_frames_sent = 0
        self._clutter_ids_phase = 0

    def _reset_cb(self, _req, res):
        self._reset_state()
        res.success = True
        res.message = f'reset {self._scenario} seed={self._seed}'
        return res

    def _on_params(self, params):
        for p in params:
            if p.name == 'scenario':
                self._scenario = str(p.value).upper()
            elif p.name == 'seed':
                self._seed = int(p.value)
            elif p.name == 'enable_faults':
                self._enabled = bool(p.value)
            elif p.name == 'custom_occlude_side':
                self._custom_occ_side = str(p.value).lower()
            elif p.name == 'custom_occlude_start_x':
                self._custom_occ_start = float(p.value)
            elif p.name == 'custom_occlude_len_m':
                self._custom_occ_len = float(p.value)
            elif p.name == 'custom_clutter_count':
                self._custom_clutter = int(p.value)
        self._reset_state()
        return SetParametersResult(successful=True)

    def _gt_cb(self, msg: Odometry):
        self._gt_x = float(msg.pose.pose.position.x)
        self._gt_y = float(msg.pose.pose.position.y)

    def _window_active(self, trigger_x: float, dur_s: float) -> bool:
        if not self._enabled:
            return False
        now = self._now_sec()
        if self._trigger_t is None and self._gt_x >= trigger_x:
            self._trigger_t = now
        if self._trigger_t is None:
            return False
        return (now - self._trigger_t) <= dur_s

    def _is_blind_frame(self) -> str:
        if not self._enabled or self._scenario == 'T1':
            return 'none'
        jitter = self._jitter
        now = self._now_sec()
        if self._scenario in ('T2', 'T2A'):
            # Right side occluded past x >= 1.5m so only left lane remains visible until obstacle forces right hug
            return 'occlude_right' if self._gt_x >= (1.5 + 0.3 * jitter) else 'none'
        if self._scenario == 'T2B':
            # Temporary right-side occlusion for 2.5 m of travel (stays below 4.0 m blind-stop limit)
            trig = 1.5 + 0.3 * jitter
            return 'occlude_right' if (trig <= self._gt_x <= trig + 2.5) else 'none'
        if self._scenario == 'CUSTOM':
            if self._custom_occ_side == 'right' and self._custom_occ_len > 0.0:
                return 'occlude_right' if (self._custom_occ_start <= self._gt_x <= self._custom_occ_start + self._custom_occ_len) else 'none'
            return 'none'
        if self._scenario == 'T3':
            return 'blackout' if self._window_active(17.5 + jitter, 3.5) else 'none'
        if self._scenario == 'T4':
            return 'glare' if self._window_active(3.2 + jitter, 3.0) else 'none'
        if self._scenario == 'T5':
            if 2.8 <= self._gt_x <= 7.8:
                phase = (now + self._t5_phase) % 1.05
                return 'blackout' if phase < 0.70 else 'none'
            return 'none'
        if self._scenario == 'T7':
            return 'glare' if self._window_active(2.5 + jitter, 2.5) else 'none'
        if self._scenario == 'T8':
            return 'blackout' if self._window_active(3.3 + jitter, 3.2) else 'none'
        if self._scenario == 'T9':
            return 'blackout' if self._window_active(2.2 + jitter, 2.8) else 'none'
        if self._scenario == 'T10':
            return 'blackout' if self._window_active(3.0 + jitter, 3.0) else 'none'
        return 'none'

    def _cam_cb(self, msg: Image):
        mode = self._is_blind_frame()
        if mode == 'none':
            self._cam_pub.publish(msg)
            return

        h, w = int(msg.height), int(msg.width)
        ch = max(1, len(msg.data) // max(1, h * w))
        arr = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, ch)).copy()
        if mode == 'blackout':
            arr[:] = 0
        elif mode == 'glare':
            # Wash out road region with sun saturation + high-intensity noise streak
            r0 = int(0.32 * h)
            arr[r0:, :, :] = np.clip(arr[r0:, :, :].astype(np.int16) + 185, 0, 255).astype(np.uint8)
        elif mode == 'occlude_right':
            # Leave camera intact; occlude right-lane observations and right-side visibility only
            self._cam_pub.publish(msg)
            return

        out = Image()
        out.header = msg.header
        out.height = msg.height
        out.width = msg.width
        out.encoding = msg.encoding
        out.is_bigendian = msg.is_bigendian
        out.step = msg.step
        out.data = arr.tobytes()
        self._cam_pub.publish(out)

    def _obs_cb(self, msg: LaneSegmentArray):
        if not self._enabled or self._scenario == 'T1':
            self._obs_pub.publish(msg)
            return

        mode = self._is_blind_frame()
        out = LaneSegmentArray()
        out.header = msg.header

        lat_bias = 0.0
        if self._scenario == 'T8':
            lat_bias = 0.14 * math.sin(0.8 * self._now_sec() + self._t8_phase)

        for seg in msg.segments:
            if mode == 'occlude_right' and int(seg.side) == RIGHT:
                continue
            if mode == 'blackout':
                continue
            if lat_bias != 0.0:
                s_copy = LaneSegment()
                s_copy.id = seg.id
                s_copy.side = seg.side
                s_copy.source = seg.source
                s_copy.start = Point(x=seg.start.x, y=seg.start.y + lat_bias, z=0.0)
                s_copy.end = Point(x=seg.end.x, y=seg.end.y + lat_bias, z=0.0)
                s_copy.confidence = seg.confidence
                s_copy.existence_prob = seg.existence_prob
                s_copy.log_odds = seg.log_odds
                s_copy.sigma_m = seg.sigma_m
                s_copy.distance_since_seen_m = seg.distance_since_seen_m
                s_copy.last_seen = seg.last_seen
                out.segments.append(s_copy)
            else:
                out.segments.append(seg)

        # T6 / T10: brief spurious false lane crossing corridor interior in clear view
        fake_sent_now = False
        if self._scenario in ('T6', 'T10') and self._gt_x >= 1.4 and self._false_frames_sent < 3:
            fake_sent_now = True
            self._false_frames_sent += 1
            fx = self._gt_x + 2.2 + self._t6_fx_off
            for k in range(3):
                y0 = -1.2 + k * 0.8
                fake = LaneSegment()
                fake.id = 9000 + k
                fake.side = RIGHT if y0 < 0 else LEFT
                fake.source = OBSERVED
                fake.start = Point(x=float(fx), y=float(y0), z=0.0)
                fake.end = Point(x=float(fx), y=float(y0 + 0.65), z=0.0)
                fake.confidence = 0.65
                out.segments.append(fake)

        # T2 (right occluded + K_max clutter) / T7 / T10: upstream far clutter to exceed K_max=30 budget
        clutter_now = False
        if self._scenario == 'T2' and mode == 'occlude_right':
            clutter_now = True
            base_x = self._gt_x + 6.5
            for k in range(32):
                cx0 = base_x + 0.30 * k
                cseg = LaneSegment()
                cseg.id = 8000 + k
                cseg.side = LEFT
                cseg.source = OBSERVED
                cseg.start = Point(x=float(cx0), y=2.45, z=0.0)
                cseg.end = Point(x=float(cx0 + 0.22), y=2.45, z=0.0)
                cseg.confidence = 0.85
                out.segments.append(cseg)
        elif self._scenario == 'CUSTOM' and self._custom_clutter > 0 and mode == 'occlude_right':
            clutter_now = True
            base_x = self._gt_x + 6.5
            for k in range(self._custom_clutter):
                cx0 = base_x + 0.30 * k
                cseg = LaneSegment()
                cseg.id = 8000 + k
                cseg.side = LEFT
                cseg.source = OBSERVED
                cseg.start = Point(x=float(cx0), y=2.45, z=0.0)
                cseg.end = Point(x=float(cx0 + 0.22), y=2.45, z=0.0)
                cseg.confidence = 0.85
                out.segments.append(cseg)
        elif self._scenario in ('T7', 'T10'):
            clutter_now = True
            self._clutter_ids_phase = (self._clutter_ids_phase + 1) % 2
            base_x = self._gt_x + 6.5
            for k in range(18):
                cx0 = base_x + 0.35 * k
                for side, cy in ((LEFT, 2.45), (RIGHT, -2.55)):
                    cseg = LaneSegment()
                    cseg.id = 8000 + 2 * k + side
                    cseg.side = side
                    cseg.source = OBSERVED
                    cseg.start = Point(x=float(cx0), y=float(cy), z=0.0)
                    cseg.end = Point(x=float(cx0 + 0.25), y=float(cy), z=0.0)
                    cseg.confidence = 0.85
                    out.segments.append(cseg)

        st_msg = String()
        st_msg.data = (
            f'mode={mode}|fake={1 if fake_sent_now else 0}|'
            f'clutter={1 if clutter_now else 0}|bias={1 if lat_bias != 0.0 else 0}'
        )
        self._status_pub.publish(st_msg)
        self._obs_pub.publish(out)

    def _vis_cb(self, msg: OccupancyGrid):
        mode = self._is_blind_frame()
        if mode in ('blackout', 'glare'):
            # Camera blinded: clear visibility mask so robot does NOT delete real hidden walls
            cleared = OccupancyGrid()
            cleared.header = msg.header
            cleared.info = msg.info
            cleared.data = [-1] * len(msg.data)
            self._vis_pub.publish(cleared)
            return
        if mode == 'occlude_right':
            gw, gh = int(msg.info.width), int(msg.info.height)
            oy = float(msg.info.origin.position.y)
            res = float(msg.info.resolution)
            if gw > 0 and gh > 0 and len(msg.data) == gw * gh:
                arr = np.asarray(msg.data, dtype=np.int8).reshape((gh, gw)).copy()
                rows_y = oy + (np.arange(gh, dtype=np.float64) + 0.5) * res
                arr[rows_y < -0.2, :] = -1
                masked = OccupancyGrid()
                masked.header = msg.header
                masked.info = msg.info
                masked.data = array.array('b', arr.tobytes())
                self._vis_pub.publish(masked)
                return
        self._vis_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LaneFaultNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
