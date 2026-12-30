#!/usr/bin/env python3
"""
lane_memory_node.py
-------------------
Maintains lane segment memory in odom with Bayesian log-odds existence (p),
distance-indexed drift uncertainty (sigma(d)), and influence-guided pruning.

Subscribes:
  - /perception/lane_observations  (lane_memory_msgs/LaneSegmentArray, odom)
  - /perception/visibility_mask    (nav_msgs/OccupancyGrid, odom)
  - /lane_memory/influence         (lane_memory_msgs/LaneInfluence)

Publishes:
  - /lane_memory/segments          (lane_memory_msgs/LaneSegmentArray, odom)
  - /perception/lane_costmap_local (nav_msgs/OccupancyGrid, odom, 10 Hz)
  - /perception/road_costmap       (nav_msgs/OccupancyGrid, map, <= 2 Hz)
"""

import array
import math
from typing import Dict, Optional, Tuple

from action_msgs.srv import CancelGoal
from builtin_interfaces.msg import Time as TimeMsg
import numpy as np
import rclpy
import rclpy.duration
import rclpy.time
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from std_srvs.srv import Trigger
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
import tf2_ros

from geometry_msgs.msg import Point
from lane_memory_msgs.msg import LaneInfluence, LaneSegment, LaneSegmentArray
from nav2_msgs.msg import SpeedLimit
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import String

from lane_memory.memory_core import (
    LaneMemoryConfig,
    LaneMemoryCore,
    clear_oriented_footprint,
    rasterize_segment,
)


def _quat_to_rot_2d(q) -> Tuple[float, float]:
    qx, qy, qz, qw = q.x, q.y, q.z, q.w
    fx = 1.0 - 2.0 * (qy * qy + qz * qz)
    fy = 2.0 * (qx * qy + qz * qw)
    n = max(1e-6, math.hypot(fx, fy))
    return fx / n, fy / n


def _sec_to_time_msg(sec: float) -> TimeMsg:
    s = max(0.0, float(sec))
    whole = int(math.floor(s))
    nsec = int(round((s - whole) * 1e9))
    if nsec >= 1_000_000_000:
        whole += 1
        nsec -= 1_000_000_000
    msg = TimeMsg()
    msg.sec = whole
    msg.nanosec = nsec
    return msg


class LaneMemoryNode(Node):

    def __init__(self):
        super().__init__('lane_memory')

        self.declare_parameter('memory_policy', 'fixed')
        self.declare_parameter('fixed_decay_sec', 1.0)
        self.declare_parameter('fixed_long_decay_sec', 5.0)
        self.declare_parameter('path_distance_max_m', 3.0)
        self.declare_parameter('match_dist_m', 0.25)
        self.declare_parameter('sigma_0', 0.05)
        self.declare_parameter('drift_linear', 0.002)
        self.declare_parameter('drift_quad', 0.0)
        self.declare_parameter('sigma_max', 0.60)
        self.declare_parameter('max_segments', 30)
        self.declare_parameter('max_travel_dist_m', 5.0)

        # Phase 4 core safety toggles
        self.declare_parameter('enable_keep_nearby', True)
        self.declare_parameter('keep_nearby_dist_m', 1.5)
        self.declare_parameter('enable_clear_view_delete', True)
        self.declare_parameter('enable_unseen_slowdown', True)
        self.declare_parameter('blind_timeout_sec', 1.2)
        self.declare_parameter('slowdown_sigma_m', 0.09)
        self.declare_parameter('min_speed_limit_pct', 20.0)
        self.declare_parameter('max_blind_stop_dist_m', 4.0)

        # Footprint clearing (matches wheel-inclusive padded Ashwini URDF)
        self.declare_parameter('use_oriented_footprint_clear', True)
        self.declare_parameter('footprint_front_m', 0.345)
        self.declare_parameter('footprint_rear_m', 0.380)
        self.declare_parameter('footprint_half_width_m', 0.370)

        # Global costmap (/perception/road_costmap) — must stay 150x150m @ 0.10m, <= 2 Hz
        self.declare_parameter('map_width_m', 150.0)
        self.declare_parameter('map_height_m', 150.0)
        self.declare_parameter('resolution', 0.10)
        self.declare_parameter('map_origin_x', -75.0)
        self.declare_parameter('map_origin_y', -75.0)
        self.declare_parameter('global_publish_rate', 2.0)

        # Local costmap (/perception/lane_costmap_local) — 12x12m @ 0.05m in odom, 10 Hz
        self.declare_parameter('local_map_size_m', 12.0)
        self.declare_parameter('local_resolution', 0.05)
        self.declare_parameter('local_publish_rate', 10.0)
        self.declare_parameter('local_origin_step_m', 1.0)

        def _p(name):
            return self.get_parameter(name).value

        cfg = LaneMemoryConfig(
            policy=str(_p('memory_policy')),
            fixed_decay_sec=float(_p('fixed_decay_sec')),
            fixed_long_decay_sec=float(_p('fixed_long_decay_sec')),
            path_distance_max_m=float(_p('path_distance_max_m')),
            match_dist_m=float(_p('match_dist_m')),
            sigma_0=float(_p('sigma_0')),
            drift_linear=float(_p('drift_linear')),
            drift_quad=float(_p('drift_quad')),
            sigma_max=float(_p('sigma_max')),
            max_segments=int(_p('max_segments')),
            max_travel_dist_m=float(_p('max_travel_dist_m')),
            enable_keep_nearby=bool(_p('enable_keep_nearby')),
            keep_nearby_dist_m=float(_p('keep_nearby_dist_m')),
            enable_clear_view_delete=bool(_p('enable_clear_view_delete')),
            blind_timeout_sec=float(_p('blind_timeout_sec')),
            slowdown_sigma_m=float(_p('slowdown_sigma_m')),
            min_speed_limit_pct=max(20.0, float(_p('min_speed_limit_pct'))),
            max_blind_stop_dist_m=float(_p('max_blind_stop_dist_m')),
        )
        self._core = LaneMemoryCore(cfg)
        self._enable_unseen_slowdown = bool(_p('enable_unseen_slowdown'))
        self._last_speed_pct = 100.0
        self._blind_stop_sent = False

        self._use_oriented_clear = bool(_p('use_oriented_footprint_clear'))
        self._fp_front = float(_p('footprint_front_m'))
        self._fp_rear = float(_p('footprint_rear_m'))
        self._fp_half_w = float(_p('footprint_half_width_m'))

        self._res = float(_p('resolution'))
        self._origin_x = float(_p('map_origin_x'))
        self._origin_y = float(_p('map_origin_y'))
        self._grid_w = int(round(float(_p('map_width_m')) / self._res))
        self._grid_h = int(round(float(_p('map_height_m')) / self._res))
        global_rate = min(2.0, max(0.2, float(_p('global_publish_rate'))))

        self._local_size_m = float(_p('local_map_size_m'))
        self._local_res = float(_p('local_resolution'))
        self._local_step_m = float(_p('local_origin_step_m'))
        self._local_gw = int(round(self._local_size_m / self._local_res))
        self._local_gh = int(round(self._local_size_m / self._local_res))
        half_m = 0.5 * self._local_size_m
        self._local_ox = math.floor(-half_m / self._local_step_m) * self._local_step_m
        self._local_oy = math.floor(-half_m / self._local_step_m) * self._local_step_m
        local_rate = float(_p('local_publish_rate'))

        self._vis_grid: Optional[np.ndarray] = None
        self._vis_info = None

        self._tf_buf = tf2_ros.Buffer()
        self._tf_lis = tf2_ros.TransformListener(self._tf_buf, self)

        latched_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
        )
        obs_qos = QoSProfile(
            depth=5,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
        )

        self._segments_pub = self.create_publisher(
            LaneSegmentArray, '/lane_memory/segments', obs_qos)
        self._local_map_pub = self.create_publisher(
            OccupancyGrid, '/perception/lane_costmap_local', latched_qos)
        self._global_map_pub = self.create_publisher(
            OccupancyGrid, '/perception/road_costmap', latched_qos)
        self._speed_limit_pub = self.create_publisher(
            SpeedLimit, '/speed_limit', obs_qos)
        self._diag_pub = self.create_publisher(
            String, '/lane_memory/diag', obs_qos)
        self._cancel_goal_cli = self.create_client(
            CancelGoal, '/navigate_to_pose/_action/cancel_goal')
        self.create_service(Trigger, '/lane_memory/reset', self._reset_cb)
        self.add_on_set_parameters_callback(self._on_params)

        self.create_subscription(
            LaneSegmentArray, '/perception/lane_observations', self._obs_cb, obs_qos)
        self.create_subscription(
            OccupancyGrid, '/perception/visibility_mask', self._vis_cb, obs_qos)
        self.create_subscription(
            LaneInfluence, '/lane_memory/influence', self._inf_cb, obs_qos)

        self.create_timer(1.0 / local_rate, self._local_tick)
        self.create_timer(1.0 / global_rate, self._global_tick)

        self.get_logger().info(
            f'LaneMemoryNode started | policy={cfg.policy} | '
            f'fixed_decay={cfg.fixed_decay_sec}s | local={self._local_gw}x{self._local_gh}@{self._local_res}m'
        )

    def _reset_cb(self, _req, res):
        self._core.reset()
        self._vis_grid = None
        self._vis_info = None
        self._last_speed_pct = 100.0
        self._blind_stop_sent = False
        sl = SpeedLimit()
        sl.header.stamp = self.get_clock().now().to_msg()
        sl.percentage = True
        sl.speed_limit = 100.0
        self._speed_limit_pub.publish(sl)
        self._publish_segments(self.get_clock().now().to_msg())
        res.success = True
        res.message = 'lane_memory reset'
        return res

    def _on_params(self, params):
        for p in params:
            n, v = p.name, p.value
            if n == 'memory_policy':
                self._core.cfg.policy = str(v)
            elif n == 'max_segments':
                self._core.cfg.max_segments = int(v)
            elif n == 'enable_keep_nearby':
                self._core.cfg.enable_keep_nearby = bool(v)
            elif n == 'enable_clear_view_delete':
                self._core.cfg.enable_clear_view_delete = bool(v)
            elif n == 'enable_unseen_slowdown':
                self._enable_unseen_slowdown = bool(v)
        return SetParametersResult(successful=True)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds / 1e9

    def _lookup_odom_pose(self) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
        try:
            tf = self._tf_buf.lookup_transform(
                'odom', 'base_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            pos = (float(tf.transform.translation.x), float(tf.transform.translation.y))
            fwd = _quat_to_rot_2d(tf.transform.rotation)
            return pos, fwd
        except tf2_ros.TransformException:
            return None

    def _vis_cb(self, msg: OccupancyGrid):
        gw, gh = int(msg.info.width), int(msg.info.height)
        if gw <= 0 or gh <= 0 or len(msg.data) != gw * gh:
            return
        self._vis_grid = np.asarray(msg.data, dtype=np.int8).reshape((gh, gw))
        self._vis_info = msg.info

    def _is_visible(self, mx: float, my: float) -> bool:
        if self._vis_grid is None or self._vis_info is None:
            return False
        res = float(self._vis_info.resolution)
        ox = float(self._vis_info.origin.position.x)
        oy = float(self._vis_info.origin.position.y)
        col = int(math.floor((mx - ox) / res))
        row = int(math.floor((my - oy) / res))
        gh, gw = self._vis_grid.shape
        if 0 <= col < gw and 0 <= row < gh:
            return int(self._vis_grid[row, col]) >= 50
        return False

    def _inf_cb(self, msg: LaneInfluence):
        inf_now: Dict[int, float] = {}
        inf_fut: Dict[int, float] = {}
        for i, sid in enumerate(msg.segment_ids):
            rem = float(msg.influence_removed[i]) if i < len(msg.influence_removed) else 0.0
            add = float(msg.influence_added[i]) if i < len(msg.influence_added) else 0.0
            inf_now[int(sid)] = max(rem, add)
            if i < len(msg.influence_future):
                inf_fut[int(sid)] = float(msg.influence_future[i])
        self._core.update_influence(inf_now, inf_fut)

    def _obs_cb(self, msg: LaneSegmentArray):
        pose = self._lookup_odom_pose()
        if pose is not None:
            self._core.step_odometry(pose[0][0], pose[0][1])

        now_sec = self._now_sec()
        if now_sec <= 0.0:
            stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
            now_sec = stamp_ns / 1e9

        obs_list = [
            {
                'side': int(s.side),
                'source': int(s.source),
                'start': (float(s.start.x), float(s.start.y)),
                'end': (float(s.end.x), float(s.end.y)),
                'confidence': float(s.confidence),
            }
            for s in msg.segments
        ]
        self._core.update_observations(obs_list, now_sec, visibility_fn=self._is_visible)

    def _publish_segments(self, stamp_msg):
        arr = LaneSegmentArray()
        arr.header.stamp = stamp_msg
        arr.header.frame_id = 'odom'
        for s in self._core.segments:
            m = LaneSegment()
            m.id = int(s.id)
            m.side = int(s.side)
            m.source = int(s.source)
            m.start = Point(x=float(s.start[0]), y=float(s.start[1]), z=0.0)
            m.end = Point(x=float(s.end[0]), y=float(s.end[1]), z=0.0)
            m.confidence = float(s.confidence)
            m.existence_prob = float(s.existence_prob)
            m.log_odds = float(s.log_odds)
            m.sigma_m = float(s.sigma_m)
            m.distance_since_seen_m = float(s.distance_since_seen_m)
            m.last_seen = _sec_to_time_msg(s.last_seen_sec)
            m.influence_now = float(s.influence_now)
            m.influence_future = float(s.influence_future)
            m.keep_value = float(s.keep_value)
            arr.segments.append(m)
        self._segments_pub.publish(arr)

    def _local_tick(self):
        pose = self._lookup_odom_pose()
        if pose is not None:
            robot_pos, robot_fwd = pose
            self._core.step_odometry(robot_pos[0], robot_pos[1])
            half_m = 0.5 * self._local_size_m
            self._local_ox = math.floor((robot_pos[0] - half_m) / self._local_step_m) * self._local_step_m
            self._local_oy = math.floor((robot_pos[1] - half_m) / self._local_step_m) * self._local_step_m
        else:
            robot_pos, robot_fwd = None, None

        now_sec = self._now_sec()
        self._core.prune(now_sec)

        if self._enable_unseen_slowdown:
            pct, should_stop, _, _, blind_m = self._core.blind_status(now_sec, robot_pos)
            pct = round(max(20.0, float(pct)), 1)
            if abs(pct - self._last_speed_pct) >= 2.0 or (pct == 100.0 and self._last_speed_pct < 100.0):
                sl = SpeedLimit()
                sl.header.stamp = self.get_clock().now().to_msg()
                sl.percentage = True
                sl.speed_limit = float(pct)
                self._speed_limit_pub.publish(sl)
                self._last_speed_pct = pct
            if should_stop and not self._blind_stop_sent:
                self._blind_stop_sent = True
                self.get_logger().warn(
                    f'Blind travel ({blind_m:.2f}m) exceeded max_blind_stop_dist_m; canceling active goal.'
                )
                if self._cancel_goal_cli.service_is_ready():
                    self._cancel_goal_cli.call_async(CancelGoal.Request())
            elif not should_stop:
                self._blind_stop_sent = False

        stamp_msg = self.get_clock().now().to_msg()
        self._publish_segments(stamp_msg)
        diag_msg = String()
        diag_msg.data = (
            f'pre_kmax_max={self._core.max_pre_kmax_count}|'
            f'evictions={self._core.eviction_events}|'
            f'dfut_diff_max={self._core.max_dfut_vs_noinf_changed}|'
            f'dfut_diff_events={self._core.dfut_vs_noinf_events}'
        )
        self._diag_pub.publish(diag_msg)

        grid = np.full(self._local_gw * self._local_gh, -1, dtype=np.int8)
        for seg in self._core.segments:
            rasterize_segment(
                grid, self._local_ox, self._local_oy, self._local_res,
                self._local_gw, self._local_gh,
                seg.start[0], seg.start[1], seg.end[0], seg.end[1],
                value=100, thick_m=0.08,
            )

        if robot_pos is not None:
            clear_oriented_footprint(
                grid, self._local_ox, self._local_oy, self._local_res,
                self._local_gw, self._local_gh,
                robot_pos, robot_fwd,
                front_m=self._fp_front, rear_m=self._fp_rear, half_w_m=self._fp_half_w,
                use_oriented=self._use_oriented_clear,
            )

        msg = OccupancyGrid()
        msg.header.stamp = stamp_msg
        msg.header.frame_id = 'odom'
        msg.info.resolution = self._local_res
        msg.info.width = self._local_gw
        msg.info.height = self._local_gh
        msg.info.origin.position.x = self._local_ox
        msg.info.origin.position.y = self._local_oy
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', grid.tobytes())
        self._local_map_pub.publish(msg)

    def _global_tick(self):
        """Publish /perception/road_costmap (150x150m @ 0.10m, map frame, <= 2 Hz)."""
        try:
            tf_mo = self._tf_buf.lookup_transform(
                'map', 'odom', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            tx = float(tf_mo.transform.translation.x)
            ty = float(tf_mo.transform.translation.y)
            c_yaw, s_yaw = _quat_to_rot_2d(tf_mo.transform.rotation)
        except tf2_ros.TransformException:
            tx, ty, c_yaw, s_yaw = 0.0, 0.0, 1.0, 0.0

        def _odom_to_map(px: float, py: float) -> Tuple[float, float]:
            return (c_yaw * px - s_yaw * py + tx, s_yaw * px + c_yaw * py + ty)

        grid = np.full(self._grid_w * self._grid_h, -1, dtype=np.int8)
        for seg in self._core.segments:
            ax, ay = _odom_to_map(seg.start[0], seg.start[1])
            bx, by = _odom_to_map(seg.end[0], seg.end[1])
            rasterize_segment(
                grid, self._origin_x, self._origin_y, self._res,
                self._grid_w, self._grid_h,
                ax, ay, bx, by, value=100, thick_m=0.10,
            )

        try:
            rob_tf = self._tf_buf.lookup_transform(
                'map', 'base_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            r_pos = (float(rob_tf.transform.translation.x), float(rob_tf.transform.translation.y))
            r_fwd = _quat_to_rot_2d(rob_tf.transform.rotation)
            clear_oriented_footprint(
                grid, self._origin_x, self._origin_y, self._res,
                self._grid_w, self._grid_h,
                r_pos, r_fwd,
                front_m=self._fp_front, rear_m=self._fp_rear, half_w_m=self._fp_half_w,
                use_oriented=self._use_oriented_clear,
            )
        except tf2_ros.TransformException:
            pass

        msg = OccupancyGrid()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.info.resolution = self._res
        msg.info.width = self._grid_w
        msg.info.height = self._grid_h
        msg.info.origin.position.x = self._origin_x
        msg.info.origin.position.y = self._origin_y
        msg.info.origin.orientation.w = 1.0
        msg.data = array.array('b', grid.tobytes())
        self._global_map_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = LaneMemoryNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
