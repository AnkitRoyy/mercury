#!/usr/bin/env python3
"""
cmd_safety_node.py
------------------
Post-MPPI command safety filter: inspects outgoing controller velocity commands
against remembered lane segments in odom using Ashwini's padded footprint and
P_cross, slowing or steering away only when risk exceeds threshold.
When enable_final_cmd_check:=false, passes /cmd_vel_raw -> /cmd_vel verbatim.
"""

import math
from typing import Dict, List, Optional, Tuple

from geometry_msgs.msg import Twist
from lane_memory_msgs.msg import LaneSegmentArray
import rclpy
import rclpy.duration
import rclpy.time
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
import tf2_ros

from lane_memory.memory_core import filter_safe_cmd


def _quat_to_yaw(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class CmdSafetyNode(Node):

    def __init__(self):
        super().__init__('cmd_safety_node')

        self.declare_parameter('enable_final_cmd_check', True)
        self.declare_parameter('cmd_risk_threshold', 0.45)
        self.declare_parameter('lookahead_sec', 0.8)
        self.declare_parameter('vx_min', 0.0)
        self.declare_parameter('vx_max', 0.12)
        self.declare_parameter('wz_max', 0.25)
        self.declare_parameter('footprint_front_m', 0.305)
        self.declare_parameter('footprint_rear_m', 0.340)
        self.declare_parameter('footprint_half_width_m', 0.330)
        self.declare_parameter('segments_topic', '/lane_memory/segments')
        self.declare_parameter('input_cmd_topic', '/cmd_vel_raw')
        self.declare_parameter('output_cmd_topic', '/cmd_vel')

        self._segments: List[Dict] = []
        self._tf_buf = tf2_ros.Buffer()
        self._tf_lis = tf2_ros.TransformListener(self._tf_buf, self)

        rel = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST)
        best = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST)

        seg_topic = str(self.get_parameter('segments_topic').value)
        in_topic = str(self.get_parameter('input_cmd_topic').value)
        out_topic = str(self.get_parameter('output_cmd_topic').value)

        self._cmd_pub = self.create_publisher(Twist, out_topic, rel)
        self.create_subscription(LaneSegmentArray, seg_topic, self._seg_cb, rel)
        self.create_subscription(Twist, in_topic, self._cmd_cb, best)

        self.get_logger().info(
            f'CmdSafetyNode ready | in={in_topic} -> out={out_topic} '
            f'| enabled={bool(self.get_parameter("enable_final_cmd_check").value)}'
        )

    def _seg_cb(self, msg: LaneSegmentArray):
        self._segments = [
            {
                'side': int(s.side),
                'start': (float(s.start.x), float(s.start.y)),
                'end': (float(s.end.x), float(s.end.y)),
                'prob': float(s.existence_prob),
                'sigma': float(s.sigma_m),
            }
            for s in msg.segments
        ]

    def _lookup_pose(self) -> Optional[Tuple[float, float, float]]:
        try:
            tf = self._tf_buf.lookup_transform(
                'odom', 'base_link', rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=0.05))
            return (
                float(tf.transform.translation.x),
                float(tf.transform.translation.y),
                _quat_to_yaw(tf.transform.rotation),
            )
        except tf2_ros.TransformException:
            return None

    def _cmd_cb(self, msg: Twist):
        enabled = bool(self.get_parameter('enable_final_cmd_check').value)
        if not enabled or not self._segments:
            self._cmd_pub.publish(msg)
            return

        pose = self._lookup_pose()
        if pose is None:
            self._cmd_pub.publish(msg)
            return

        rx, ry, ryaw = pose
        vx_safe, wz_safe, modified, _ = filter_safe_cmd(
            float(msg.linear.x),
            float(msg.angular.z),
            rx, ry, ryaw,
            self._segments,
            risk_threshold=float(self.get_parameter('cmd_risk_threshold').value),
            lookahead_sec=float(self.get_parameter('lookahead_sec').value),
            front_m=float(self.get_parameter('footprint_front_m').value),
            rear_m=float(self.get_parameter('footprint_rear_m').value),
            half_w_m=float(self.get_parameter('footprint_half_width_m').value),
            vx_min=float(self.get_parameter('vx_min').value),
            vx_max=float(self.get_parameter('vx_max').value),
            wz_max=float(self.get_parameter('wz_max').value),
        )
        out = Twist()
        out.linear.x = vx_safe if modified else float(msg.linear.x)
        out.angular.z = wz_safe if modified else float(msg.angular.z)
        self._cmd_pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = CmdSafetyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
