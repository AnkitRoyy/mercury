#!/usr/bin/env python3
"""
imu_bias_filter_node.py
=======================
Removes the RealSense gyro bias before the IMU reaches robot_localization.

Raw D455 (BMI085) gyro readings are never exactly zero at rest: a constant
bias of a few mrad/s is normal. The EKFs take yaw rate only from the gyro,
so that bias gets integrated into a slow, endless spin of base_link even
while the robot is parked.

This node:
  * Treats the robot as stationary when /cmd_vel has been zero (or silent)
    for `stationary_delay` seconds.
  * While stationary, learns the gyro bias (per axis, exponential average)
    and publishes zero angular velocity with a tight covariance
    (zero-velocity update), so the EKF heading stays frozen.
  * While moving, publishes gyro - bias.
  * Until the first `min_calib_samples` stationary samples are collected,
    publishes zero angular velocity (keep the robot still for ~1 s at startup).

Subscribes:  /imu (sensor_msgs/Imu, raw), /cmd_vel (geometry_msgs/Twist)
Publishes:   /imu/filtered (sensor_msgs/Imu)
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from geometry_msgs.msg import Twist


class ImuBiasFilterNode(Node):

    def __init__(self):
        super().__init__('imu_bias_filter_node')

        self.declare_parameter('input_topic', '/imu')
        self.declare_parameter('output_topic', '/imu/filtered')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('stationary_delay', 0.7)     # s after last non-zero cmd
        self.declare_parameter('cmd_zero_eps', 1e-3)
        self.declare_parameter('bias_alpha', 0.005)         # EMA weight per sample
        self.declare_parameter('min_calib_samples', 200)    # ~1 s at 200 Hz
        self.declare_parameter('gyro_cov_moving', 0.0004)   # (0.02 rad/s)^2
        self.declare_parameter('gyro_cov_stationary', 1e-6)

        g = lambda n: self.get_parameter(n).value
        self.stationary_delay = g('stationary_delay')
        self.eps = g('cmd_zero_eps')
        self.alpha = g('bias_alpha')
        self.min_samples = g('min_calib_samples')
        self.cov_moving = g('gyro_cov_moving')
        self.cov_still = g('gyro_cov_stationary')

        self.bias = [0.0, 0.0, 0.0]
        self.n_samples = 0
        self._last_motion_cmd = None   # time of last non-zero /cmd_vel

        self._pub = self.create_publisher(Imu, g('output_topic'), qos_profile_sensor_data)
        self.create_subscription(Imu, g('input_topic'), self._imu_cb, qos_profile_sensor_data)
        self.create_subscription(Twist, g('cmd_vel_topic'), self._cmd_cb, 10)

        self.get_logger().info(
            f"IMU bias filter: {g('input_topic')} -> {g('output_topic')} "
            f"(keep robot still ~1 s for initial gyro calibration)")

    def _cmd_cb(self, msg: Twist):
        if abs(msg.linear.x) > self.eps or abs(msg.linear.y) > self.eps \
                or abs(msg.angular.z) > self.eps:
            self._last_motion_cmd = self.get_clock().now()

    def _is_stationary(self) -> bool:
        if self._last_motion_cmd is None:
            return True
        dt = (self.get_clock().now() - self._last_motion_cmd).nanoseconds * 1e-9
        return dt > self.stationary_delay

    def _imu_cb(self, msg: Imu):
        w = msg.angular_velocity
        raw = [w.x, w.y, w.z]
        stationary = self._is_stationary()

        if stationary:
            if self.n_samples < self.min_samples:
                # Plain running mean for the initial calibration.
                self.n_samples += 1
                k = 1.0 / self.n_samples
                if self.n_samples == self.min_samples:
                    self.get_logger().info(
                        'Gyro bias calibrated: [%.5f, %.5f, %.5f] rad/s' % tuple(
                            b + k * (r - b) for b, r in zip(self.bias, raw)))
            else:
                k = self.alpha
            self.bias = [b + k * (r - b) for b, r in zip(self.bias, raw)]

        out = Imu()
        out.header = msg.header
        out.orientation = msg.orientation
        out.orientation_covariance = msg.orientation_covariance
        out.linear_acceleration = msg.linear_acceleration
        out.linear_acceleration_covariance = msg.linear_acceleration_covariance

        if stationary or self.n_samples < self.min_samples:
            out.angular_velocity.x = 0.0
            out.angular_velocity.y = 0.0
            out.angular_velocity.z = 0.0
            cov = self.cov_still
        else:
            out.angular_velocity.x = raw[0] - self.bias[0]
            out.angular_velocity.y = raw[1] - self.bias[1]
            out.angular_velocity.z = raw[2] - self.bias[2]
            cov = self.cov_moving

        out.angular_velocity_covariance = [cov, 0.0, 0.0,
                                           0.0, cov, 0.0,
                                           0.0, 0.0, cov]
        self._pub.publish(out)


def main():
    rclpy.init()
    node = ImuBiasFilterNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
