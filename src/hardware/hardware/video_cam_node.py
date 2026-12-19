#!/usr/bin/env python3
"""
video_cam_node.py
=================
Publishes frames from a recorded video file onto /camera/image_raw so the full
real ROS 2 navigation and perception stack can be tested with a prerecorded feed.
"""

import math
import os
import time

import cv2
from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


class VideoCamNode(Node):

    def __init__(self):
        super().__init__('video_cam_node')

        self.declare_parameter('video_path', '')
        self.declare_parameter('fps', 0.0)
        self.declare_parameter('loop', True)
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('frame_id', 'camera_link')
        self.declare_parameter('topic', '/camera/image_raw')

        raw_path = str(self.get_parameter('video_path').value).strip()
        self._video_path = os.path.expanduser(raw_path)
        self._req_fps = float(self.get_parameter('fps').value)
        self._loop = bool(self.get_parameter('loop').value)
        self._width = int(self.get_parameter('width').value)
        self._height = int(self.get_parameter('height').value)
        self._frame_id = str(self.get_parameter('frame_id').value)
        topic = str(self.get_parameter('topic').value)

        if not self._video_path or not os.path.exists(self._video_path):
            raise FileNotFoundError(f'Video file not found: {self._video_path!r}')

        self._cap = cv2.VideoCapture(self._video_path)
        if not self._cap.isOpened():
            raise RuntimeError(f'Failed to open video file: {self._video_path}')

        src_fps = self._cap.get(cv2.CAP_PROP_FPS)
        if src_fps and not math.isnan(src_fps) and 1.0 <= src_fps <= 120.0:
            self._fallback_fps = float(src_fps)
        else:
            self._fallback_fps = 30.0

        self._bridge = CvBridge()
        self._finished = False
        self._next_frame = None
        self._next_pts_ms = 0.0
        self._prev_pts_ms = None
        self._play_t0 = None
        self._first_pts_ms = None

        # RELIABLE depth=1 works with both BEST_EFFORT perception nodes and RELIABLE RViz displays.
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self._pub = self.create_publisher(Image, topic, qos)

        if self._req_fps > 0.0:
            self._timer = self.create_timer(1.0 / self._req_fps, self._tick_fixed)
            mode_desc = f'{self._req_fps:.1f} FPS (fixed)'
        else:
            self._timer = self.create_timer(0.005, self._tick_pts_sync)
            mode_desc = f'1.0x PTS-synced (header={self._fallback_fps:.1f} FPS)'

        self.get_logger().info(
            f'VideoCamNode streaming {self._video_path} -> {topic} @ {mode_desc} '
            f'(resize={self._width}x{self._height}, loop={self._loop})'
        )

    def _read_next(self):
        """Read next frame and PTS (ms). Returns (frame, pts_ms, wrapped) or (None, 0.0, False)."""
        wrapped = False
        ok, frame = self._cap.read()
        if not ok:
            if self._loop:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                wrapped = ok
            if not ok:
                self._finished = True
                self.get_logger().info('Video playback reached end of file.')
                return None, 0.0, False

        pts_ms = float(self._cap.get(cv2.CAP_PROP_POS_MSEC))
        if wrapped or self._prev_pts_ms is None:
            if math.isnan(pts_ms) or pts_ms < 0.0:
                pts_ms = 0.0
        elif math.isnan(pts_ms) or pts_ms <= self._prev_pts_ms:
            pts_ms = self._prev_pts_ms + (1000.0 / self._fallback_fps)

        self._prev_pts_ms = pts_ms
        return frame, pts_ms, wrapped

    def _publish_frame(self, frame):
        if self._width > 0 and self._height > 0:
            fh, fw = frame.shape[:2]
            if fw != self._width or fh != self._height:
                frame = cv2.resize(frame, (self._width, self._height), interpolation=cv2.INTER_LINEAR)

        msg = self._bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        self._pub.publish(msg)

    def _tick_fixed(self):
        if self._finished:
            return
        frame, _, _ = self._read_next()
        if frame is not None:
            self._publish_frame(frame)

    def _tick_pts_sync(self):
        if self._finished:
            return

        if self._next_frame is None:
            frame, pts_ms, _ = self._read_next()
            if frame is None:
                return
            self._next_frame = frame
            self._next_pts_ms = pts_ms

        now = time.monotonic()
        if self._play_t0 is None:
            self._play_t0 = now
            self._first_pts_ms = self._next_pts_ms

        elapsed_ms = (now - self._play_t0) * 1000.0
        if elapsed_ms < (self._next_pts_ms - self._first_pts_ms):
            return

        # Pick the latest due frame without crossing a loop boundary.
        frame_to_pub = self._next_frame
        self._next_frame = None
        while True:
            nxt, pts_ms, wrapped = self._read_next()
            if nxt is None:
                break
            if wrapped:
                self._next_frame = nxt
                self._next_pts_ms = pts_ms
                self._play_t0 = None
                self._first_pts_ms = None
                break
            if (pts_ms - self._first_pts_ms) <= elapsed_ms:
                frame_to_pub = nxt
            else:
                self._next_frame = nxt
                self._next_pts_ms = pts_ms
                break

        self._publish_frame(frame_to_pub)

    def destroy_node(self):
        if hasattr(self, '_cap') and self._cap is not None:
            self._cap.release()
        super().destroy_node()


def main():
    rclpy.init()
    node = None
    try:
        node = VideoCamNode()
        rclpy.spin(node)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f'[video_cam_node] ERROR: {exc}', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
