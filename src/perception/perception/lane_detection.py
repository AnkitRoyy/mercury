"""
lane_detection.py (v7 — Curved Ego-Lane & Low-Light Semantic Centering)
-------------------------------------------------------------------------
Calculates /lane_center_error, /lane_visible, and /lane/both_visible
using `perception.lane_tracker_core.NeuralLaneTracker` (consuming shared
`/perception/semantic_mask` from `lane_costmap_node`, or running standalone
OpenVINO/ONNX Runtime inference if unavailable).

ERROR SIGN CONVENTION  (error = img_cx - lane_cx)
  error > 0  -> lane centre is LEFT of camera centre
                robot drifted RIGHT -> steer LEFT (angular.z > 0)
  error < 0  -> lane centre is RIGHT of camera centre
                robot drifted LEFT -> steer RIGHT (angular.z < 0)
"""

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Bool
from cv_bridge import CvBridge

from perception.lane_tracker_core import (
    NeuralLaneTracker,
    TrackerConfig,
    load_segmentation_engine,
    resolve_model_path,
)


class LaneDetectionNode(Node):

    def __init__(self):
        super().__init__('lane_detection_node')

        # ── Parameters ─────────────────────────────────────────────────────
        self.declare_parameter('image_topic',         '/camera/image_raw')
        self.declare_parameter('show_debug',           False)
        self.declare_parameter('show_window',          False)
        self.declare_parameter('ema_alpha',            0.40)
        self.declare_parameter('roi_top_frac',         0.35)

        # Legacy parameters kept for launch compatibility
        self.declare_parameter('white_v_min',          170)
        self.declare_parameter('white_s_max',           60)
        self.declare_parameter('close_kw',               5)
        self.declare_parameter('close_kh',              25)
        self.declare_parameter('canny_low',             30.0)
        self.declare_parameter('canny_high',           100.0)
        self.declare_parameter('hough_threshold',       15)
        self.declare_parameter('hough_min_len',         20.0)
        self.declare_parameter('hough_max_gap',         40.0)
        self.declare_parameter('min_slope_abs',          0.2)
        self.declare_parameter('max_slope_abs',          4.0)
        self.declare_parameter('lane_half_width_px',   160.0)
        self.declare_parameter('min_lane_sep_px',      120.0)
        self.declare_parameter('min_cal_samples',        8)
        self.declare_parameter('cal_min_offset_px',     40.0)
        self.declare_parameter('cal_min_sep_px',        80.0)
        self.declare_parameter('cal_max_sep_px',       560.0)

        def pv(name): return self.get_parameter(name).value
        self.show_debug      = bool(pv('show_debug'))
        self.show_window     = bool(pv('show_window'))
        self.ema_alpha       = float(pv('ema_alpha'))
        self.roi_top         = float(pv('roi_top_frac'))
        image_topic          = str(pv('image_topic'))

        # ── State ───────────────────────────────────────────────────────────
        self.bridge              = CvBridge()
        self._ema_error          = 0.0
        self._prev_visible       = False
        self._last_road_mask     = None
        self._last_mask_time     = 0.0
        self._last_semantic_mask = None
        self._last_sem_time      = 0.0

        self._tracker = self._init_tracker()

        # ── ROS I/O ─────────────────────────────────────────────────────────
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)

        self.image_sub     = self.create_subscription(
            Image, image_topic, self.image_callback, sensor_qos)
        self.sem_mask_sub  = self.create_subscription(
            Image, '/perception/semantic_mask', self.semantic_mask_callback, sensor_qos)
        self.road_mask_sub = self.create_subscription(
            Image, '/perception/road_mask', self.road_mask_callback, sensor_qos)

        self.error_pub   = self.create_publisher(Float32, '/lane_center_error', 10)
        self.visible_pub = self.create_publisher(Bool,    '/lane_visible',      10)
        self.both_pub    = self.create_publisher(Bool,    '/lane/both_visible', 10)
        self.debug_pub   = self.create_publisher(Image,   '/lane_debug/image',  sensor_qos)

        self.get_logger().info('LaneDetectionNode v7 [Curved + LowLight] initialized.')

    def _init_tracker(self) -> NeuralLaneTracker:
        cfg = TrackerConfig(roi_top_frac=self.roi_top, ema_alpha=self.ema_alpha)
        model_path = resolve_model_path()
        if not model_path:
            return NeuralLaneTracker(cfg=cfg, is_video=True)
        try:
            compiled, out_layer, backend = load_segmentation_engine(model_path)
            self.get_logger().info(f'LaneDetection standalone engine: {backend}')
            return NeuralLaneTracker(compiled, out_layer, cfg=cfg, is_video=True)
        except Exception as e:
            self.get_logger().warn(f'LaneDetection neural engine init: {e}')
            return NeuralLaneTracker(cfg=cfg, is_video=True)

    def semantic_mask_callback(self, msg: Image):
        """Receives shared 4-class semantic mask from lane_costmap_node."""
        try:
            self._last_semantic_mask = self.bridge.imgmsg_to_cv2(msg, 'mono8')
            self._last_sem_time = self.get_clock().now().nanoseconds / 1e9
        except Exception:
            pass

    def road_mask_callback(self, msg: Image):
        """Receives shared binary road mask from lane_costmap_node (fallback)."""
        try:
            self._last_road_mask = self.bridge.imgmsg_to_cv2(msg, 'mono8')
            self._last_mask_time = self.get_clock().now().nanoseconds / 1e9
        except Exception:
            pass

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().warn(f'cv_bridge error: {e}')
            return

        fh, fw = frame.shape[:2]
        img_cx = fw / 2.0
        now_sec = self.get_clock().now().nanoseconds / 1e9

        pred_classes = None
        road_mask_only = None
        if self._last_semantic_mask is not None and (now_sec - self._last_sem_time) < 0.5:
            pred_classes = self._last_semantic_mask
        elif self._tracker.compiled is None and self._last_road_mask is not None and (now_sec - self._last_mask_time) < 0.5:
            road_mask_only = self._last_road_mask

        res = self._tracker.process_frame(frame, pred_classes=pred_classes, road_mask_only=road_mask_only)

        lane_visible = (res['mode'] != 'NO_ROAD' and res['carrot_px'] is not None)
        both_visible = bool(res['both_visible'])

        if lane_visible:
            raw_error = float(res['error_px'])
            if not self._prev_visible:
                self._ema_error = raw_error
            else:
                self._ema_error = self.ema_alpha * raw_error + (1.0 - self.ema_alpha) * self._ema_error
            self._prev_visible = True
        else:
            self._prev_visible = False

        self.error_pub.publish(Float32(data=float(self._ema_error)))
        self.visible_pub.publish(Bool(data=bool(lane_visible)))
        self.both_pub.publish(Bool(data=bool(both_visible)))

        if self.show_debug:
            dbg = res['enhanced'].copy()
            roi_y = res['roi_y']
            if lane_visible:
                green = np.zeros_like(dbg)
                green[res['corridor_mask'] > 0] = [0, 200, 0]
                dbg = cv2.addWeighted(dbg, 0.75, green, 0.35, 0)
                if len(res['pts_l']) >= 2:
                    cv2.polylines(dbg, [np.array(res['pts_l'], dtype=np.int32)], False, (255, 255, 0), 2)
                if len(res['pts_r']) >= 2:
                    cv2.polylines(dbg, [np.array(res['pts_r'], dtype=np.int32)], False, (255, 255, 0), 2)
                if len(res['pts_mid']) >= 2:
                    cv2.polylines(dbg, [np.array(res['pts_mid'], dtype=np.int32)], False, (0, 255, 255), 3)

            cv2.line(dbg, (int(img_cx), roi_y), (int(img_cx), fh - 1), (0, 255, 0), 2)
            if lane_visible:
                target_cx = int(img_cx - self._ema_error)
                cv2.line(dbg, (target_cx, roi_y), (target_cx, fh - 1), (0, 0, 255), 3)
                cv2.putText(dbg, f"{res['mode']} ERR: {self._ema_error:+.1f}px", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            else:
                cv2.putText(dbg, "NO LANE DETECTED", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)

            if self.show_window:
                try:
                    cv2.namedWindow("Mercury - Lane Detection", cv2.WINDOW_NORMAL)
                    cv2.imshow("Mercury - Lane Detection", dbg)
                    cv2.waitKey(1)
                except Exception:
                    pass

            try:
                dbg_msg = self.bridge.cv2_to_imgmsg(dbg, encoding='bgr8')
                dbg_msg.header = msg.header
                self.debug_pub.publish(dbg_msg)
            except Exception:
                pass


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetectionNode()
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
