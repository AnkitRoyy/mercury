"""
lane_detection.py (v6 — Neural Semantic Lane Centering)
-------------------------------------------------------
Calculates /lane_center_error, /lane_visible, and /lane/both_visible
using Neural Semantic Road Segmentation.

ERROR SIGN CONVENTION  (error = img_cx − lane_cx)
  error > 0  →  lane centre is LEFT of camera centre
                robot drifted RIGHT → steer LEFT (angular.z > 0)
  error < 0  →  lane centre is RIGHT of camera centre
                robot drifted LEFT → steer RIGHT (angular.z < 0)
"""

import math, os
import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Bool
from cv_bridge import CvBridge
from ament_index_python.packages import get_package_share_directory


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
        self.show_debug      = pv('show_debug')
        self.show_window     = pv('show_window')
        self.ema_alpha       = float(pv('ema_alpha'))
        self.roi_top         = float(pv('roi_top_frac'))
        image_topic          = str(pv('image_topic'))

        # ── State ───────────────────────────────────────────────────────────
        self.bridge          = CvBridge()
        self._ema_error      = 0.0
        self._prev_visible   = False
        self._last_road_mask = None
        self._last_mask_time = 0.0

        # ── Neural Model Initialization (Standalone Fallback) ───────────────
        self._compiled_model = None
        self._ov_output = None
        self._init_neural_model()

        # ── ROS I/O ─────────────────────────────────────────────────────────
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST, depth=1)

        self.image_sub     = self.create_subscription(
            Image, image_topic, self.image_callback, sensor_qos)
        self.road_mask_sub = self.create_subscription(
            Image, '/perception/road_mask', self.road_mask_callback, sensor_qos)

        self.error_pub   = self.create_publisher(Float32, '/lane_center_error', 10)
        self.visible_pub = self.create_publisher(Bool,    '/lane_visible',      10)
        self.both_pub    = self.create_publisher(Bool,    '/lane/both_visible', 10)
        self.debug_pub   = self.create_publisher(Image,   '/lane_debug/image',  sensor_qos)

        self.get_logger().info('LaneDetectionNode v6 [Neural] initialized.')

    def _init_neural_model(self):
        """Loads OpenVINO model for standalone inference."""
        model_paths = []
        try:
            pkg_share = get_package_share_directory('perception')
            model_paths.append(os.path.join(pkg_share, 'models', 'road_segmentation.onnx'))
        except Exception:
            pass
        model_paths.append('/home/ario/leap/documents/ugv/mercury/src/perception/models/road_segmentation.onnx')

        chosen_path = None
        for p in model_paths:
            if os.path.exists(p):
                chosen_path = p
                break

        if not chosen_path:
            return

        try:
            import openvino as ov
            core = ov.Core()
            model = core.read_model(chosen_path)
            self._compiled_model = core.compile_model(model, 'CPU')
            self._ov_output = self._compiled_model.output(0)
        except Exception as e:
            self.get_logger().warn(f'LaneDetection OpenVINO init: {e}')

    def road_mask_callback(self, msg: Image):
        """Receives shared neural road mask from lane_costmap_node (zero compute overhead)."""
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
        roi_y = int(fh * self.roi_top)

        now_sec = self.get_clock().now().nanoseconds / 1e9
        road_mask = None

        # 1. Use shared neural mask from lane_costmap_node if fresh (< 0.5s)
        if self._last_road_mask is not None and (now_sec - self._last_mask_time) < 0.5:
            road_mask = self._last_road_mask
        elif self._compiled_model is not None:
            # 2. Standalone inference
            inp = cv2.resize(frame, (896, 512)).astype(np.float32)
            res = self._compiled_model([inp[np.newaxis, ...]])[self._ov_output][0]
            pred = np.argmax(res, axis=-1).astype(np.uint8)
            pred_orig = cv2.resize(pred, (fw, fh), interpolation=cv2.INTER_NEAREST)
            road_mask = ((pred_orig == 1) | (pred_orig == 3)).astype(np.uint8) * 255

        if road_mask is None:
            return

        # 3. Extract lane centerline in the lower ROI closest to the robot
        roi_mask = road_mask[roi_y:, :]
        roi_h = roi_mask.shape[0]

        # Scan bottom 30% of ROI for the closest road center
        scan_y0 = int(roi_h * 0.70)
        scan_y1 = roi_h - 1
        road_slice = roi_mask[scan_y0:scan_y1, :]

        cols = np.where(np.any(road_slice > 128, axis=0))[0]
        lane_visible = len(cols) >= 30
        both_visible = False
        raw_error = 0.0

        if lane_visible:
            left_col = cols[0]
            right_col = cols[-1]
            lane_cx = (left_col + right_col) / 2.0
            raw_error = float(img_cx - lane_cx)

            # Check if both boundaries are well-separated
            sep = right_col - left_col
            both_visible = sep > 150

            if not self._prev_visible:
                self._ema_error = raw_error
            else:
                self._ema_error = self.ema_alpha * raw_error + (1.0 - self.ema_alpha) * self._ema_error

            self._prev_visible = True
        else:
            self._prev_visible = False

        # 4. Publish ROS topics
        err_msg = Float32(data=float(self._ema_error))
        vis_msg = Bool(data=bool(lane_visible))
        both_msg = Bool(data=bool(both_visible))

        self.error_pub.publish(err_msg)
        self.visible_pub.publish(vis_msg)
        self.both_pub.publish(both_msg)

        # 5. Visual debug overlay
        if self.show_debug:
            dbg = frame.copy()
            # Green overlay for drivable corridor
            green = np.zeros_like(frame)
            green[road_mask > 0] = [0, 200, 0]
            dbg = cv2.addWeighted(dbg, 0.75, green, 0.35, 0)

            # Centerline & Heading lines
            cv2.line(dbg, (int(img_cx), roi_y), (int(img_cx), fh - 1), (0, 255, 0), 2) # Robot center

            if lane_visible:
                target_cx = int(img_cx - self._ema_error)
                cv2.line(dbg, (target_cx, roi_y), (target_cx, fh - 1), (0, 0, 255), 3) # Target center
                cv2.putText(dbg, f"ERR: {self._ema_error:+.1f}px", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            else:
                cv2.putText(dbg, "NO LANE DETECTED", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)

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