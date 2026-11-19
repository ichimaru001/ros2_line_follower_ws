#!/usr/bin/env python3
"""
Interactive OpenCV Trackbar Calibration Node for HSV Line Segmentation.

Usage:
  ros2 run line_follower_sim calibrate_hsv

Controls in OpenCV Window:
  - Adjust H_min, S_min, V_min, H_max, S_max, V_max sliders in real time.
  - Press 'y' to load Default Yellow Track preset.
  - Press 'b' to load Default Black Track preset.
  - Press 's' to print ready-to-copy YAML lines to the terminal.
  - Press 'q' or ESC to quit.
"""

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge, CvBridgeError


def _noop(_):
    pass


class HSVCalibratorNode(Node):
    WINDOW_NAME = 'HSV Trackbar Calibrator [s: print YAML | y: yellow | b: black | q: quit]'

    def __init__(self):
        super().__init__('calibrate_hsv')
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('roi_top_ratio', 0.40)
        self.declare_parameter('roi_bottom_ratio', 0.98)

        self.bridge = CvBridge()
        self.morph_kernel = np.ones((5, 5), np.uint8)

        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, 1100, 520)

        # Initialize sliders to Yellow Track defaults
        cv2.createTrackbar('H_min', self.WINDOW_NAME, 18, 179, _noop)
        cv2.createTrackbar('S_min', self.WINDOW_NAME, 90, 255, _noop)
        cv2.createTrackbar('V_min', self.WINDOW_NAME, 90, 255, _noop)
        cv2.createTrackbar('H_max', self.WINDOW_NAME, 38, 179, _noop)
        cv2.createTrackbar('S_max', self.WINDOW_NAME, 255, 255, _noop)
        cv2.createTrackbar('V_max', self.WINDOW_NAME, 255, 255, _noop)

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )
        topic = self.get_parameter('camera_topic').value
        self.create_subscription(Image, topic, self.image_callback, sensor_qos)

        self.get_logger().info(
            f'HSV Calibrator listening on {topic}. '
            'Use sliders and press "s" in the OpenCV window to print YAML values.'
        )

    def set_sliders(self, low, high):
        cv2.setTrackbarPos('H_min', self.WINDOW_NAME, low[0])
        cv2.setTrackbarPos('S_min', self.WINDOW_NAME, low[1])
        cv2.setTrackbarPos('V_min', self.WINDOW_NAME, low[2])
        cv2.setTrackbarPos('H_max', self.WINDOW_NAME, high[0])
        cv2.setTrackbarPos('S_max', self.WINDOW_NAME, high[1])
        cv2.setTrackbarPos('V_max', self.WINDOW_NAME, high[2])

    def get_sliders(self):
        low = [
            cv2.getTrackbarPos('H_min', self.WINDOW_NAME),
            cv2.getTrackbarPos('S_min', self.WINDOW_NAME),
            cv2.getTrackbarPos('V_min', self.WINDOW_NAME),
        ]
        high = [
            cv2.getTrackbarPos('H_max', self.WINDOW_NAME),
            cv2.getTrackbarPos('S_max', self.WINDOW_NAME),
            cv2.getTrackbarPos('V_max', self.WINDOW_NAME),
        ]
        return low, high

    def print_yaml_snippet(self, low, high):
        snippet = (
            '\n# --- Copy into config/params.yaml under node_line_detector ---\n'
            f'    hsv_lower: [{low[0]}, {low[1]}, {low[2]}]\n'
            f'    hsv_upper: [{high[0]}, {high[1]}, {high[2]}]\n'
            '# -------------------------------------------------------------'
        )
        self.get_logger().info(snippet)

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().error(f'CvBridge error: {exc}')
            return

        h, w, _ = frame.shape
        roi_top = int(self.get_parameter('roi_top_ratio').value * h)
        roi_bot = int(self.get_parameter('roi_bottom_ratio').value * h)

        low, high = self.get_sliders()
        lower_np = np.array(low, dtype=np.uint8)
        upper_np = np.array(high, dtype=np.uint8)

        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, lower_np, upper_np)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)

        roi_mask = mask[roi_top:roi_bot, :]
        moments = cv2.moments(roi_mask)
        area = moments['m00'] / 255.0

        left_view = frame.copy()
        cv2.rectangle(left_view, (0, roi_top), (w - 1, roi_bot), (0, 220, 255), 2)

        if area >= 200.0:
            cx = int(moments['m10'] / moments['m00'])
            cy = int(roi_top + (moments['m01'] / moments['m00']))
            cv2.circle(left_view, (cx, cy), 9, (0, 0, 255), -1)
            cv2.line(left_view, (w // 2, h), (cx, cy), (0, 255, 0), 2)

        mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        cv2.rectangle(mask_bgr, (0, roi_top), (w - 1, roi_bot), (0, 220, 255), 2)
        cv2.putText(
            mask_bgr,
            f'HSV Low: {low} | High: {high} | Area: {int(area)} px',
            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 100), 2
        )

        combined = np.hstack((left_view, mask_bgr))
        cv2.imshow(self.WINDOW_NAME, combined)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            self.print_yaml_snippet(low, high)
        elif key == ord('y'):
            self.set_sliders([18, 90, 90], [38, 255, 255])
            self.get_logger().info('Loaded Yellow Track HSV preset.')
        elif key == ord('b'):
            self.set_sliders([0, 0, 0], [180, 255, 65])
            self.get_logger().info('Loaded Black Track HSV preset.')
        elif key in (ord('q'), 27):
            self.print_yaml_snippet(low, high)
            rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)
    node = HSVCalibratorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
