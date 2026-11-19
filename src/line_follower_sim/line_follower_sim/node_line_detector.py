#!/usr/bin/env python3
"""
ROS 2 Perception Node: Visual Line Detector (OpenCV HSV + Spatial Moments)

Responsibilities:
  1. Subscribes to the downward-tilted camera feed (/camera/image_raw).
  2. Segments the track line in HSV color space using configurable bounds
     (supports 'yellow', 'black', or 'custom' presets).
  3. Extracts a Primary Tracking ROI (lower frame) and a Far Lookahead ROI
     (mid frame) to compute the line centroid via 1st-order spatial moments:
         cx = M10 / M00,  cy = M01 / M00
  4. Normalizes lateral offset error into [-1.0, +1.0]:
         e < 0  --> Line is to the LEFT of robot center
         e = 0  --> Line is centered
         e > 0  --> Line is to the RIGHT of robot center
  5. Publishes:
       - /line/error       (std_msgs/msg/Float32)
       - /line/detected    (std_msgs/msg/Bool)
       - /line/debug_image (sensor_msgs/msg/Image) with real-time HUD overlay
"""

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32
from cv_bridge import CvBridge, CvBridgeError


class LineDetectorNode(Node):
    def __init__(self):
        super().__init__('node_line_detector')

        # Declare runtime-configurable ROS 2 parameters
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('color_preset', 'yellow')
        self.declare_parameter('hsv_lower', [18, 90, 90])
        self.declare_parameter('hsv_upper', [38, 255, 255])
        self.declare_parameter('black_hsv_lower', [0, 0, 0])
        self.declare_parameter('black_hsv_upper', [180, 255, 65])
        self.declare_parameter('roi_top_ratio', 0.40)
        self.declare_parameter('roi_bottom_ratio', 0.98)
        self.declare_parameter('lookahead_top_ratio', 0.18)
        self.declare_parameter('lookahead_bottom_ratio', 0.40)
        self.declare_parameter('min_line_pixels', 450.0)
        self.declare_parameter('publish_debug_image', True)

        self.bridge = CvBridge()
        self.morph_kernel = np.ones((5, 5), np.uint8)

        camera_topic = self.get_parameter('camera_topic').get_parameter_value().string_value

        # Compatible QoS profile (Best Effort accepts both Reliable and Best Effort publishers)
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        self.sub_image = self.create_subscription(
            Image,
            camera_topic,
            self.image_callback,
            sensor_qos
        )

        self.pub_error = self.create_publisher(Float32, '/line/error', 10)
        self.pub_detected = self.create_publisher(Bool, '/line/detected', 10)
        self.pub_debug = self.create_publisher(Image, '/line/debug_image', 10)

        self.get_logger().info(
            f'LineDetectorNode started. Subscribed to {camera_topic} | '
            f'Preset: {self.get_parameter("color_preset").value}'
        )

    def get_active_hsv_bounds(self):
        """Return (lower_np, upper_np, preset_name) based on current parameters."""
        preset = str(self.get_parameter('color_preset').value).strip().lower()
        if preset == 'black':
            low = self.get_parameter('black_hsv_lower').value
            high = self.get_parameter('black_hsv_upper').value
        else:
            low = self.get_parameter('hsv_lower').value
            high = self.get_parameter('hsv_upper').value

        lower_np = np.array(low, dtype=np.uint8)
        upper_np = np.array(high, dtype=np.uint8)
        return lower_np, upper_np, preset

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().error(f'CvBridge conversion failed: {exc}')
            return

        h, w, _ = frame.shape
        center_x = w / 2.0

        # Read ROI parameters
        roi_top = int(np.clip(self.get_parameter('roi_top_ratio').value, 0.05, 0.90) * h)
        roi_bot = int(np.clip(self.get_parameter('roi_bottom_ratio').value, roi_top / h + 0.05, 1.0) * h)
        look_top = int(np.clip(self.get_parameter('lookahead_top_ratio').value, 0.0, roi_top / h) * h)
        look_bot = int(np.clip(self.get_parameter('lookahead_bottom_ratio').value, look_top / h + 0.02, 1.0) * h)
        min_pixels = float(self.get_parameter('min_line_pixels').value)

        # 1. Pre-filter and convert to HSV color space
        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lower_hsv, upper_hsv, preset_name = self.get_active_hsv_bounds()

        # 2. Threshold and clean morphological noise
        mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)

        # 3. Extract Primary Tracking ROI and Lookahead ROI
        primary_mask = mask[roi_top:roi_bot, :]
        lookahead_mask = mask[look_top:look_bot, :]

        moments = cv2.moments(primary_mask)
        pixel_area = moments['m00'] / 255.0

        detected_msg = Bool()
        error_msg = Float32()

        cx_primary = None
        cy_primary = None
        cx_look = None
        cy_look = None

        if pixel_area >= min_pixels:
            cx_primary = float(moments['m10'] / moments['m00'])
            cy_primary = float(roi_top + (moments['m01'] / moments['m00']))
            err_primary = (cx_primary - center_x) / center_x

            # Optional lookahead blending for earlier curve anticipation
            m_look = cv2.moments(lookahead_mask)
            if (m_look['m00'] / 255.0) >= (0.3 * min_pixels):
                cx_look = float(m_look['m10'] / m_look['m00'])
                cy_look = float(look_top + (m_look['m01'] / m_look['m00']))
                err_look = (cx_look - center_x) / center_x
                blended_error = 0.80 * err_primary + 0.20 * err_look
            else:
                blended_error = err_primary

            detected_msg.data = True
            error_msg.data = float(np.clip(blended_error, -1.0, 1.0))
            self.pub_detected.publish(detected_msg)
            self.pub_error.publish(error_msg)
        else:
            detected_msg.data = False
            self.pub_detected.publish(detected_msg)

        # 4. Render & Publish Debug HUD Image for RViz2
        if self.get_parameter('publish_debug_image').value:
            debug_frame = self.render_hud(
                frame=frame,
                mask=mask,
                roi_top=roi_top,
                roi_bot=roi_bot,
                look_top=look_top,
                look_bot=look_bot,
                detected=detected_msg.data,
                error=error_msg.data if detected_msg.data else 0.0,
                pixel_area=pixel_area,
                cx_primary=cx_primary,
                cy_primary=cy_primary,
                cx_look=cx_look,
                cy_look=cy_look,
                preset_name=preset_name
            )
            try:
                debug_msg = self.bridge.cv2_to_imgmsg(debug_frame, encoding='bgr8')
                debug_msg.header = msg.header
                self.pub_debug.publish(debug_msg)
            except CvBridgeError as exc:
                self.get_logger().warn(f'Debug image publish error: {exc}')

    def render_hud(
        self, frame, mask, roi_top, roi_bot, look_top, look_bot,
        detected, error, pixel_area, cx_primary, cy_primary,
        cx_look, cy_look, preset_name
    ):
        """Draw diagnostic overlays, ROI zones, contours, and telemetry banner."""
        hud = frame.copy()
        h, w, _ = hud.shape
        mid_x = int(w // 2)

        # Highlight detected mask pixels inside primary ROI with green tint
        contours, _ = cv2.findContours(
            mask[roi_top:roi_bot, :], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            cnt_shifted = cnt + np.array([[[0, roi_top]]])
            cv2.drawContours(hud, [cnt_shifted], -1, (0, 255, 80), 2)

        # Draw ROI boundaries and vertical optical axis
        cv2.rectangle(hud, (0, look_top), (w - 1, look_bot), (255, 180, 0), 1)
        cv2.rectangle(hud, (0, roi_top), (w - 1, roi_bot), (0, 220, 255), 2)
        cv2.line(hud, (mid_x, look_top), (mid_x, h), (200, 200, 200), 1)

        # Draw centroids and steering vector
        if detected and cx_primary is not None and cy_primary is not None:
            pt_primary = (int(cx_primary), int(cy_primary))
            cv2.circle(hud, pt_primary, 8, (0, 0, 255), -1)
            cv2.circle(hud, pt_primary, 12, (255, 255, 255), 2)
            cv2.line(hud, (mid_x, h - 10), pt_primary, (0, 255, 255), 2)

            if cx_look is not None and cy_look is not None:
                pt_look = (int(cx_look), int(cy_look))
                cv2.circle(hud, pt_look, 6, (255, 160, 0), -1)
                cv2.line(hud, pt_primary, pt_look, (255, 160, 0), 2)

        # Top telemetry status bar
        cv2.rectangle(hud, (0, 0), (w, 58), (25, 25, 25), -1)
        status_text = 'TRACKING LINE' if detected else 'LINE LOST (SEARCH)'
        status_color = (60, 255, 60) if detected else (60, 60, 255)

        cv2.putText(
            hud, f'STATUS: {status_text}', (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2
        )
        cv2.putText(
            hud,
            f'Error: {error:+.3f} | Area: {int(pixel_area)} px | Mode: {preset_name.upper()}',
            (12, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1
        )
        return hud


def main(args=None):
    rclpy.init(args=args)
    node = LineDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
