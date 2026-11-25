#!/usr/bin/env python3
"""
ROS 2 Perception Node: Visual Line Detector (OpenCV HSV + Sliding-Window Contour Tracker)

Responsibilities:
  1. Subscribes to the downward-tilted camera feed (/camera/image_raw).
  2. Segments the track line in HSV color space using configurable bounds
     (supports 'yellow', 'black', or 'custom' presets).
  3. Supports two tracking modes via the `tracking_mode` parameter:
       - "sliding_window" (default): Multi-strip bottom-up contour locking
         (#1 Nearest-Contour anti-confusion + #2 Intersection width rejection).
       - "global_moments": Legacy whole-ROI spatial moments baseline.
  4. Normalizes lateral offset error into [-1.0, +1.0]:
         e < 0  --> Line is to the LEFT of robot center
         e = 0  --> Line is centered
         e > 0  --> Line is to the RIGHT of robot center
  5. Publishes:
       - /line/error        (std_msgs/msg/Float32)
       - /line/detected     (std_msgs/msg/Bool)
       - /line/intersection (std_msgs/msg/Bool)
       - /line/debug_image  (sensor_msgs/msg/Image) with real-time HUD overlay
"""

import math
import time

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
        self.declare_parameter('min_line_pixels', 400.0)
        self.declare_parameter('publish_debug_image', True)

        # Feature #1 & #2: Sliding-Window Contour Locking & Intersection Rejection
        self.declare_parameter('tracking_mode', 'sliding_window')
        self.declare_parameter('num_slices', 5)
        self.declare_parameter('max_contour_jump_ratio', 0.35)
        self.declare_parameter('intersection_width_ratio', 1.85)
        self.declare_parameter('camera_height_m', 0.085)
        self.declare_parameter('camera_pitch_rad', 0.4887)
        self.declare_parameter('camera_hfov_rad', 1.0856)
        self.declare_parameter('line_width_m', 0.12)

        self.bridge = CvBridge()
        self.morph_kernel = np.ones((5, 5), np.uint8)

        # Temporal memory for nearest-contour locking across frames
        self.prev_cx = None
        self.prev_cx_time = 0.0

        camera_topic = self.get_parameter('camera_topic').get_parameter_value().string_value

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
        self.pub_intersection = self.create_publisher(Bool, '/line/intersection', 10)
        self.pub_debug = self.create_publisher(Image, '/line/debug_image', 10)

        self.get_logger().info(
            f'LineDetectorNode started. Subscribed to {camera_topic} | '
            f'Preset: {self.get_parameter("color_preset").value} | '
            f'Mode: {self.get_parameter("tracking_mode").value}'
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

        return np.array(low, dtype=np.uint8), np.array(high, dtype=np.uint8), preset

    def expected_line_width_px(self, y_row: float, img_w: int, img_h: int) -> float:
        """Estimate expected tape pixel width at image row y via pinhole camera geometry."""
        hfov = float(self.get_parameter('camera_hfov_rad').value)
        pitch = float(self.get_parameter('camera_pitch_rad').value)
        cam_z = float(self.get_parameter('camera_height_m').value)
        line_w = float(self.get_parameter('line_width_m').value)

        fx = (img_w / 2.0) / math.tan(hfov / 2.0)
        ray_angle = pitch + math.atan2(y_row - (img_h / 2.0), fx)
        ray_angle = max(0.08, min(1.45, ray_angle))
        return fx * (line_w / cam_z) * math.sin(ray_angle)

    def _extract_strip_candidates(self, strip_mask: np.ndarray, min_area: float):
        """Return list of (cx, cy_local, bbox_w, area) for valid contours in a strip."""
        contours, _ = cv2.findContours(strip_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            m = cv2.moments(cnt)
            if m['m00'] <= 1e-6:
                continue
            cx = float(m['m10'] / m['m00'])
            cy = float(m['m01'] / m['m00'])
            _, _, bw, _ = cv2.boundingRect(cnt)
            candidates.append((cx, cy, float(bw), float(area)))
        return candidates

    def _track_sliding_window(self, mask, roi_top, roi_bot, look_top, look_bot, min_pixels):
        """
        Feature #1 & #2: Bottom-up multi-strip contour tracking with width-spike rejection.
        Returns dict with centroids, intersection flag, debug slice info, and pixel area.
        """
        h, w = mask.shape
        center_x = w / 2.0
        now = time.monotonic()

        num_slices = max(2, int(self.get_parameter('num_slices').value))
        jump_limit = float(self.get_parameter('max_contour_jump_ratio').value) * w
        width_ratio = float(self.get_parameter('intersection_width_ratio').value)

        # Reset temporal anchor if previous detection is stale
        anchor_valid = (self.prev_cx is not None) and ((now - self.prev_cx_time) < 0.45)
        anchor_x = self.prev_cx if anchor_valid else center_x

        slice_h = max(4, (roi_bot - roi_top) // num_slices)
        min_slice_area = max(35.0, (min_pixels / num_slices) * 0.45)

        accepted = []       # (cx, cy, bw, area)
        slice_debug = []    # (cx, cy, bw, is_intersection)
        intersection_hits = 0
        full_bar_hit = False
        total_area = 0.0

        # Climb bottom-to-top so closest bumper strip anchors upper strips
        for s_idx in range(num_slices):
            y1 = roi_bot - s_idx * slice_h
            y0 = roi_top if s_idx == num_slices - 1 else max(roi_top, y1 - slice_h)
            if y1 <= y0:
                continue

            y_mid = 0.5 * (y0 + y1)
            candidates = self._extract_strip_candidates(mask[y0:y1, :], min_slice_area)
            if not candidates:
                continue

            total_area += sum(c[3] for c in candidates)
            w_exp = self.expected_line_width_px(y_mid, w, h)

            # Separate normal line strips from widened crossing blobs (upper-mid slices avoid curve false positives)
            normal_cands = []
            wide_cands = []
            check_inter = y_mid < 0.68 * h
            for cand in candidates:
                cx, cy_loc, bw, area = cand
                is_wide = check_inter and ((bw > width_ratio * w_exp) or (bw >= 0.90 * w))
                if is_wide:
                    wide_cands.append(cand)
                    if bw >= 0.90 * w:
                        full_bar_hit = True
                else:
                    normal_cands.append(cand)

            if wide_cands:
                intersection_hits += 1
                best_wide = min(wide_cands, key=lambda c: abs(c[0] - anchor_x))
                slice_debug.append((best_wide[0], y0 + best_wide[1], best_wide[2], True))

            if not normal_cands:
                continue

            # Pick contour closest to current anchor, enforcing jump limit when temporal lock is active
            best = min(normal_cands, key=lambda c: abs(c[0] - anchor_x))
            if anchor_valid and s_idx == 0 and abs(best[0] - anchor_x) > jump_limit:
                # Reject sudden jump to an entering parallel ghost lane if another strip catches up
                slice_debug.append((best[0], y0 + best[1], best[2], True))
                continue

            cx, cy_loc, bw, area = best
            cy_abs = y0 + cy_loc
            accepted.append((cx, cy_abs, bw, area))
            slice_debug.append((cx, cy_abs, bw, False))
            anchor_x = cx

        # Lookahead contour selection locked to upper primary anchor (filter wide blobs without locking early)
        cx_look = None
        cy_look = None
        look_cands = self._extract_strip_candidates(mask[look_top:look_bot, :], max(30.0, 0.25 * min_pixels))
        if look_cands:
            w_exp_look = self.expected_line_width_px(0.5 * (look_top + look_bot), w, h)
            non_wide_look = [c for c in look_cands if c[2] <= width_ratio * w_exp_look and c[2] < 0.90 * w]
            if non_wide_look:
                best_look = min(non_wide_look, key=lambda c: abs(c[0] - anchor_x))
                cx_look = best_look[0]
                cy_look = look_top + best_look[1]

        # Compute final tracked centroid
        is_intersection = full_bar_hit or (intersection_hits >= 2)
        cx_primary = None
        cy_primary = None

        if accepted:
            weight_sum = sum(c[3] for c in accepted)
            cx_primary = sum(c[0] * c[3] for c in accepted) / weight_sum
            cy_primary = sum(c[1] * c[3] for c in accepted) / weight_sum
            detected = True
        elif intersection_hits > 0 and anchor_valid:
            # All slices widened inside a dense crossing: keep previous heading/position cleanly
            cx_primary = self.prev_cx
            cy_primary = 0.5 * (roi_top + roi_bot)
            detected = True
        elif cx_look is not None and total_area >= (0.4 * min_pixels):
            cx_primary = cx_look
            cy_primary = cy_look
            detected = True
        else:
            detected = False

        if detected and cx_primary is not None:
            self.prev_cx = cx_primary
            self.prev_cx_time = now

        return {
            'detected': detected,
            'cx_primary': cx_primary,
            'cy_primary': cy_primary,
            'cx_look': cx_look,
            'cy_look': cy_look,
            'pixel_area': total_area,
            'intersection': is_intersection,
            'slice_debug': slice_debug,
        }

    def _track_global_moments(self, mask, roi_top, roi_bot, look_top, look_bot, min_pixels):
        """Legacy baseline: whole-ROI spatial moments."""
        primary_mask = mask[roi_top:roi_bot, :]
        lookahead_mask = mask[look_top:look_bot, :]
        moments = cv2.moments(primary_mask)
        pixel_area = moments['m00'] / 255.0

        cx_primary = None
        cy_primary = None
        cx_look = None
        cy_look = None
        detected = pixel_area >= min_pixels

        if detected:
            cx_primary = float(moments['m10'] / moments['m00'])
            cy_primary = float(roi_top + (moments['m01'] / moments['m00']))
            m_look = cv2.moments(lookahead_mask)
            if (m_look['m00'] / 255.0) >= (0.3 * min_pixels):
                cx_look = float(m_look['m10'] / m_look['m00'])
                cy_look = float(look_top + (m_look['m01'] / m_look['m00']))

        return {
            'detected': detected,
            'cx_primary': cx_primary,
            'cy_primary': cy_primary,
            'cx_look': cx_look,
            'cy_look': cy_look,
            'pixel_area': pixel_area,
            'intersection': False,
            'slice_debug': [],
        }

    def image_callback(self, msg: Image):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().error(f'CvBridge conversion failed: {exc}')
            return

        h, w, _ = frame.shape
        center_x = w / 2.0

        roi_top = int(np.clip(self.get_parameter('roi_top_ratio').value, 0.05, 0.90) * h)
        roi_bot = int(np.clip(self.get_parameter('roi_bottom_ratio').value, roi_top / h + 0.05, 1.0) * h)
        look_top = int(np.clip(self.get_parameter('lookahead_top_ratio').value, 0.0, roi_top / h) * h)
        look_bot = int(np.clip(self.get_parameter('lookahead_bottom_ratio').value, look_top / h + 0.02, 1.0) * h)
        min_pixels = float(self.get_parameter('min_line_pixels').value)
        mode = str(self.get_parameter('tracking_mode').value).strip().lower()

        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lower_hsv, upper_hsv, preset_name = self.get_active_hsv_bounds()

        mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)

        if mode == 'global_moments':
            result = self._track_global_moments(mask, roi_top, roi_bot, look_top, look_bot, min_pixels)
        else:
            result = self._track_sliding_window(mask, roi_top, roi_bot, look_top, look_bot, min_pixels)

        detected_msg = Bool()
        detected_msg.data = bool(result['detected'])
        inter_msg = Bool()
        inter_msg.data = bool(result['intersection'])
        error_msg = Float32()

        if result['detected'] and result['cx_primary'] is not None:
            err_primary = (result['cx_primary'] - center_x) / center_x
            if result['cx_look'] is not None and not result['intersection']:
                err_look = (result['cx_look'] - center_x) / center_x
                blended_error = 0.80 * err_primary + 0.20 * err_look
            else:
                # Ignore lookahead pull inside intersections so crossing branches don't steer early
                blended_error = err_primary
            error_msg.data = float(np.clip(blended_error, -1.0, 1.0))
            self.pub_detected.publish(detected_msg)
            self.pub_intersection.publish(inter_msg)
            self.pub_error.publish(error_msg)
        else:
            self.pub_detected.publish(detected_msg)
            self.pub_intersection.publish(inter_msg)

        if self.get_parameter('publish_debug_image').value:
            debug_frame = self.render_hud(
                frame=frame,
                mask=mask,
                roi_top=roi_top,
                roi_bot=roi_bot,
                look_top=look_top,
                look_bot=look_bot,
                detected=detected_msg.data,
                intersection=inter_msg.data,
                error=error_msg.data if detected_msg.data else 0.0,
                pixel_area=result['pixel_area'],
                cx_primary=result['cx_primary'],
                cy_primary=result['cy_primary'],
                cx_look=result['cx_look'],
                cy_look=result['cy_look'],
                slice_debug=result['slice_debug'],
                preset_name=preset_name,
                mode=mode,
            )
            try:
                debug_msg = self.bridge.cv2_to_imgmsg(debug_frame, encoding='bgr8')
                debug_msg.header = msg.header
                self.pub_debug.publish(debug_msg)
            except CvBridgeError as exc:
                self.get_logger().warn(f'Debug image publish error: {exc}')

    def render_hud(
        self, frame, mask, roi_top, roi_bot, look_top, look_bot,
        detected, intersection, error, pixel_area, cx_primary, cy_primary,
        cx_look, cy_look, slice_debug, preset_name, mode
    ):
        """Draw diagnostic overlays, ROI zones, slice locks, contours, and telemetry banner."""
        hud = frame.copy()
        h, w, _ = hud.shape
        mid_x = int(w // 2)

        contours, _ = cv2.findContours(
            mask[roi_top:roi_bot, :], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        for cnt in contours:
            cnt_shifted = cnt + np.array([[[0, roi_top]]])
            cv2.drawContours(hud, [cnt_shifted], -1, (0, 255, 80), 2)

        cv2.rectangle(hud, (0, look_top), (w - 1, look_bot), (255, 180, 0), 1)
        cv2.rectangle(hud, (0, roi_top), (w - 1, roi_bot), (0, 220, 255), 2)
        cv2.line(hud, (mid_x, look_top), (mid_x, h), (200, 200, 200), 1)

        # Draw per-slice anchor dots (cyan = locked active contour, orange = rejected wide crossing)
        for sx, sy, _, is_inter_slice in slice_debug:
            dot_color = (0, 140, 255) if is_inter_slice else (255, 255, 0)
            cv2.circle(hud, (int(sx), int(sy)), 4, dot_color, -1)

        if detected and cx_primary is not None and cy_primary is not None:
            pt_primary = (int(cx_primary), int(cy_primary))
            cv2.circle(hud, pt_primary, 8, (0, 0, 255), -1)
            cv2.circle(hud, pt_primary, 12, (255, 255, 255), 2)
            cv2.line(hud, (mid_x, h - 10), pt_primary, (0, 255, 255), 2)

            if cx_look is not None and cy_look is not None:
                pt_look = (int(cx_look), int(cy_look))
                cv2.circle(hud, pt_look, 6, (255, 160, 0), -1)
                cv2.line(hud, pt_primary, pt_look, (255, 160, 0), 2)

        cv2.rectangle(hud, (0, 0), (w, 58), (25, 25, 25), -1)
        if not detected:
            status_text = 'LINE LOST'
            status_color = (60, 60, 255)
        elif intersection:
            status_text = 'INTERSECTION LOCK'
            status_color = (0, 180, 255)
        else:
            status_text = 'TRACKING LINE'
            status_color = (60, 255, 60)

        cv2.putText(
            hud, f'STATUS: {status_text}', (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, status_color, 2
        )
        cv2.putText(
            hud,
            f'Err: {error:+.3f} | Area: {int(pixel_area)} px | {mode.upper()} ({preset_name.upper()})',
            (12, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1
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
