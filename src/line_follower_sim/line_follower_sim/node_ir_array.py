#!/usr/bin/env python3
"""
ROS 2 Virtual Sensor Node: 8-Channel Downward IR Reflectance Array

Emulates the physical downward-facing photodiode/IR sensor bar mounted on the
custom robot chassis (and falls back seamlessly to the bottom strip of
/camera/image_raw when /ir_bar/image_raw is unavailable on Burger/Waffle Pi).

Publishes:
  - /ir_bar/channels    (std_msgs/msg/Float32MultiArray : 8 analog intensities [0..1])
  - /ir_bar/error       (std_msgs/msg/Float32           : weighted error [-1..+1], -left/+right)
  - /ir_bar/detected    (std_msgs/msg/Bool              : true if >=1 channel sees line)
  - /ir_bar/markers     (visualization_msgs/MarkerArray : 8 virtual LED spheres for RViz2)
  - /ir_bar/debug_image (sensor_msgs/msg/Image          : 8-LED bargraph HUD)
"""

import math
import time

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rcl_interfaces.msg import SetParametersResult
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import Point
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, ColorRGBA, Float32, Float32MultiArray
from visualization_msgs.msg import Marker, MarkerArray


def compute_ir_centroid_error(scores: list, thresh: float = 0.52) -> tuple:
    """Compute discrete IR array activation status and normalized centroid error [-1..+1]."""
    n_ch = len(scores)
    if n_ch == 0:
        return False, 0.0
    weights = np.linspace(-1.0, 1.0, n_ch)
    active_vals = [max(0.0, float(s) - 0.15) if float(s) >= thresh else 0.0 for s in scores]
    total_act = sum(active_vals)
    if total_act <= 1e-4:
        return False, 0.0
    err = float(sum(w_i * a_i for w_i, a_i in zip(weights, active_vals)) / total_act)
    return True, float(np.clip(err, -1.0, 1.0))


class VirtualIRArrayNode(Node):
    def __init__(self):
        super().__init__('node_ir_array')

        self.declare_parameter('ir_image_topic', '/ir_bar/image_raw')
        self.declare_parameter('fallback_camera_topic', '/camera/image_raw')
        self.declare_parameter('color_preset', 'yellow')
        self.declare_parameter('hsv_lower', [18, 90, 90])
        self.declare_parameter('hsv_upper', [38, 255, 255])
        self.declare_parameter('black_hsv_lower', [0, 0, 0])
        self.declare_parameter('black_hsv_upper', [180, 255, 95])

        self.declare_parameter('num_channels', 8)
        self.declare_parameter('sensor_span_m', 0.160)
        self.declare_parameter('ir_x_m', 0.125)
        self.declare_parameter('ir_z_m', 0.018)
        self.declare_parameter('ir_height_m', 0.060)
        self.declare_parameter('ir_hfov_rad', 2.05)
        self.declare_parameter('channel_thresh', 0.52)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('enable_rviz_markers', True)

        self.bridge = CvBridge()
        self.last_dedicated_ir_time = None
        self.last_error = 0.0

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        ir_topic = str(self.get_parameter('ir_image_topic').value)
        cam_topic = str(self.get_parameter('fallback_camera_topic').value)

        self.create_subscription(Image, ir_topic, self.dedicated_ir_callback, sensor_qos)
        self.create_subscription(Image, cam_topic, self.fallback_cam_callback, sensor_qos)

        self.pub_channels = self.create_publisher(Float32MultiArray, '/ir_bar/channels', 10)
        self.pub_error = self.create_publisher(Float32, '/ir_bar/error', 10)
        self.pub_detected = self.create_publisher(Bool, '/ir_bar/detected', 10)
        self.pub_markers = self.create_publisher(MarkerArray, '/ir_bar/markers', 10)
        self.pub_debug = self.create_publisher(Image, '/ir_bar/debug_image', 10)
        self.add_on_set_parameters_callback(self._on_params_changed)

        self.get_logger().info(
            f'VirtualIRArrayNode started (Channels={self.get_parameter("num_channels").value} | '
            f'Preset={self.get_parameter("color_preset").value} | Topics: {ir_topic}, fallback {cam_topic})'
        )

    def _on_params_changed(self, params):
        for p in params:
            if p.name == 'color_preset':
                val = str(p.value).strip().lower()
                if val not in ('yellow', 'black', 'custom'):
                    return SetParametersResult(successful=False, reason=f'Unsupported color_preset: {val}')
            elif p.name == 'num_channels' and int(p.value) < 3:
                return SetParametersResult(successful=False, reason='num_channels must be >= 3')
            elif p.name == 'channel_thresh' and not (0.05 <= float(p.value) <= 0.95):
                return SetParametersResult(successful=False, reason='channel_thresh must be in [0.05, 0.95]')
            elif p.name == 'sensor_span_m' and float(p.value) <= 0.02:
                return SetParametersResult(successful=False, reason='sensor_span_m must be > 0.02')
        return SetParametersResult(successful=True)

    def dedicated_ir_callback(self, msg: Image):
        self.last_dedicated_ir_time = time.monotonic()
        self._process_image(msg, is_dedicated=True)

    def fallback_cam_callback(self, msg: Image):
        now = time.monotonic()
        if self.last_dedicated_ir_time is not None and (now - self.last_dedicated_ir_time) < 1.0:
            return
        self._process_image(msg, is_dedicated=False)

    def _compute_channel_scores(self, strip_bgr: np.ndarray, is_dedicated: bool):
        h, w = strip_bgr.shape[:2]
        n_ch = max(3, int(self.get_parameter('num_channels').value))
        span_m = float(self.get_parameter('sensor_span_m').value)
        preset = str(self.get_parameter('color_preset').value).strip().lower()

        if is_dedicated:
            cam_h = max(0.01, float(self.get_parameter('ir_height_m').value))
            hfov = float(self.get_parameter('ir_hfov_rad').value)
            ground_w = 2.0 * cam_h * math.tan(hfov / 2.0)
            span_ratio = min(0.95, span_m / max(1e-3, ground_w))
        else:
            # Approximate near-field lateral span on fallback forward camera
            span_ratio = 0.42

        hsv = cv2.cvtColor(strip_bgr, cv2.COLOR_BGR2HSV)
        half_px = max(3, int(0.04 * w))
        ys = np.linspace(-0.5 * span_ratio, 0.5 * span_ratio, n_ch)
        cols = [int(np.clip((0.5 + r) * w, half_px, w - 1 - half_px)) for r in ys]

        scores = []
        boxes = []
        y0 = max(0, int(0.25 * h))
        y1 = min(h, int(0.75 * h)) if is_dedicated else h

        if preset == 'black':
            black_v_max = float(self.get_parameter('black_hsv_upper').value[2])
            for c in cols:
                patch_hsv = hsv[y0:y1, c - half_px:c + half_px + 1]
                mean_v = float(np.mean(patch_hsv[:, :, 2]))
                mean_s = float(np.mean(patch_hsv[:, :, 1]))
                # Simulates raw photodiode reflectance drop on dark tape vs bright white arena
                dark_score = max(0.0, min(1.0, (190.0 - mean_v) / max(30.0, 190.0 - 0.5 * black_v_max)))
                if mean_s > 95.0:
                    dark_score *= 0.25
                scores.append(dark_score)
                boxes.append((c - half_px, y0, c + half_px + 1, y1))
        else:
            low = np.array(self.get_parameter('hsv_lower').value, dtype=np.uint8)
            high = np.array(self.get_parameter('hsv_upper').value, dtype=np.uint8)
            line_mask = cv2.inRange(hsv, low, high)
            for c in cols:
                patch = line_mask[y0:y1, c - half_px:c + half_px + 1]
                frac = float(np.count_nonzero(patch)) / max(1.0, float(patch.size))
                scores.append(frac)
                boxes.append((c - half_px, y0, c + half_px + 1, y1))

        return scores, boxes, preset

    def _process_image(self, msg: Image, is_dedicated: bool):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except CvBridgeError as exc:
            self.get_logger().error(f'IR array CvBridge failed: {exc}')
            return

        h, _ = frame.shape[:2]
        if is_dedicated:
            strip = frame
        else:
            y_start = int(0.84 * h)
            y_end = int(0.96 * h)
            strip = frame[y_start:y_end, :]

        scores, boxes, preset = self._compute_channel_scores(strip, is_dedicated=is_dedicated)
        thresh = float(self.get_parameter('channel_thresh').value)
        detected, err = compute_ir_centroid_error(scores, thresh=thresh)
        if detected:
            self.last_error = err
        else:
            err = float(self.last_error)

        ch_msg = Float32MultiArray()
        ch_msg.data = [float(s) for s in scores]
        self.pub_channels.publish(ch_msg)

        det_msg = Bool()
        det_msg.data = bool(detected)
        self.pub_detected.publish(det_msg)

        if detected:
            err_msg = Float32()
            err_msg.data = err
            self.pub_error.publish(err_msg)

        if bool(self.get_parameter('enable_rviz_markers').value):
            self._publish_rviz_leds(scores, thresh)

        if bool(self.get_parameter('publish_debug_image').value):
            self._publish_debug_hud(strip, scores, boxes, thresh, detected, err, preset, is_dedicated, msg.header)

    def _publish_rviz_leds(self, scores, thresh):
        n_ch = len(scores)
        span_m = float(self.get_parameter('sensor_span_m').value)
        ir_x = float(self.get_parameter('ir_x_m').value)
        ir_z = float(self.get_parameter('ir_z_m').value)

        ys = np.linspace(+0.5 * span_m, -0.5 * span_m, n_ch)
        arr = MarkerArray()
        m = Marker()
        m.header.frame_id = 'base_footprint'
        m.ns = 'ir_sensor_bar'
        m.id = 0
        m.type = Marker.SPHERE_LIST
        m.action = Marker.ADD
        m.scale.x = 0.011
        m.scale.y = 0.011
        m.scale.z = 0.011
        for y_ch, s in zip(ys, scores):
            m.points.append(Point(x=float(ir_x), y=float(y_ch), z=float(ir_z)))
            if s >= thresh:
                m.colors.append(ColorRGBA(r=1.0, g=0.15, b=0.15, a=0.95))
            else:
                m.colors.append(ColorRGBA(r=0.20, g=0.25, b=0.22, a=0.70))
        arr.markers.append(m)
        self.pub_markers.publish(arr)

    def _publish_debug_hud(self, strip, scores, boxes, thresh, detected, err, preset, is_dedicated, header):
        vis_strip = cv2.resize(strip, (400, 96), interpolation=cv2.INTER_NEAREST)
        canvas = np.zeros((170, 400, 3), dtype=np.uint8)
        canvas[:96, :] = vis_strip
        canvas[96:, :] = (24, 24, 28)

        sw = strip.shape[1]
        n_ch = len(scores)
        for idx, (s, (x0, _, x1, _)) in enumerate(zip(scores, boxes)):
            ux0 = int(x0 * 400.0 / max(1, sw))
            ux1 = int(x1 * 400.0 / max(1, sw))
            cx = (ux0 + ux1) // 2
            active = s >= thresh
            col = (40, 60, 255) if active else (90, 95, 100)
            cv2.rectangle(canvas, (ux0, 18), (ux1, 78), col, 2)
            cv2.circle(canvas, (cx, 120), 9, (50, 240, 70) if active else (55, 55, 65), -1)
            cv2.circle(canvas, (cx, 120), 9, (220, 220, 220), 1)
            cv2.putText(canvas, f'{idx}', (cx - 4, 146), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (190, 190, 190), 1)

        src = 'BAR_CAM' if is_dedicated else 'FALLBACK'
        st = f'IR ERR:{err:+.2f}' if detected else 'IR LOST'
        cv2.putText(
            canvas,
            f'8-CH IR ARRAY ({preset.upper()}|{src}) | {st}',
            (8, 163), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1,
        )
        try:
            dbg = self.bridge.cv2_to_imgmsg(canvas, encoding='bgr8')
            dbg.header = header
            self.pub_debug.publish(dbg)
        except CvBridgeError:
            pass


def main(args=None):
    rclpy.init(args=args)
    node = VirtualIRArrayNode()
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
