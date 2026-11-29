#!/usr/bin/env python3
"""
ROS 2 Perception Node: Visual Line Detector (OpenCV HSV + Bird's-Eye View IPM + Sliding-Window Tracker)

Responsibilities:
  1. Subscribes to the downward-tilted camera feed (/camera/image_raw).
  2. Segments the track line in HSV color space ('yellow', 'black', or 'custom').
  3. Supports Bird's-Eye View Homography (Inverse Perspective Mapping, `ipm_enabled: true`)
     plus two camera-space modes (`sliding_window`, `global_moments`).
  4. Extracts metric lateral error (y_cte in m), line heading (psi in rad), and a
     metric lookahead point (L_x, L_y in m) for Stanley / Pure Pursuit control, while
     preserving normalized [-1, +1] /line/error for PID and benchmarking.
  5. Publishes:
       - /line/error           (std_msgs/msg/Float32)
       - /line/pose_error      (geometry_msgs/msg/Vector3: x=y_cte_m, y=psi_rad, z=L_x_m)
       - /line/lookahead_point (geometry_msgs/msg/Point: x=L_x_m, y=L_y_m, z=valid_flag)
       - /line/detected        (std_msgs/msg/Bool)
       - /line/intersection    (std_msgs/msg/Bool)
       - /line/debug_image     (sensor_msgs/msg/Image) with Bird's-Eye View PIP HUD
"""

from collections import deque
import math
import time

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rcl_interfaces.msg import SetParametersResult
from geometry_msgs.msg import Point, Vector3
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, ColorRGBA, Float32, Float32MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray
from cv_bridge import CvBridge, CvBridgeError


def segment_black_shadow_invariant(
    blurred: np.ndarray,
    hsv: np.ndarray,
    max_sat: int = 85,
    abs_v_max: int = 150,
    bh_thresh: int = 22,
    rel_ratio: float = 0.68,
) -> np.ndarray:
    """
    Segment black tape on bright white floors robustly across cast shadows and glare.
    Combines morphological Black-Hat stripe contrast (immune to step shadow edges) with
    local-luminance ratio and low-saturation filtering.
    """
    h, w = blurred.shape[:2]
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    sw, sh = max(24, w // 8), max(18, h // 8)
    gray_small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

    bh_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 17))
    bh_small = cv2.morphologyEx(gray_small, cv2.MORPH_BLACKHAT, bh_kernel)
    bh_full = cv2.resize(bh_small, (w, h), interpolation=cv2.INTER_LINEAR)

    bg_small = cv2.GaussianBlur(gray_small, (25, 25), 0)
    bg_full = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    sat_ok = hsv[:, :, 1] <= int(max_sat)
    v_ok = hsv[:, :, 2] <= int(abs_v_max)
    rel_dark = gray.astype(np.float32) <= (float(rel_ratio) * np.maximum(bg_full.astype(np.float32), 1.0))
    adaptive_hit = (bh_full >= int(bh_thresh)) & rel_dark & sat_ok & v_ok
    pitch_black = (hsv[:, :, 2] <= 35) & sat_ok
    return np.where(adaptive_hit | pitch_black, 255, 0).astype(np.uint8)


class LineDetectorNode(Node):
    def __init__(self):
        super().__init__('node_line_detector')

        # Camera & Color Parameters
        self.declare_parameter('camera_topic', '/camera/image_raw')
        self.declare_parameter('color_preset', 'yellow')
        self.declare_parameter('hsv_lower', [18, 90, 90])
        self.declare_parameter('hsv_upper', [38, 255, 255])
        self.declare_parameter('black_hsv_lower', [0, 0, 0])
        self.declare_parameter('black_hsv_upper', [180, 255, 65])
        self.declare_parameter('black_shadow_invariant', True)
        self.declare_parameter('black_max_sat', 85)
        self.declare_parameter('black_abs_v_max', 150)
        self.declare_parameter('black_blackhat_thresh', 22)
        self.declare_parameter('black_rel_dark_ratio', 0.68)

        self.declare_parameter('roi_top_ratio', 0.40)
        self.declare_parameter('roi_bottom_ratio', 0.98)
        self.declare_parameter('lookahead_top_ratio', 0.18)
        self.declare_parameter('lookahead_bottom_ratio', 0.40)
        self.declare_parameter('min_line_pixels', 400.0)
        self.declare_parameter('publish_debug_image', True)
        self.declare_parameter('enable_rviz_markers', True)
        self.declare_parameter('enable_hud_sparkline', True)

        # Sliding-Window Contour Locking & Intersection Rejection
        self.declare_parameter('tracking_mode', 'sliding_window')
        self.declare_parameter('num_slices', 6)
        self.declare_parameter('max_contour_jump_ratio', 0.35)
        self.declare_parameter('intersection_width_ratio', 1.85)

        # Camera Extrinsics / Intrinsics (TurtleBot3 Burger default)
        self.declare_parameter('camera_x_m', 0.045)
        self.declare_parameter('camera_height_m', 0.085)
        self.declare_parameter('camera_pitch_rad', 0.4887)
        self.declare_parameter('camera_hfov_rad', 1.0856)
        self.declare_parameter('line_width_m', 0.12)

        # Feature #1: Bird's-Eye View Homography (Inverse Perspective Mapping)
        self.declare_parameter('ipm_enabled', True)
        self.declare_parameter('bev_x_min_m', 0.12)
        self.declare_parameter('bev_x_max_m', 0.56)
        self.declare_parameter('bev_half_width_m', 0.36)
        self.declare_parameter('bev_px_per_m', 500.0)
        self.declare_parameter('lookahead_dist_m', 0.34)
        self.declare_parameter('bev_inter_width_ratio', 2.35)
        self.declare_parameter('bev_max_slice_step_ratio', 0.15)
        self.declare_parameter('curvature_preview_x_m', 0.36)
        self.declare_parameter('curvature_max_abs', 4.0)
        self.declare_parameter('curvature_fit_max_rms_m', 0.055)

        # Multi-Color Junction Decision Markers
        self.declare_parameter('markers_enabled', True)
        self.declare_parameter('marker_green_lower', [45, 90, 80])
        self.declare_parameter('marker_green_upper', [85, 255, 255])
        self.declare_parameter('marker_blue_lower', [100, 90, 80])
        self.declare_parameter('marker_blue_upper', [130, 255, 255])
        self.declare_parameter('marker_red_lower1', [0, 120, 90])
        self.declare_parameter('marker_red_upper1', [10, 255, 255])
        self.declare_parameter('marker_red_lower2', [170, 120, 90])
        self.declare_parameter('marker_red_upper2', [180, 255, 255])
        self.declare_parameter('marker_min_pixels', 600.0)
        self.declare_parameter('marker_bias_sec', 3.0)

        self.bridge = CvBridge()
        self.morph_kernel = np.ones((5, 5), np.uint8)

        # Temporal memory for nearest-contour locking & mild output smoothing
        self.prev_cx = None
        self.prev_cx_time = 0.0
        self.prev_bev_bx = None
        self.prev_bev_time = 0.0
        self.filt_y_cte_m = 0.0
        self.filt_psi_rad = 0.0
        self.filt_kappa_m = 0.0
        self.active_turn_bias = None
        self.active_turn_bias_until = 0.0

        # Cached IPM Homography Matrix
        self._ipm_cache_key = None
        self._H_ipm = None
        self._bev_w = 360
        self._bev_h = 300
        self.cte_history = deque(maxlen=90)
        self.ir_channels_latest = []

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
        self.create_subscription(Float32MultiArray, '/ir_bar/channels', self.ir_channels_callback, 10)

        self.pub_error = self.create_publisher(Float32, '/line/error', 10)
        self.pub_pose_error = self.create_publisher(Vector3, '/line/pose_error', 10)
        self.pub_lookahead = self.create_publisher(Point, '/line/lookahead_point', 10)
        self.pub_curvature = self.create_publisher(Float32, '/line/curvature', 10)
        self.pub_detected = self.create_publisher(Bool, '/line/detected', 10)
        self.pub_intersection = self.create_publisher(Bool, '/line/intersection', 10)
        self.pub_marker = self.create_publisher(String, '/line/marker', 10)
        self.pub_bev_markers = self.create_publisher(MarkerArray, '/line/bev_markers', 10)
        self.pub_debug = self.create_publisher(Image, '/line/debug_image', 10)

        self.add_on_set_parameters_callback(self._on_params_changed)

        self.get_logger().info(
            f'LineDetectorNode started. Subscribed to {camera_topic} | '
            f'Preset: {self.get_parameter("color_preset").value} | '
            f'IPM: {self.get_parameter("ipm_enabled").value} | '
            f'Mode: {self.get_parameter("tracking_mode").value}'
        )

    def ir_channels_callback(self, msg: Float32MultiArray):
        self.ir_channels_latest = list(msg.data)

    def _on_params_changed(self, params):
        geom_keys = {
            'camera_x_m', 'camera_height_m', 'camera_pitch_rad', 'camera_hfov_rad',
            'bev_x_min_m', 'bev_x_max_m', 'bev_half_width_m', 'bev_px_per_m',
        }
        for p in params:
            if p.name == 'color_preset':
                val = str(p.value).strip().lower()
                if val not in ('yellow', 'black', 'custom'):
                    return SetParametersResult(successful=False, reason=f'Unsupported color_preset: {val}')
            elif p.name == 'num_slices' and int(p.value) < 3:
                return SetParametersResult(successful=False, reason='num_slices must be >= 3')
            elif p.name == 'black_rel_dark_ratio' and not (0.1 <= float(p.value) <= 1.0):
                return SetParametersResult(successful=False, reason='black_rel_dark_ratio must be in [0.1, 1.0]')
            if p.name in geom_keys:
                self._ipm_cache_key = None
        return SetParametersResult(successful=True)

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

    def _segment_black_shadow_invariant(
        self, blurred: np.ndarray, hsv: np.ndarray, lower_hsv: np.ndarray, upper_hsv: np.ndarray
    ):
        """Delegate to segment_black_shadow_invariant() when enabled, else raw HSV mask."""
        if not bool(self.get_parameter('black_shadow_invariant').value):
            return cv2.inRange(hsv, lower_hsv, upper_hsv), False

        mask = segment_black_shadow_invariant(
            blurred=blurred,
            hsv=hsv,
            max_sat=int(self.get_parameter('black_max_sat').value),
            abs_v_max=int(self.get_parameter('black_abs_v_max').value),
            bh_thresh=int(self.get_parameter('black_blackhat_thresh').value),
            rel_ratio=float(self.get_parameter('black_rel_dark_ratio').value),
        )
        return mask, True

    def _project_ground_to_pixel(self, X_m: float, Y_m: float, img_w: int, img_h: int):
        """Project robot-frame ground point (X forward, Y left, Z=0) to image pixel (u, v)."""
        x_cam = float(self.get_parameter('camera_x_m').value)
        z_cam = float(self.get_parameter('camera_height_m').value)
        pitch = float(self.get_parameter('camera_pitch_rad').value)
        hfov = float(self.get_parameter('camera_hfov_rad').value)

        fx = (img_w / 2.0) / math.tan(hfov / 2.0)
        dx = X_m - x_cam
        z_opt = dx * math.cos(pitch) + z_cam * math.sin(pitch)
        y_opt = -dx * math.sin(pitch) + z_cam * math.cos(pitch)
        x_opt = -Y_m

        u = (img_w / 2.0) + fx * (x_opt / max(1e-4, z_opt))
        v = (img_h / 2.0) + fx * (y_opt / max(1e-4, z_opt))
        return u, v

    def get_ipm_homography(self, img_w: int, img_h: int):
        """Compute (and cache) camera-to-BEV perspective transform matrix H_ipm."""
        x_min = float(self.get_parameter('bev_x_min_m').value)
        x_max = float(self.get_parameter('bev_x_max_m').value)
        half_w = float(self.get_parameter('bev_half_width_m').value)
        scale = float(self.get_parameter('bev_px_per_m').value)

        key = (
            img_w, img_h, x_min, x_max, half_w, scale,
            float(self.get_parameter('camera_x_m').value),
            float(self.get_parameter('camera_height_m').value),
            float(self.get_parameter('camera_pitch_rad').value),
            float(self.get_parameter('camera_hfov_rad').value),
        )
        if self._ipm_cache_key == key and self._H_ipm is not None:
            return self._H_ipm, self._bev_w, self._bev_h

        bev_w = int(round(2.0 * half_w * scale))
        bev_h = int(round((x_max - x_min) * scale))

        # 4 ground corners chosen well inside camera horizon -> exact metric BEV rectangle
        ground_pts = [
            (x_max, +half_w),  # top-left in BEV (far left)
            (x_max, -half_w),  # top-right in BEV (far right)
            (x_min, -half_w),  # bottom-right in BEV (near right)
            (x_min, +half_w),  # bottom-left in BEV (near left)
        ]
        src_pts = np.array(
            [self._project_ground_to_pixel(gx, gy, img_w, img_h) for gx, gy in ground_pts],
            dtype=np.float32
        )
        dst_pts = np.array([
            [0.0, 0.0],
            [float(bev_w - 1), 0.0],
            [float(bev_w - 1), float(bev_h - 1)],
            [0.0, float(bev_h - 1)],
        ], dtype=np.float32)

        self._H_ipm = cv2.getPerspectiveTransform(src_pts, dst_pts)
        self._bev_w = bev_w
        self._bev_h = bev_h
        self._ipm_cache_key = key
        return self._H_ipm, bev_w, bev_h

    def bev_px_to_metric(self, bx: float, by: float):
        """Convert BEV pixel (bx, by) to robot-frame ground coordinates (X_m forward, Y_m left)."""
        x_max = float(self.get_parameter('bev_x_max_m').value)
        half_w = float(self.get_parameter('bev_half_width_m').value)
        scale = float(self.get_parameter('bev_px_per_m').value)
        X_m = x_max - (by / scale)
        Y_m = half_w - (bx / scale)
        return X_m, Y_m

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

    def _detect_floor_marker(self, hsv: np.ndarray):
        """
        Detect GREEN (turn left), BLUE (turn right), or RED (station stop) floor markers
        in the lower camera zone directly ahead of the bumper.
        Returns (marker_label, full_frame_marker_mask).
        """
        h, w, _ = hsv.shape
        y0 = int(0.52 * h)
        y1 = int(0.94 * h)
        roi_hsv = hsv[y0:y1, :]
        min_px = float(self.get_parameter('marker_min_pixels').value)

        g_lo = np.array(self.get_parameter('marker_green_lower').value, dtype=np.uint8)
        g_hi = np.array(self.get_parameter('marker_green_upper').value, dtype=np.uint8)
        b_lo = np.array(self.get_parameter('marker_blue_lower').value, dtype=np.uint8)
        b_hi = np.array(self.get_parameter('marker_blue_upper').value, dtype=np.uint8)
        r1_lo = np.array(self.get_parameter('marker_red_lower1').value, dtype=np.uint8)
        r1_hi = np.array(self.get_parameter('marker_red_upper1').value, dtype=np.uint8)
        r2_lo = np.array(self.get_parameter('marker_red_lower2').value, dtype=np.uint8)
        r2_hi = np.array(self.get_parameter('marker_red_upper2').value, dtype=np.uint8)

        g_cnt = cv2.countNonZero(cv2.inRange(roi_hsv, g_lo, g_hi))
        b_cnt = cv2.countNonZero(cv2.inRange(roi_hsv, b_lo, b_hi))
        r_cnt = (
            cv2.countNonZero(cv2.inRange(roi_hsv, r1_lo, r1_hi))
            + cv2.countNonZero(cv2.inRange(roi_hsv, r2_lo, r2_hi))
        )

        counts = {
            'GREEN_LEFT': g_cnt,
            'BLUE_RIGHT': b_cnt,
            'RED_STOP': r_cnt,
        }
        best_label, best_cnt = max(counts.items(), key=lambda kv: kv[1])
        if best_cnt < min_px:
            return 'NONE', None

        if best_label == 'GREEN_LEFT':
            full_mask = cv2.inRange(hsv, g_lo, g_hi)
        elif best_label == 'BLUE_RIGHT':
            full_mask = cv2.inRange(hsv, b_lo, b_hi)
        else:
            full_mask = cv2.bitwise_or(cv2.inRange(hsv, r1_lo, r1_hi), cv2.inRange(hsv, r2_lo, r2_hi))
        return best_label, full_mask

    def _track_bev_sliding_window(self, mask: np.ndarray, turn_bias: str = None):
        """
        Feature #1: Metric Bird's-Eye View Sliding-Window Contour Tracker.
        Warps binary mask to top-down metric plane, rejects crossing bars cleanly using
        constant scale width, and computes (y_cte_m, psi_rad, lookahead_x, lookahead_y).
        """
        h, w = mask.shape
        H_ipm, bev_w, bev_h = self.get_ipm_homography(w, h)
        bev_mask = cv2.warpPerspective(
            mask, H_ipm, (bev_w, bev_h),
            flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )

        scale = float(self.get_parameter('bev_px_per_m').value)
        line_w_px = float(self.get_parameter('line_width_m').value) * scale
        width_ratio = float(self.get_parameter('bev_inter_width_ratio').value)
        num_slices = max(3, int(self.get_parameter('num_slices').value))
        jump_limit = float(self.get_parameter('max_contour_jump_ratio').value) * bev_w
        max_step_px = max(38.0, float(self.get_parameter('bev_max_slice_step_ratio').value) * bev_w)
        ld_target_m = float(self.get_parameter('lookahead_dist_m').value)

        now = time.monotonic()
        anchor_valid = (self.prev_bev_bx is not None) and ((now - self.prev_bev_time) < 0.45)
        filt_valid = (self.prev_bev_bx is not None) and ((now - self.prev_bev_time) < 0.25)
        anchor_bx = self.prev_bev_bx if anchor_valid else (bev_w / 2.0)
        expected_dx = 0.0

        slice_h = max(4, bev_h // num_slices)
        min_slice_area = max(30.0, (line_w_px * slice_h) * 0.20)

        accepted_bev = []   # (bx, by, X_m, Y_m, area)
        slice_debug = []    # (bx, by, is_intersection)
        intersection_hits = 0
        full_bar_hit = False
        total_bev_area = 0.0

        # Climb bottom-to-top (nearest to robot -> farthest ahead)
        for s_idx in range(num_slices):
            y1 = bev_h - s_idx * slice_h
            y0 = 0 if s_idx == num_slices - 1 else max(0, y1 - slice_h)
            if y1 <= y0:
                continue

            X_mid, _ = self.bev_px_to_metric(bev_w / 2.0, 0.5 * (y0 + y1))
            candidates = self._extract_strip_candidates(bev_mask[y0:y1, :], min_slice_area)
            if not candidates:
                continue

            total_bev_area += sum(c[3] for c in candidates)
            check_inter = X_mid >= 0.22

            normal_cands = []
            wide_cands = []
            for cand in candidates:
                bx, by_loc, bw, area = cand
                is_wide = check_inter and (bw > width_ratio * line_w_px)
                if is_wide:
                    wide_cands.append(cand)
                    if bw >= 0.72 * bev_w:
                        full_bar_hit = True
                else:
                    normal_cands.append(cand)

            if wide_cands:
                intersection_hits += 1
                bw_cand = min(wide_cands, key=lambda c: abs(c[0] - anchor_bx))
                slice_debug.append((bw_cand[0], y0 + bw_cand[1], True))

            if not normal_cands:
                continue

            pred_bx = anchor_bx + (expected_dx if accepted_bev else 0.0)
            fork_override = False
            if turn_bias in ('LEFT', 'RIGHT') and X_mid >= 0.18 and len(normal_cands) >= 2:
                # Active marker turn bias: pick leftmost (min bx) or rightmost (max bx) branch at fork
                best = (
                    min(normal_cands, key=lambda c: c[0])
                    if turn_bias == 'LEFT'
                    else max(normal_cands, key=lambda c: c[0])
                )
                fork_override = True
            else:
                best = min(normal_cands, key=lambda c: abs(c[0] - pred_bx))

            if anchor_valid and not accepted_bev and abs(best[0] - anchor_bx) > jump_limit:
                slice_debug.append((best[0], y0 + best[1], True))
                continue
            if accepted_bev and not fork_override and abs(best[0] - pred_bx) > max_step_px:
                # Reject upper crossing/fork branches jumping sideways off the tracked lane
                slice_debug.append((best[0], y0 + best[1], True))
                continue

            bx, by_loc, _, area = best
            if accepted_bev:
                expected_dx = 0.6 * (bx - accepted_bev[-1][0]) + 0.4 * expected_dx
            by_abs = y0 + by_loc
            X_m, Y_m = self.bev_px_to_metric(bx, by_abs)
            accepted_bev.append((bx, by_abs, X_m, Y_m, area))
            slice_debug.append((bx, by_abs, False))
            anchor_bx = bx

        is_intersection = (not turn_bias) and (full_bar_hit or (intersection_hits >= 2))
        half_w = float(self.get_parameter('bev_half_width_m').value)

        y_cte_m = 0.0
        psi_rad = 0.0
        kappa_m = 0.0
        poly_coeffs = None
        look_x_m = 0.0
        look_y_m = 0.0
        look_valid = False
        norm_error = 0.0
        detected = False

        if accepted_bev:
            detected = True
            # Near-axle lateral offset: lower 2 accepted slices weighted by area
            near_pts = accepted_bev[:min(2, len(accepted_bev))]
            w_sum = sum(p[4] for p in near_pts)
            raw_y_cte = sum(p[3] * p[4] for p in near_pts) / w_sum
            bx_anchor = sum(p[0] * p[4] for p in near_pts) / w_sum

            # Local heading fit using lower-to-mid slices so far branches can't yank psi
            fit_pts = accepted_bev[:min(4, len(accepted_bev))]
            if len(fit_pts) >= 2:
                xs_m = np.array([p[2] for p in fit_pts], dtype=np.float64)
                ys_m = np.array([p[3] for p in fit_pts], dtype=np.float64)
                if np.ptp(xs_m) > 0.04:
                    slope, _ = np.polyfit(xs_m, ys_m, 1)
                    raw_psi = float(math.atan(slope))
                else:
                    raw_psi = float(math.atan2(fit_pts[-1][3] - fit_pts[0][3], 0.05))
            else:
                raw_psi = float(math.atan2(fit_pts[0][3], max(0.15, fit_pts[0][2])))

            # Quadratic Polynomial Curvature Preview: Y(X) = a*X^2 + b*X + c
            raw_kappa = 0.0
            curv_x = float(self.get_parameter('curvature_preview_x_m').value)
            curv_max = float(self.get_parameter('curvature_max_abs').value)
            curv_max_rms = float(self.get_parameter('curvature_fit_max_rms_m').value)
            x_min = float(self.get_parameter('bev_x_min_m').value)
            x_max = float(self.get_parameter('bev_x_max_m').value)

            if not is_intersection and len(accepted_bev) >= 3:
                all_x = np.array([p[2] for p in accepted_bev], dtype=np.float64)
                all_y = np.array([p[3] for p in accepted_bev], dtype=np.float64)
                if np.ptp(all_x) > 0.10:
                    coeffs = np.polyfit(all_x, all_y, 2)
                    pred_y = np.polyval(coeffs, all_x)
                    fit_rms = float(np.sqrt(np.mean((all_y - pred_y) ** 2)))
                    if fit_rms <= curv_max_rms:
                        a_q, b_q, c_q = float(coeffs[0]), float(coeffs[1]), float(coeffs[2])
                        poly_coeffs = (a_q, b_q, c_q)
                        sample_xs = (
                            max(x_min + 0.04, 0.24),
                            float(np.clip(curv_x, x_min + 0.04, x_max - 0.02)),
                            max(x_min + 0.08, x_max - 0.05),
                        )
                        kappas = []
                        for sx in sample_xs:
                            dy = 2.0 * a_q * sx + b_q
                            ddy = 2.0 * a_q
                            kappas.append(ddy / ((1.0 + dy * dy) ** 1.5))
                        # Blend preview midpoint curvature with peak magnitude across horizon
                        k_mid = kappas[1]
                        k_peak = max(kappas, key=lambda v: abs(v))
                        raw_kappa = 0.55 * k_mid + 0.45 * k_peak
                        raw_kappa = float(np.clip(raw_kappa, -curv_max, curv_max))

            if filt_valid:
                y_cte_m = 0.65 * raw_y_cte + 0.35 * self.filt_y_cte_m
                psi_rad = 0.55 * raw_psi + 0.45 * self.filt_psi_rad
                kappa_m = 0.45 * raw_kappa + 0.55 * self.filt_kappa_m
            else:
                y_cte_m = raw_y_cte
                psi_rad = raw_psi
                kappa_m = raw_kappa
            self.filt_y_cte_m = y_cte_m
            self.filt_psi_rad = psi_rad
            self.filt_kappa_m = kappa_m

            # Pure Pursuit target: accepted slice closest to desired lookahead distance
            if not is_intersection:
                best_ld = min(
                    accepted_bev,
                    key=lambda p: abs(math.hypot(p[2], p[3]) - ld_target_m)
                )
                look_x_m = float(best_ld[2])
                look_y_m = float(best_ld[3])
                look_valid = True

            norm_error = float(np.clip(-y_cte_m / max(0.10, half_w), -1.0, 1.0))
            self.prev_bev_bx = bx_anchor
            self.prev_bev_time = now

        elif is_intersection and anchor_valid:
            detected = True
            _, y_cte_m = self.bev_px_to_metric(self.prev_bev_bx, bev_h - 30.0)
            norm_error = float(np.clip(-y_cte_m / max(0.10, half_w), -1.0, 1.0))
            self.filt_kappa_m = 0.0

        return {
            'detected': detected,
            'error': norm_error,
            'y_cte_m': float(y_cte_m),
            'psi_rad': float(psi_rad),
            'kappa_m': float(kappa_m),
            'poly_coeffs': poly_coeffs,
            'look_x_m': float(look_x_m),
            'look_y_m': float(look_y_m),
            'look_valid': look_valid,
            'pixel_area': float(total_bev_area),
            'intersection': is_intersection,
            'bev_mask': bev_mask,
            'bev_accepted': accepted_bev,
            'bev_slice_debug': slice_debug,
        }

    def _track_sliding_window(self, mask, roi_top, roi_bot, look_top, look_bot, min_pixels):
        """
        Bottom-up camera-space multi-strip contour tracking with width-spike rejection.
        Returns dict with centroids, intersection flag, debug slice info, and pixel area.
        """
        h, w = mask.shape
        center_x = w / 2.0
        now = time.monotonic()

        num_slices = max(2, int(self.get_parameter('num_slices').value))
        jump_limit = float(self.get_parameter('max_contour_jump_ratio').value) * w
        width_ratio = float(self.get_parameter('intersection_width_ratio').value)

        anchor_valid = (self.prev_cx is not None) and ((now - self.prev_cx_time) < 0.45)
        anchor_x = self.prev_cx if anchor_valid else center_x

        slice_h = max(4, (roi_bot - roi_top) // num_slices)
        min_slice_area = max(35.0, (min_pixels / num_slices) * 0.45)

        accepted = []
        slice_debug = []
        intersection_hits = 0
        full_bar_hit = False
        total_area = 0.0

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

            best = min(normal_cands, key=lambda c: abs(c[0] - anchor_x))
            if anchor_valid and s_idx == 0 and abs(best[0] - anchor_x) > jump_limit:
                slice_debug.append((best[0], y0 + best[1], best[2], True))
                continue

            cx, cy_loc, bw, area = best
            cy_abs = y0 + cy_loc
            accepted.append((cx, cy_abs, bw, area))
            slice_debug.append((cx, cy_abs, bw, False))
            anchor_x = cx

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

        is_intersection = full_bar_hit or (intersection_hits >= 2)
        cx_primary = None
        cy_primary = None

        if accepted:
            weight_sum = sum(c[3] for c in accepted)
            cx_primary = sum(c[0] * c[3] for c in accepted) / weight_sum
            cy_primary = sum(c[1] * c[3] for c in accepted) / weight_sum
            detected = True
        elif intersection_hits > 0 and anchor_valid:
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
        ipm_enabled = bool(self.get_parameter('ipm_enabled').value)

        blurred = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        lower_hsv, upper_hsv, preset_name = self.get_active_hsv_bounds()

        if preset_name == 'black':
            mask, si_used = self._segment_black_shadow_invariant(blurred, hsv, lower_hsv, upper_hsv)
            if si_used:
                preset_name = 'black+si'
        else:
            mask = cv2.inRange(hsv, lower_hsv, upper_hsv)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)

        # Multi-color junction marker detection (GREEN_LEFT / BLUE_RIGHT / RED_STOP)
        now = time.monotonic()
        marker_label = 'NONE'
        if bool(self.get_parameter('markers_enabled').value):
            marker_label, marker_mask = self._detect_floor_marker(hsv)
            if marker_mask is not None:
                # Merge colored floor pad into path mask so robot tracks continuously across marker pads
                mask = cv2.bitwise_or(mask, marker_mask)
            bias_sec = float(self.get_parameter('marker_bias_sec').value)
            if marker_label == 'GREEN_LEFT':
                self.active_turn_bias = 'LEFT'
                self.active_turn_bias_until = now + bias_sec
            elif marker_label == 'BLUE_RIGHT':
                self.active_turn_bias = 'RIGHT'
                self.active_turn_bias_until = now + bias_sec

        turn_bias = self.active_turn_bias if now < self.active_turn_bias_until else None

        detected_msg = Bool()
        inter_msg = Bool()
        marker_msg = String()
        marker_msg.data = marker_label
        error_msg = Float32()
        pose_err_msg = Vector3()
        look_msg = Point()
        curv_msg = Float32()

        bev_data = None
        cam_result = None

        if ipm_enabled and mode != 'global_moments':
            bev_data = self._track_bev_sliding_window(mask, turn_bias=turn_bias)
            detected_msg.data = bool(bev_data['detected'])
            inter_msg.data = bool(bev_data['intersection'])
            error_msg.data = float(bev_data['error'])
            pose_err_msg.x = float(bev_data['y_cte_m'])
            pose_err_msg.y = float(bev_data['psi_rad'])
            pose_err_msg.z = float(bev_data['look_x_m'])
            look_msg.x = float(bev_data['look_x_m'])
            look_msg.y = float(bev_data['look_y_m'])
            look_msg.z = 1.0 if bev_data['look_valid'] else 0.0
            curv_msg.data = float(bev_data['kappa_m'])
            active_area = bev_data['pixel_area']
            hud_mode = 'IPM_BEV'
        else:
            if mode == 'global_moments':
                cam_result = self._track_global_moments(mask, roi_top, roi_bot, look_top, look_bot, min_pixels)
                hud_mode = 'GLOBAL_MOMENTS'
            else:
                cam_result = self._track_sliding_window(mask, roi_top, roi_bot, look_top, look_bot, min_pixels)
                hud_mode = 'SLIDING_WINDOW'

            detected_msg.data = bool(cam_result['detected'])
            inter_msg.data = bool(cam_result['intersection'])
            active_area = cam_result['pixel_area']
            if cam_result['detected'] and cam_result['cx_primary'] is not None:
                err_primary = (cam_result['cx_primary'] - center_x) / center_x
                if cam_result['cx_look'] is not None and not cam_result['intersection']:
                    err_look = (cam_result['cx_look'] - center_x) / center_x
                    blended = 0.80 * err_primary + 0.20 * err_look
                else:
                    blended = err_primary
                error_msg.data = float(np.clip(blended, -1.0, 1.0))
                # Approximate metric fallback when IPM is disabled
                pose_err_msg.x = float(-error_msg.data * 0.20)
                pose_err_msg.y = 0.0
                pose_err_msg.z = 0.30
                look_msg.x = 0.30
                look_msg.y = float(pose_err_msg.x)
                look_msg.z = 1.0

        self.pub_detected.publish(detected_msg)
        self.pub_intersection.publish(inter_msg)
        self.pub_marker.publish(marker_msg)
        if detected_msg.data:
            self.cte_history.append(float(pose_err_msg.x))
            self.pub_error.publish(error_msg)
            self.pub_pose_error.publish(pose_err_msg)
            self.pub_lookahead.publish(look_msg)
            self.pub_curvature.publish(curv_msg)

        if bool(self.get_parameter('enable_rviz_markers').value):
            self._publish_bev_markers(bev_data)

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
                pixel_area=active_area,
                cam_result=cam_result,
                bev_data=bev_data,
                preset_name=preset_name,
                hud_mode=hud_mode,
                marker_label=marker_label,
                turn_bias=turn_bias,
            )
            try:
                debug_msg = self.bridge.cv2_to_imgmsg(debug_frame, encoding='bgr8')
                debug_msg.header = msg.header
                self.pub_debug.publish(debug_msg)
            except CvBridgeError as exc:
                self.get_logger().warn(f'Debug image publish error: {exc}')

    def _publish_bev_markers(self, bev_data):
        """Publish 3D ground-plane BEV curve, lookahead target, and slice markers for RViz2."""
        arr = MarkerArray()

        arc_m = Marker()
        arc_m.header.frame_id = 'base_footprint'
        arc_m.ns = 'bev_trajectory'
        arc_m.id = 0
        arc_m.type = Marker.LINE_STRIP

        look_m = Marker()
        look_m.header.frame_id = 'base_footprint'
        look_m.ns = 'bev_lookahead'
        look_m.id = 1
        look_m.type = Marker.SPHERE

        slices_m = Marker()
        slices_m.header.frame_id = 'base_footprint'
        slices_m.ns = 'bev_slices'
        slices_m.id = 2
        slices_m.type = Marker.SPHERE_LIST

        if bev_data is None or not bev_data.get('detected'):
            arc_m.action = Marker.DELETE
            look_m.action = Marker.DELETE
            slices_m.action = Marker.DELETE
            arr.markers.extend([arc_m, look_m, slices_m])
            self.pub_bev_markers.publish(arr)
            return

        # 1. Trajectory Arc (fitted quadratic polynomial or accepted slice polyline)
        poly = bev_data.get('poly_coeffs')
        acc = bev_data.get('bev_accepted', [])
        if poly is not None:
            a_q, b_q, c_q = poly
            x_min = float(self.get_parameter('bev_x_min_m').value)
            x_max = float(self.get_parameter('bev_x_max_m').value)
            arc_m.action = Marker.ADD
            arc_m.scale.x = 0.022
            arc_m.color = ColorRGBA(r=1.0, g=0.25, b=0.95, a=0.95)
            for sx in np.linspace(x_min, x_max, 18):
                sy = a_q * sx * sx + b_q * sx + c_q
                arc_m.points.append(Point(x=float(sx), y=float(sy), z=0.015))
        elif len(acc) >= 2:
            arc_m.action = Marker.ADD
            arc_m.scale.x = 0.020
            arc_m.color = ColorRGBA(r=0.15, g=0.85, b=1.0, a=0.90)
            for p in acc:
                arc_m.points.append(Point(x=float(p[2]), y=float(p[3]), z=0.015))
        else:
            arc_m.action = Marker.DELETE

        # 2. Pure Pursuit / Lookahead Target Sphere
        if bev_data.get('look_valid'):
            look_m.action = Marker.ADD
            look_m.pose.position = Point(
                x=float(bev_data['look_x_m']),
                y=float(bev_data['look_y_m']),
                z=0.030,
            )
            look_m.pose.orientation.w = 1.0
            look_m.scale.x = 0.055
            look_m.scale.y = 0.055
            look_m.scale.z = 0.055
            look_m.color = ColorRGBA(r=1.0, g=0.35, b=0.05, a=0.95)
        else:
            look_m.action = Marker.DELETE

        # 3. Accepted Sliding-Window Ground Points
        if acc:
            slices_m.action = Marker.ADD
            slices_m.scale.x = 0.024
            slices_m.scale.y = 0.024
            slices_m.scale.z = 0.024
            slices_m.color = ColorRGBA(r=0.20, g=1.0, b=0.35, a=0.90)
            for p in acc:
                slices_m.points.append(Point(x=float(p[2]), y=float(p[3]), z=0.018))
        else:
            slices_m.action = Marker.DELETE

        arr.markers.extend([arc_m, look_m, slices_m])
        self.pub_bev_markers.publish(arr)

    def render_hud(
        self, frame, mask, roi_top, roi_bot, look_top, look_bot,
        detected, intersection, error, pixel_area, cam_result, bev_data,
        preset_name, hud_mode, marker_label='NONE', turn_bias=None
    ):
        """Draw diagnostic overlays, ROI zones, BEV picture-in-picture, and telemetry banner."""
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

        if cam_result is not None:
            for sx, sy, _, is_inter_slice in cam_result['slice_debug']:
                dot_color = (0, 140, 255) if is_inter_slice else (255, 255, 0)
                cv2.circle(hud, (int(sx), int(sy)), 4, dot_color, -1)
            if detected and cam_result['cx_primary'] is not None:
                pt_primary = (int(cam_result['cx_primary']), int(cam_result['cy_primary']))
                cv2.circle(hud, pt_primary, 8, (0, 0, 255), -1)
                cv2.circle(hud, pt_primary, 12, (255, 255, 255), 2)
                cv2.line(hud, (mid_x, h - 10), pt_primary, (0, 255, 255), 2)
                if cam_result['cx_look'] is not None:
                    pt_look = (int(cam_result['cx_look']), int(cam_result['cy_look']))
                    cv2.circle(hud, pt_look, 6, (255, 160, 0), -1)
                    cv2.line(hud, pt_primary, pt_look, (255, 160, 0), 2)

        # Bird's-Eye View Picture-in-Picture (bottom-right corner)
        if bev_data is not None:
            bev_mask = bev_data['bev_mask']
            bev_vis = cv2.cvtColor(bev_mask, cv2.COLOR_GRAY2BGR)
            bev_vis[bev_mask > 0] = (0, 215, 255)
            bw_px, bh_px = bev_mask.shape[1], bev_mask.shape[0]
            cv2.line(bev_vis, (bw_px // 2, 0), (bw_px // 2, bh_px), (110, 110, 110), 1)

            for bx, by, is_inter_s in bev_data['bev_slice_debug']:
                col = (0, 140, 255) if is_inter_s else (255, 255, 0)
                cv2.circle(bev_vis, (int(bx), int(by)), 5, col, -1)

            acc = bev_data['bev_accepted']
            scale = float(self.get_parameter('bev_px_per_m').value)
            x_min = float(self.get_parameter('bev_x_min_m').value)
            x_max = float(self.get_parameter('bev_x_max_m').value)
            half_w = float(self.get_parameter('bev_half_width_m').value)

            poly = bev_data.get('poly_coeffs')
            if poly is not None:
                a_q, b_q, c_q = poly
                curve_pts = []
                for sx in np.linspace(x_min + 0.02, x_max - 0.02, 16):
                    sy = a_q * sx * sx + b_q * sx + c_q
                    px_x = int(np.clip((half_w - sy) * scale, 0, bw_px - 1))
                    px_y = int(np.clip((x_max - sx) * scale, 0, bh_px - 1))
                    curve_pts.append([px_x, px_y])
                cv2.polylines(
                    bev_vis,
                    [np.array(curve_pts, dtype=np.int32)],
                    isClosed=False,
                    color=(255, 80, 255),
                    thickness=3,
                )
            elif len(acc) >= 2:
                cv2.line(
                    bev_vis,
                    (int(acc[0][0]), int(acc[0][1])),
                    (int(acc[-1][0]), int(acc[-1][1])),
                    (255, 80, 0), 3
                )
            if bev_data['look_valid']:
                lx_px = int((half_w - bev_data['look_y_m']) * scale)
                ly_px = int((x_max - bev_data['look_x_m']) * scale)
                cv2.circle(bev_vis, (lx_px, ly_px), 7, (0, 0, 255), -1)

            pip_w, pip_h = 156, 130
            pip = cv2.resize(bev_vis, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST)
            cv2.rectangle(pip, (0, 0), (pip_w - 1, pip_h - 1), (0, 220, 255), 2)
            cv2.putText(pip, 'BEV IPM', (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
            hud[h - pip_h - 8:h - 8, w - pip_w - 8:w - 8] = pip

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
        if marker_label != 'NONE' or turn_bias is not None:
            badge_txt = marker_label if marker_label != 'NONE' else f'BIAS:{turn_bias}'
            badge_col = (
                (0, 220, 0) if 'LEFT' in badge_txt
                else (255, 160, 40) if 'RIGHT' in badge_txt
                else (60, 60, 255)
            )
            cv2.putText(hud, badge_txt, (w - 175, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.60, badge_col, 2)
        if bev_data is not None:
            sub_txt = (
                f'CTE: {bev_data["y_cte_m"]:+.3f}m | Psi: {math.degrees(bev_data["psi_rad"]):+.1f}deg | '
                f'K: {bev_data["kappa_m"]:+.2f}/m | {hud_mode} ({preset_name.upper()})'
            )
        else:
            sub_txt = f'Err: {error:+.3f} | Area: {int(pixel_area)} px | {hud_mode} ({preset_name.upper()})'
        cv2.putText(
            hud, sub_txt, (12, 48),
            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1
        )

        # Compact CTE Sparkline + 8-CH IR LED strip overlay (bottom-left)
        if bool(self.get_parameter('enable_hud_sparkline').value):
            sp_w, sp_h = 158, 64
            x0, y0 = 8, h - sp_h - 8
            panel = hud[y0:y0 + sp_h, x0:x0 + sp_w].copy()
            panel[:] = (22, 22, 26)
            cv2.rectangle(panel, (0, 0), (sp_w - 1, sp_h - 1), (0, 220, 255), 1)
            cv2.line(panel, (4, 24), (sp_w - 4, 24), (80, 80, 90), 1)
            cv2.putText(panel, 'CTE(m)', (5, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 220, 255), 1)

            if len(self.cte_history) >= 2:
                pts = []
                n_hist = len(self.cte_history)
                for i, cte_val in enumerate(self.cte_history):
                    px = 4 + int((sp_w - 8) * (i / max(1, n_hist - 1)))
                    py = int(np.clip(24 - (cte_val / 0.15) * 14, 10, 38))
                    pts.append([px, py])
                cv2.polylines(panel, [np.array(pts, dtype=np.int32)], False, (60, 255, 110), 1)

            if self.ir_channels_latest:
                cv2.putText(panel, 'IR:', (5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (200, 200, 200), 1)
                n_ir = len(self.ir_channels_latest)
                for idx, val in enumerate(self.ir_channels_latest):
                    cx = 30 + idx * max(12, int(118 / max(1, n_ir)))
                    col = (40, 245, 70) if val >= 0.52 else (70, 70, 80)
                    cv2.circle(panel, (cx, 52), 4, col, -1)

            hud[y0:y0 + sp_h, x0:x0 + sp_w] = panel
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
