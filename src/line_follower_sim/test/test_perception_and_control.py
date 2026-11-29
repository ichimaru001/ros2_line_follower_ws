import math
import cv2
import numpy as np
import pytest
import rclpy
from rclpy.parameter import Parameter

from line_follower_sim.node_line_detector import LineDetectorNode, segment_black_shadow_invariant
from line_follower_sim.node_ir_array import VirtualIRArrayNode, compute_ir_centroid_error
from line_follower_sim.node_motion_controller import MotionControllerNode, compute_curved_coast_w


def test_shadow_invariant_black_line_ignores_shadow_step_and_glare():
    h, w = 240, 320
    # Start with bright white arena background (BGR = 235, 235, 235)
    img = np.full((h, w, 3), 235, dtype=np.uint8)

    # Apply realistic step cast shadow across top half (V ~ 105 on floor)
    img[:120, :, :] = 105

    # Draw vertical black tape stripe across center (x in [145, 175])
    # Tape inside shadow stays dark (18), tape in bright sun (25), spotlight glare (115)
    img[:120, 145:175, :] = 18
    img[120:, 145:175, :] = 25
    img[150:190, 145:175, :] = 115  # Specular glare spot on black tape

    blurred = cv2.GaussianBlur(img, (5, 5), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = segment_black_shadow_invariant(blurred, hsv)

    # Line pixels (center band) should be robustly segmented in shadow, normal sun, and glare
    line_center = mask[30:210, 152:168]
    assert np.mean(line_center > 0) > 0.90

    # Pure floor pixels on left & right (including shadow boundary row 120!) must have <1% false positives
    left_floor = mask[:, :110]
    right_floor = mask[:, 210:]
    assert np.mean(left_floor > 0) < 0.01
    assert np.mean(right_floor > 0) < 0.01


def test_ir_centroid_polarity_and_dropout():
    det_center, err_center = compute_ir_centroid_error([0.1, 0.9, 1.0, 1.0, 1.0, 1.0, 0.9, 0.1], thresh=0.52)
    assert det_center is True
    assert abs(err_center) < 1e-5

    det_left, err_left = compute_ir_centroid_error([1.0, 1.0, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0], thresh=0.52)
    assert det_left is True
    assert err_left < -0.70

    det_right, err_right = compute_ir_centroid_error([0.0, 0.0, 0.0, 0.0, 0.0, 0.1, 1.0, 1.0], thresh=0.52)
    assert det_right is True
    assert err_right > 0.70

    det_none, err_none = compute_ir_centroid_error([0.1, 0.2, 0.1, 0.1, 0.1, 0.2, 0.1, 0.1], thresh=0.52)
    assert det_none is False
    assert err_none == 0.0


def test_curved_coast_extrapolation():
    w_left_curve = compute_curved_coast_w(last_kappa=1.20, last_psi=0.10, last_w=0.20, coast_speed=0.14)
    w_right_curve = compute_curved_coast_w(last_kappa=-1.20, last_psi=-0.10, last_w=-0.20, coast_speed=0.14)
    w_straight = compute_curved_coast_w(last_kappa=0.02, last_psi=0.0, last_w=0.10, coast_speed=0.14)

    assert w_left_curve > 0.15
    assert w_right_curve < -0.15
    assert math.isclose(w_straight, 0.025, abs_tol=1e-6)


def test_dynamic_parameter_callbacks():
    rclpy.init()
    try:
        det = LineDetectorNode()
        ir = VirtualIRArrayNode()
        ctrl = MotionControllerNode()

        assert det._on_params_changed([Parameter('color_preset', Parameter.Type.STRING, 'black')]).successful
        assert not det._on_params_changed([Parameter('color_preset', Parameter.Type.STRING, 'purple')]).successful
        assert not det._on_params_changed([Parameter('num_slices', Parameter.Type.INTEGER, 1)]).successful

        assert ir._on_params_changed([Parameter('channel_thresh', Parameter.Type.DOUBLE, 0.55)]).successful
        assert not ir._on_params_changed([Parameter('channel_thresh', Parameter.Type.DOUBLE, 1.2)]).successful

        assert ctrl._on_params_changed([Parameter('controller_mode', Parameter.Type.STRING, 'ir_pid')]).successful
        assert not ctrl._on_params_changed([Parameter('controller_mode', Parameter.Type.STRING, 'mpc_fake')]).successful
        assert not ctrl._on_params_changed([Parameter('v_min', Parameter.Type.DOUBLE, 0.0)]).successful

        det.destroy_node()
        ir.destroy_node()
        ctrl.destroy_node()
    finally:
        if rclpy.ok():
            rclpy.shutdown()
