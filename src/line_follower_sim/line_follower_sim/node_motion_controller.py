#!/usr/bin/env python3
"""
ROS 2 Control & Autonomy Node: PID Motion Controller + Finite State Machine

Features:
  1. PID Angular Controller with Integral Anti-Windup and Derivative Filtering:
         w_raw = -(Kp * e + Ki * integral(e) + Kd * de/dt)
  2. Dynamic Adaptive Linear Velocity:
         v_raw = clamp(v_max * (1.0 - curve_slowdown_gain * |e|), v_min, v_max)
  3. Slew-Rate Acceleration Limiter for smooth, slip-free torque transitions.
  4. 7-State Autonomy State Machine:
       - TRACKING          : Following the line with adaptive PID control.
       - INTERSECTION_LOCK : (#3) Holds pre-crossing heading briefly across intersections.
       - COASTING          : (#4) Coasts slowly forward across short broken-tape gaps.
       - AVOIDING          : (#4b) Odometry + LiDAR guided obstacle bypass around obstacles.
       - SEARCHING         : 'Last-Turn Memory' in-place rotation when line is lost.
       - HALTED_OBSTACLE   : Halts when obstacle avoidance is disabled or blocked ahead.
       - STOPPED           : Fail-safe timeout after search_timeout without line.
  5. Odometry Lap Timer & Live Telemetry Publisher (/line_follower/status).
"""

from collections import deque
import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Point, Twist, Vector3
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, String


def _normalize_angle(angle: float) -> float:
    """Wrap angle cleanly to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


class MotionControllerNode(Node):
    STATE_TRACKING = 'TRACKING'
    STATE_INTERSECTION_LOCK = 'INTERSECTION_LOCK'
    STATE_STATION_STOP = 'STATION_STOP'
    STATE_COASTING = 'COASTING'
    STATE_YIELDING = 'YIELDING'
    STATE_AVOIDING = 'AVOIDING'
    STATE_SEARCHING = 'SEARCHING'
    STATE_HALTED_OBSTACLE = 'HALTED_OBSTACLE'
    STATE_STOPPED = 'STOPPED'

    # Sub-phases for Adaptive Contour-Following LiDAR Bypass (STATE_AVOIDING)
    AVOID_TURN_OUT = 'TURN_OUT'
    AVOID_CONTOUR_OUT = 'CONTOUR_OUT'
    AVOID_ALIGN_PASS = 'ALIGN_PASS'
    AVOID_CONTOUR_PASS = 'CONTOUR_PASS'
    AVOID_ALIGN_REJOIN = 'ALIGN_REJOIN'
    AVOID_REJOIN_LINE = 'REJOIN_LINE'

    def __init__(self):
        super().__init__('node_motion_controller')

        # Controller Law Selection: "stanley", "pure_pursuit", or "pid"
        self.declare_parameter('controller_mode', 'stanley')

        # PID Parameters (used when controller_mode == "pid" or fallback)
        self.declare_parameter('kp', 1.15)
        self.declare_parameter('ki', 0.01)
        self.declare_parameter('kd', 0.22)
        self.declare_parameter('integral_max', 0.40)

        # Stanley Controller Parameters (metric y_cte_m + heading psi_rad)
        self.declare_parameter('stanley_k_head', 0.85)
        self.declare_parameter('stanley_k_lat', 1.05)
        self.declare_parameter('stanley_k_cte', 1.60)
        self.declare_parameter('stanley_v_soft', 0.20)
        self.declare_parameter('stanley_k_d_cte', 0.08)

        # Pure Pursuit Parameters (metric lookahead L_x, L_y)
        self.declare_parameter('pp_gain', 1.15)
        self.declare_parameter('pp_min_v_eff', 0.14)
        self.declare_parameter('pp_curvature_slowdown', 0.45)

        # Velocity & Adaptive Speed Parameters
        self.declare_parameter('v_max', 0.24)
        self.declare_parameter('v_min', 0.05)
        self.declare_parameter('w_max', 1.80)
        self.declare_parameter('curve_slowdown_gain', 0.85)

        # BEV Polynomial Curvature Preview & Feedforward Cornering
        self.declare_parameter('enable_curvature_preview', True)
        self.declare_parameter('curv_ff_gain', 0.25)
        self.declare_parameter('curv_ff_deadband', 1.15)
        self.declare_parameter('curv_speed_gain', 0.28)

        # Slew-Rate Limiters
        self.declare_parameter('accel_linear_max', 0.45)
        self.declare_parameter('accel_angular_max', 4.00)

        # Feature #3: Intersection Heading-Lock Parameters
        self.declare_parameter('enable_intersection_lock', True)
        self.declare_parameter('intersection_lock_sec', 0.40)
        self.declare_parameter('intersection_cooldown_sec', 1.80)
        self.declare_parameter('vision_watchdog_sec', 2.50)

        # Multi-Color Junction Decision Marker Parameters
        self.declare_parameter('enable_marker_actions', True)
        self.declare_parameter('marker_stop_sec', 3.0)
        self.declare_parameter('marker_stop_cooldown_sec', 6.0)
        self.declare_parameter('marker_turn_window_sec', 3.0)

        # Broken-Tape Forward Coasting Parameters
        self.declare_parameter('enable_broken_tape_coast', True)
        self.declare_parameter('coast_duration_sec', 1.20)
        self.declare_parameter('coast_speed', 0.14)
        self.declare_parameter('coast_max_last_error', 0.45)

        # Lost-Line Recovery Parameters
        self.declare_parameter('lost_line_debounce_sec', 0.15)
        self.declare_parameter('search_angular_speed', 0.60)
        self.declare_parameter('search_timeout_sec', 3.0)

        # LiDAR Obstacle Halt, Dynamic Yielding & Adaptive Contour Bypass Parameters
        self.declare_parameter('enable_obstacle_stop', True)
        self.declare_parameter('enable_obstacle_avoidance', True)
        self.declare_parameter('enable_dynamic_yield', True)
        self.declare_parameter('obstacle_front_angle_deg', 20.0)
        self.declare_parameter('obstacle_min_range', 0.08)
        self.declare_parameter('obstacle_stop_distance', 0.40)
        self.declare_parameter('obstacle_resume_distance', 0.48)

        self.declare_parameter('dynamic_obs_speed_thresh', 0.07)
        self.declare_parameter('dynamic_obs_window_sec', 0.45)
        self.declare_parameter('yield_static_confirm_sec', 1.50)
        self.declare_parameter('yield_max_wait_sec', 4.50)

        self.declare_parameter('avoid_turn_angle_rad', 0.78)   # ~45 deg nominal turn out
        self.declare_parameter('avoid_rejoin_angle_rad', 0.85) # ~49 deg rejoin angle
        self.declare_parameter('avoid_lateral_dist', 0.34)     # m nominal outward clearance
        self.declare_parameter('avoid_pass_dist', 0.45)        # m fallback parallel pass
        self.declare_parameter('avoid_max_rejoin_dist', 1.40)  # m max search drive
        self.declare_parameter('avoid_speed', 0.16)
        self.declare_parameter('avoid_turn_speed', 1.15)
        self.declare_parameter('avoid_rejoin_curve_w', 0.32)   # gentle arc back toward curved tracks
        self.declare_parameter('avoid_emergency_dist', 0.22)
        self.declare_parameter('avoid_timeout_sec', 30.0)
        self.declare_parameter('avoid_cooldown_sec', 1.50)
        self.declare_parameter('avoid_min_side_clearance', 0.36)
        self.declare_parameter('avoid_wall_target_dist', 0.32)
        self.declare_parameter('avoid_contour_gain', 1.10)
        self.declare_parameter('avoid_pass_clear_dist', 0.48)
        self.declare_parameter('avoid_min_pass_dist', 0.26)
        self.declare_parameter('avoid_outer_guard_dist', 0.26)

        # Internal State Variables
        self.state = self.STATE_STOPPED
        self.line_detected = False
        self.intersection_active = False
        self.current_error = 0.0
        self.last_error = 0.0
        self.last_error_sign = 1.0  # +1.0 = line right (CW), -1.0 = left (CCW)
        self.integral_error = 0.0
        self.derivative_filtered = 0.0

        # Metric BEV Pose & Lookahead State (#1 & #2)
        self.y_cte_m = 0.0
        self.last_y_cte_m = 0.0
        self.d_cte_filtered = 0.0
        self.psi_rad = 0.0
        self.pose_error_received = False

        self.lookahead_x_m = 0.35
        self.lookahead_y_m = 0.0
        self.lookahead_valid = False
        self.curvature_rad_m = 0.0
        self.curvature_received = False

        self.last_vision_msg_time = None
        self.line_lost_start_time = None
        self.search_start_time = None

        # Intersection Lock State
        self.intersection_lock_start = 0.0
        self.intersection_lock_until = 0.0
        self.intersection_cooldown_until = 0.0
        self.locked_w = 0.0

        # Multi-Color Marker State
        self.marker_turn_dir = None
        self.marker_turn_until = 0.0
        self.station_stop_pending = False
        self.station_stop_until = 0.0
        self.station_stop_cooldown_until = 0.0

        # Broken-Tape Coast State
        self.coast_end_time = 0.0
        self.coast_attempted_for_loss = False
        self.coast_w = 0.0

        # Obstacle, Dynamic Motion & Adaptive Avoidance State
        self.obstacle_detected = False
        self.min_front_obstacle_dist = float('inf')
        self.min_left_sector_dist = float('inf')
        self.min_right_sector_dist = float('inf')
        self.min_front_left_dist = float('inf')
        self.min_front_right_dist = float('inf')
        self.min_side_left_dist = float('inf')
        self.min_side_right_dist = float('inf')
        self.left_corridor_clearance = float('inf')
        self.right_corridor_clearance = float('inf')

        self.obs_track_history = deque(maxlen=40)
        self.obs_world_speed_filt = 0.0
        self.obs_is_dynamic = False
        self.yield_start_time = 0.0
        self.yield_last_motion_time = 0.0

        self.avoid_phase = None
        self.avoid_dir = 1.0  # +1.0 = bypass LEFT, -1.0 = bypass RIGHT
        self.avoid_start_time = 0.0
        self.avoid_entry_yaw = 0.0
        self.avoid_phase_origin = (0.0, 0.0)
        self.avoid_cooldown_until = 0.0

        # Odometry Pose & Lap Telemetry
        self.current_xy = (0.0, 0.0)
        self.current_yaw = 0.0
        self.odom_ready = False

        self.start_xy = None
        self.last_xy = None
        self.total_distance = 0.0
        self.lap_start_distance = 0.0
        self.lap_start_time = time.monotonic()
        self.lap_count = 0
        self.last_lap_duration = 0.0

        # Slew-rate State
        self.last_v = 0.0
        self.last_w = 0.0
        self.last_control_time = time.monotonic()

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_status = self.create_publisher(String, '/line_follower/status', 10)

        self.create_subscription(Float32, '/line/error', self.error_callback, 10)
        self.create_subscription(Vector3, '/line/pose_error', self.pose_error_callback, 10)
        self.create_subscription(Point, '/line/lookahead_point', self.lookahead_callback, 10)
        self.create_subscription(Float32, '/line/curvature', self.curvature_callback, 10)
        self.create_subscription(Bool, '/line/detected', self.detected_callback, 10)
        self.create_subscription(Bool, '/line/intersection', self.intersection_callback, 10)
        self.create_subscription(String, '/line/marker', self.marker_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, sensor_qos)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.timer = self.create_timer(1.0 / 30.0, self.control_loop)
        self.status_log_counter = 0

        self.get_logger().info(
            f'MotionControllerNode initialized (Mode={self.get_parameter("controller_mode").value} '
            f'+ Intersection Lock + Coasting + LiDAR Bypass).'
        )

    def error_callback(self, msg: Float32):
        self.current_error = float(msg.data)
        if abs(self.current_error) > 0.03:
            self.last_error_sign = 1.0 if self.current_error >= 0.0 else -1.0

    def pose_error_callback(self, msg: Vector3):
        self.y_cte_m = float(msg.x)
        self.psi_rad = float(msg.y)
        self.pose_error_received = True
        if abs(self.y_cte_m) > 0.01:
            # y_cte_m > 0 means line on LEFT (-1.0), < 0 means line on RIGHT (+1.0)
            self.last_error_sign = -1.0 if self.y_cte_m >= 0.0 else 1.0

    def lookahead_callback(self, msg: Point):
        self.lookahead_x_m = float(msg.x)
        self.lookahead_y_m = float(msg.y)
        self.lookahead_valid = bool(msg.z > 0.5)

    def curvature_callback(self, msg: Float32):
        self.curvature_rad_m = float(msg.data)
        self.curvature_received = True

    def detected_callback(self, msg: Bool):
        now = time.monotonic()
        self.last_vision_msg_time = now
        if msg.data:
            self.line_detected = True
            self.line_lost_start_time = None
        else:
            if self.line_detected and self.line_lost_start_time is None:
                self.line_lost_start_time = now
            self.line_detected = False

    def intersection_callback(self, msg: Bool):
        self.intersection_active = bool(msg.data)

    def marker_callback(self, msg: String):
        if not bool(self.get_parameter('enable_marker_actions').value):
            return
        now = time.monotonic()
        label = str(msg.data).strip().upper()
        turn_win = float(self.get_parameter('marker_turn_window_sec').value)
        if label == 'GREEN_LEFT':
            self.marker_turn_dir = 'LEFT'
            self.marker_turn_until = now + turn_win
            self.last_error_sign = -1.0  # -1.0 -> spin CCW LEFT if line temporarily lost at sharp fork
        elif label == 'BLUE_RIGHT':
            self.marker_turn_dir = 'RIGHT'
            self.marker_turn_until = now + turn_win
            self.last_error_sign = 1.0   # +1.0 -> spin CW RIGHT
        elif label == 'RED_STOP' and now >= self.station_stop_cooldown_until:
            self.station_stop_pending = True

    def scan_callback(self, msg: LaserScan):
        if not self.get_parameter('enable_obstacle_stop').value:
            self.obstacle_detected = False
            self.min_front_obstacle_dist = float('inf')
            self.min_left_sector_dist = float('inf')
            self.min_right_sector_dist = float('inf')
            self.min_front_left_dist = float('inf')
            self.min_front_right_dist = float('inf')
            self.min_side_left_dist = float('inf')
            self.min_side_right_dist = float('inf')
            self.left_corridor_clearance = float('inf')
            self.right_corridor_clearance = float('inf')
            self.obs_track_history.clear()
            self.obs_world_speed_filt = 0.0
            self.obs_is_dynamic = False
            return

        cone_rad = math.radians(float(self.get_parameter('obstacle_front_angle_deg').value))
        r_min = float(self.get_parameter('obstacle_min_range').value)
        stop_dist = float(self.get_parameter('obstacle_stop_distance').value)
        resume_dist = float(self.get_parameter('obstacle_resume_distance').value)

        closest_front = float('inf')
        closest_left = float('inf')
        closest_right = float('inf')
        closest_front_left = float('inf')
        closest_front_right = float('inf')
        closest_side_left = float('inf')
        closest_side_right = float('inf')
        lane_left = float('inf')
        lane_right = float('inf')

        front_points = []
        front_edge_rad = cone_rad
        diag_max_rad = math.radians(65.0)
        side_min_rad = math.radians(60.0)
        side_max_rad = math.radians(115.0)
        lane_min_rad = math.radians(35.0)
        lane_max_rad = math.radians(100.0)
        legacy_side_min = math.radians(25.0)
        legacy_side_max = math.radians(105.0)

        angle = msg.angle_min
        for r in msg.ranges:
            if not math.isinf(r) and not math.isnan(r) and r >= r_min:
                norm_angle = _normalize_angle(angle)
                if abs(norm_angle) <= cone_rad:
                    front_points.append((r, norm_angle))
                    if r < closest_front:
                        closest_front = r
                if legacy_side_min <= norm_angle <= legacy_side_max and r < closest_left:
                    closest_left = r
                elif -legacy_side_max <= norm_angle <= -legacy_side_min and r < closest_right:
                    closest_right = r

                if front_edge_rad < norm_angle <= diag_max_rad and r < closest_front_left:
                    closest_front_left = r
                elif -diag_max_rad <= norm_angle < -front_edge_rad and r < closest_front_right:
                    closest_front_right = r

                if side_min_rad <= norm_angle <= side_max_rad and r < closest_side_left:
                    closest_side_left = r
                elif -side_max_rad <= norm_angle <= -side_min_rad and r < closest_side_right:
                    closest_side_right = r

                if lane_min_rad <= norm_angle <= lane_max_rad and r < lane_left:
                    lane_left = r
                elif -lane_max_rad <= norm_angle <= -lane_min_rad and r < lane_right:
                    lane_right = r
            angle += msg.angle_increment

        self.min_front_obstacle_dist = closest_front
        self.min_left_sector_dist = closest_left
        self.min_right_sector_dist = closest_right
        self.min_front_left_dist = closest_front_left
        self.min_front_right_dist = closest_front_right
        self.min_side_left_dist = closest_side_left
        self.min_side_right_dist = closest_side_right
        self.left_corridor_clearance = min(lane_left, closest_side_left)
        self.right_corridor_clearance = min(lane_right, closest_side_right)

        now = time.monotonic()
        self._update_dynamic_obstacle_estimate(now, closest_front, front_points, stop_dist)

        if self.obstacle_detected:
            if closest_front > resume_dist:
                self.obstacle_detected = False
                if self.state in (self.STATE_HALTED_OBSTACLE, self.STATE_YIELDING):
                    self.get_logger().info(
                        f'Obstacle cleared ({closest_front:.2f} m > {resume_dist:.2f} m). Resuming track.'
                    )
        else:
            if closest_front <= stop_dist:
                self.obstacle_detected = True
                if self.state != self.STATE_AVOIDING:
                    dyn_tag = ' [MOVING]' if self.obs_is_dynamic else ''
                    self.get_logger().warn(
                        f'OBSTACLE DETECTED{dyn_tag} at {closest_front:.2f} m! '
                        f'(v_obs={self.obs_world_speed_filt:.2f}m/s, '
                        f'L={self.left_corridor_clearance:.2f}m, R={self.right_corridor_clearance:.2f}m)'
                    )

    def _update_dynamic_obstacle_estimate(self, now: float, closest_front: float, front_points, stop_dist: float):
        """Estimate obstacle world-frame speed to distinguish moving patrol traffic from static barriers."""
        dyn_thresh = float(self.get_parameter('dynamic_obs_speed_thresh').value)
        win_sec = float(self.get_parameter('dynamic_obs_window_sec').value)

        if not self.odom_ready or not front_points or closest_front > min(2.0, stop_dist + 0.55):
            if closest_front > stop_dist + 0.65:
                self.obs_track_history.clear()
                self.obs_world_speed_filt = 0.0
                self.obs_is_dynamic = False
            return

        cluster = [p for p in front_points if p[0] <= closest_front + 0.08]
        if not cluster:
            return
        x_loc = sum(r * math.cos(th) for r, th in cluster) / len(cluster)
        y_loc = sum(r * math.sin(th) for r, th in cluster) / len(cluster)
        cos_y = math.cos(self.current_yaw)
        sin_y = math.sin(self.current_yaw)
        wx = self.current_xy[0] + x_loc * cos_y - y_loc * sin_y
        wy = self.current_xy[1] + x_loc * sin_y + y_loc * cos_y

        self.obs_track_history.append((now, wx, wy, closest_front))
        while len(self.obs_track_history) > 2 and (now - self.obs_track_history[0][0]) > (win_sec + 0.35):
            self.obs_track_history.popleft()

        ref = None
        for sample in self.obs_track_history:
            if (now - sample[0]) >= max(0.22, 0.55 * win_sec):
                ref = sample
                break
        if ref is None:
            return

        dt_obs = max(1e-3, now - ref[0])
        world_disp = math.hypot(wx - ref[1], wy - ref[2])
        inst_speed = world_disp / dt_obs
        self.obs_world_speed_filt = 0.60 * self.obs_world_speed_filt + 0.40 * inst_speed
        self.obs_is_dynamic = bool(self.obs_world_speed_filt >= dyn_thresh)

    def odom_callback(self, msg: Odometry):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y
        q = msg.pose.pose.orientation
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self.current_yaw = math.atan2(siny_cosp, cosy_cosp)
        self.current_xy = (x, y)
        self.odom_ready = True

        if self.start_xy is None:
            self.start_xy = (x, y)
            self.last_xy = (x, y)
            self.lap_start_time = time.monotonic()
            return

        step_dist = math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        self.total_distance += step_dist
        self.last_xy = (x, y)

        dist_from_start = math.hypot(x - self.start_xy[0], y - self.start_xy[1])
        dist_this_lap = self.total_distance - self.lap_start_distance
        if dist_this_lap >= 5.0 and dist_from_start <= 0.30:
            now = time.monotonic()
            self.lap_count += 1
            self.last_lap_duration = now - self.lap_start_time
            self.lap_start_time = now
            self.lap_start_distance = self.total_distance
            self.get_logger().info(
                f'=== LAP {self.lap_count} COMPLETED in {self.last_lap_duration:.2f} s '
                f'(Lap distance: {dist_this_lap:.2f} m) ==='
            )

    def apply_slew_rate(self, v_target: float, w_target: float, dt: float):
        a_max = float(self.get_parameter('accel_linear_max').value)
        w_dot_max = float(self.get_parameter('accel_angular_max').value)

        dv_max = a_max * dt
        dw_max = w_dot_max * dt

        v_cmd = self.last_v + max(-dv_max, min(dv_max, v_target - self.last_v))
        w_cmd = self.last_w + max(-dw_max, min(dw_max, w_target - self.last_w))

        self.last_v = v_cmd
        self.last_w = w_cmd
        return v_cmd, w_cmd

    def set_state(self, new_state: str):
        if self.state != new_state:
            self.get_logger().info(f'State Transition: [{self.state}] -> [{new_state}]')
            self.state = new_state
            if new_state != self.STATE_TRACKING:
                self.integral_error = 0.0

    def publish_immediate_stop(self):
        self.last_v = 0.0
        self.last_w = 0.0
        self.pub_cmd.publish(Twist())

    def _choose_bypass_side(self):
        """
        Evaluate left and right LiDAR corridor clearances.
        Returns +1.0 (LEFT), -1.0 (RIGHT), or None if both corridors are narrower than min clearance.
        """
        min_clear = float(self.get_parameter('avoid_min_side_clearance').value)
        l_corr = self.left_corridor_clearance
        r_corr = self.right_corridor_clearance

        if max(l_corr, r_corr) < min_clear:
            return None

        l_score = 0.60 * min(l_corr, 3.0) + 0.40 * min(self.min_front_left_dist, 3.0)
        r_score = 0.60 * min(r_corr, 3.0) + 0.40 * min(self.min_front_right_dist, 3.0)
        if l_corr < min_clear:
            return -1.0
        if r_corr < min_clear:
            return 1.0
        return 1.0 if l_score >= r_score else -1.0

    def _start_obstacle_avoidance(self, now: float) -> bool:
        """Initialize adaptive LiDAR contour-following bypass on whichever side has greater clearance."""
        chosen_dir = self._choose_bypass_side()
        if chosen_dir is None:
            return False

        self.avoid_dir = chosen_dir
        side_label = 'LEFT' if self.avoid_dir > 0 else 'RIGHT'
        self.avoid_entry_yaw = self.current_yaw
        self.avoid_phase_origin = self.current_xy
        self.avoid_start_time = now
        self.avoid_phase = self.AVOID_TURN_OUT
        self.set_state(self.STATE_AVOIDING)
        self.get_logger().info(
            f'Starting Adaptive LiDAR bypass to {side_label} '
            f'(L_corr={self.left_corridor_clearance:.2f}m, R_corr={self.right_corridor_clearance:.2f}m).'
        )
        return True

    def _step_obstacle_avoidance(self, now: float, dt: float):
        """
        Execute adaptive contour-following bypass:
          TURN_OUT -> CONTOUR_OUT -> ALIGN_PASS -> CONTOUR_PASS -> ALIGN_REJOIN -> REJOIN_LINE
        Returns (v_cmd, w_cmd) or None if avoidance finished/aborted.
        """
        timeout = float(self.get_parameter('avoid_timeout_sec').value)
        cooldown = float(self.get_parameter('avoid_cooldown_sec').value)
        emerg_dist = float(self.get_parameter('avoid_emergency_dist').value)
        resume_dist = float(self.get_parameter('obstacle_resume_distance').value)

        turn_angle = float(self.get_parameter('avoid_turn_angle_rad').value)
        rejoin_angle = float(self.get_parameter('avoid_rejoin_angle_rad').value)
        lat_dist = float(self.get_parameter('avoid_lateral_dist').value)
        pass_dist = float(self.get_parameter('avoid_pass_dist').value)
        max_rejoin = float(self.get_parameter('avoid_max_rejoin_dist').value)
        avoid_v = float(self.get_parameter('avoid_speed').value)
        avoid_w = float(self.get_parameter('avoid_turn_speed').value)
        rejoin_curve_w = float(self.get_parameter('avoid_rejoin_curve_w').value)
        wall_target = float(self.get_parameter('avoid_wall_target_dist').value)
        contour_gain = float(self.get_parameter('avoid_contour_gain').value)
        pass_clear = float(self.get_parameter('avoid_pass_clear_dist').value)
        min_pass = float(self.get_parameter('avoid_min_pass_dist').value)
        outer_guard = float(self.get_parameter('avoid_outer_guard_dist').value)

        if (now - self.avoid_start_time) > timeout:
            self.get_logger().warn('Obstacle avoidance timeout reached; switching to SEARCHING.')
            self.avoid_cooldown_until = now + cooldown
            self.coast_attempted_for_loss = True
            self.last_error_sign = -self.avoid_dir
            self.search_start_time = now
            self.set_state(self.STATE_SEARCHING)
            return None

        # Emergency collision guard during straight/arc phases
        if (
            self.avoid_phase in (self.AVOID_CONTOUR_OUT, self.AVOID_CONTOUR_PASS, self.AVOID_REJOIN_LINE)
            and self.min_front_obstacle_dist < emerg_dist
        ):
            self.publish_immediate_stop()
            return 0.0, 0.0

        phase_dist = math.hypot(
            self.current_xy[0] - self.avoid_phase_origin[0],
            self.current_xy[1] - self.avoid_phase_origin[1],
        )
        inner_side_dist = self.min_side_right_dist if self.avoid_dir > 0 else self.min_side_left_dist
        inner_shoulder_dist = self.min_front_right_dist if self.avoid_dir > 0 else self.min_front_left_dist
        outer_front_dist = self.min_front_left_dist if self.avoid_dir > 0 else self.min_front_right_dist
        outer_side_dist = self.min_side_left_dist if self.avoid_dir > 0 else self.min_side_right_dist

        if self.avoid_phase == self.AVOID_TURN_OUT:
            turned_rad = _normalize_angle(self.current_yaw - self.avoid_entry_yaw) * self.avoid_dir
            front_clear = self.min_front_obstacle_dist > resume_dist
            shoulder_clear = inner_shoulder_dist > (wall_target + 0.02)
            if (turned_rad >= (turn_angle - 0.14) and front_clear and shoulder_clear) or turned_rad >= 1.55:
                self.avoid_phase = self.AVOID_CONTOUR_OUT
                self.avoid_phase_origin = self.current_xy
                return self.apply_slew_rate(avoid_v, 0.0, dt)
            if turned_rad < (turn_angle - 0.14):
                target_yaw = _normalize_angle(self.avoid_entry_yaw + self.avoid_dir * turn_angle)
                yaw_err = _normalize_angle(target_yaw - self.current_yaw)
                w_cmd = max(-avoid_w, min(avoid_w, 3.0 * yaw_err))
            else:
                # Wide obstacle corner still visible: keep rotating until front + inner shoulder clear
                w_cmd = self.avoid_dir * (0.75 * avoid_w)
            return self.apply_slew_rate(0.0, w_cmd, dt)

        if self.avoid_phase == self.AVOID_CONTOUR_OUT:
            outer_blocked = phase_dist >= 0.16 and min(outer_front_dist, outer_side_dist) < outer_guard
            width_cleared = phase_dist >= lat_dist and inner_shoulder_dist > wall_target
            max_out_reached = phase_dist >= max(0.55, 1.65 * lat_dist)
            if outer_blocked or width_cleared or max_out_reached:
                self.avoid_phase = self.AVOID_ALIGN_PASS
                return self.apply_slew_rate(0.0, 0.0, dt)
            w_out = 0.0
            if inner_shoulder_dist < wall_target * 0.85:
                w_out = self.avoid_dir * 0.35
            return self.apply_slew_rate(avoid_v, w_out, dt)

        if self.avoid_phase == self.AVOID_ALIGN_PASS:
            yaw_err = _normalize_angle(self.avoid_entry_yaw - self.current_yaw)
            if abs(yaw_err) <= 0.12:
                self.avoid_phase = self.AVOID_CONTOUR_PASS
                self.avoid_phase_origin = self.current_xy
                return self.apply_slew_rate(avoid_v, 0.0, dt)
            w_cmd = max(-avoid_w, min(avoid_w, 3.0 * yaw_err))
            return self.apply_slew_rate(0.0, w_cmd, dt)

        if self.avoid_phase == self.AVOID_CONTOUR_PASS:
            # Closed-loop side LiDAR contour-following along obstacle length
            yaw_err = _normalize_angle(self.avoid_entry_yaw - self.current_yaw)
            w_contour = 1.60 * yaw_err
            if inner_side_dist < pass_clear:
                wall_err = wall_target - inner_side_dist  # >0 too close -> steer outward (avoid_dir)
                w_wall = self.avoid_dir * max(-0.45, min(0.75, contour_gain * wall_err))
                if outer_side_dist < outer_guard and w_wall * self.avoid_dir > 0.0:
                    w_wall = 0.0
                w_contour = max(-avoid_w, min(avoid_w, w_contour + w_wall))

            # Early rejoin if curved track bends back under the robot cleanly past the obstacle
            if (
                phase_dist >= min_pass
                and inner_side_dist > pass_clear
                and inner_shoulder_dist > wall_target
                and self.min_front_obstacle_dist > resume_dist
                and self.line_detected
                and abs(self.current_error) < 0.75
            ):
                self.get_logger().info('Obstacle bypassed (early curve rejoin); resuming TRACKING!')
                self.avoid_cooldown_until = now + cooldown
                self.intersection_cooldown_until = now + 1.80
                self.coast_attempted_for_loss = False
                self.search_start_time = None
                self.set_state(self.STATE_TRACKING)
                return None

            trailing_cleared = (
                phase_dist >= min_pass
                and inner_side_dist > pass_clear
                and inner_shoulder_dist > wall_target
            )
            max_pass_cap = phase_dist >= max(1.60, 3.0 * pass_dist)
            if trailing_cleared or max_pass_cap:
                self.avoid_phase = self.AVOID_ALIGN_REJOIN
                return self.apply_slew_rate(0.0, 0.0, dt)
            return self.apply_slew_rate(avoid_v, w_contour, dt)

        if self.avoid_phase == self.AVOID_ALIGN_REJOIN:
            target_yaw = _normalize_angle(self.avoid_entry_yaw - self.avoid_dir * rejoin_angle)
            yaw_err = _normalize_angle(target_yaw - self.current_yaw)
            if abs(yaw_err) <= 0.12:
                self.avoid_phase = self.AVOID_REJOIN_LINE
                self.avoid_phase_origin = self.current_xy
                return self.apply_slew_rate(avoid_v, -self.avoid_dir * rejoin_curve_w, dt)
            w_cmd = max(-avoid_w, min(avoid_w, 3.0 * yaw_err))
            return self.apply_slew_rate(0.0, w_cmd, dt)

        if self.avoid_phase == self.AVOID_REJOIN_LINE:
            if self.line_detected and phase_dist >= 0.08:
                self.get_logger().info('Obstacle bypassed; line re-acquired!')
                self.avoid_cooldown_until = now + cooldown
                self.intersection_cooldown_until = now + 1.80
                self.coast_attempted_for_loss = False
                self.search_start_time = None
                self.set_state(self.STATE_TRACKING)
                return None
            if phase_dist >= max_rejoin:
                self.get_logger().warn('Avoidance rejoin exceeded max distance; entering SEARCHING.')
                self.avoid_cooldown_until = now + cooldown
                self.coast_attempted_for_loss = True
                self.last_error_sign = -self.avoid_dir
                self.search_start_time = now
                self.set_state(self.STATE_SEARCHING)
                return None
            return self.apply_slew_rate(avoid_v, -self.avoid_dir * rejoin_curve_w, dt)

        return self.apply_slew_rate(0.0, 0.0, dt)

    def _update_state_machine(self, now: float):
        """Evaluate transitions across TRACKING, STATION_STOP, INTERSECTION_LOCK, COASTING, SEARCHING, and STOPPED."""
        enable_inter_lock = bool(self.get_parameter('enable_intersection_lock').value)
        inter_lock_sec = float(self.get_parameter('intersection_lock_sec').value)
        inter_cooldown = float(self.get_parameter('intersection_cooldown_sec').value)

        stop_sec = float(self.get_parameter('marker_stop_sec').value)
        stop_cooldown = float(self.get_parameter('marker_stop_cooldown_sec').value)

        enable_coast = bool(self.get_parameter('enable_broken_tape_coast').value)
        coast_sec = float(self.get_parameter('coast_duration_sec').value)
        coast_max_err = float(self.get_parameter('coast_max_last_error').value)

        debounce_sec = float(self.get_parameter('lost_line_debounce_sec').value)
        search_timeout = float(self.get_parameter('search_timeout_sec').value)

        # Station Stop Marker (RED_STOP)
        if self.state == self.STATE_STATION_STOP:
            if now < self.station_stop_until:
                return
            self.station_stop_cooldown_until = now + stop_cooldown
            self.station_stop_pending = False

        if self.station_stop_pending and self.state == self.STATE_TRACKING and now >= self.station_stop_cooldown_until:
            self.station_stop_pending = False
            self.station_stop_until = now + stop_sec
            self.set_state(self.STATE_STATION_STOP)
            self.get_logger().info(f'RED_STOP marker detected! Holding at station for {stop_sec:.1f}s.')
            return

        if self.state == self.STATE_INTERSECTION_LOCK:
            min_elapsed = (now - self.intersection_lock_start) >= 0.20
            if now < self.intersection_lock_until and not (min_elapsed and not self.intersection_active and self.line_detected):
                return
            self.intersection_cooldown_until = now + inter_cooldown

        turn_bias_active = (self.marker_turn_dir is not None) and (now < self.marker_turn_until)
        if (
            enable_inter_lock
            and not turn_bias_active
            and self.state == self.STATE_TRACKING
            and self.intersection_active
            and now >= self.intersection_cooldown_until
        ):
            self.intersection_lock_start = now
            self.intersection_lock_until = now + inter_lock_sec
            self.locked_w = max(-0.25, min(0.25, 0.35 * self.last_w))
            self.set_state(self.STATE_INTERSECTION_LOCK)
            return

        if self.line_detected:
            self.coast_attempted_for_loss = False
            self.search_start_time = None
            self.set_state(self.STATE_TRACKING)
            return

        lost_elapsed = (
            (now - self.line_lost_start_time)
            if self.line_lost_start_time is not None else 0.0
        )
        if lost_elapsed < debounce_sec and self.state == self.STATE_TRACKING:
            return

        if (
            enable_coast
            and not self.coast_attempted_for_loss
            and abs(self.last_error) <= coast_max_err
        ):
            self.coast_attempted_for_loss = True
            self.coast_end_time = now + coast_sec
            self.coast_w = max(-0.20, min(0.20, 0.25 * self.last_w))
            self.set_state(self.STATE_COASTING)
            return

        if self.state == self.STATE_COASTING and now < self.coast_end_time:
            return

        if self.state == self.STATE_STOPPED and self.search_start_time is not None:
            return

        if self.state != self.STATE_SEARCHING:
            self.search_start_time = now
            self.set_state(self.STATE_SEARCHING)
        elif (now - self.search_start_time) > search_timeout:
            self.set_state(self.STATE_STOPPED)

    def _compute_tracking_targets(self, dt: float, v_min: float, v_max: float, w_max: float):
        """
        Compute (v_target, w_target) using configured control law:
          - "stanley"      : Metric heading + speed-softened cross-track control
          - "pure_pursuit" : Geometric lookahead curvature steering
          - "pid"          : Normalized error PID (also fallback if metric topics unavailable)
        """
        ctrl_mode = str(self.get_parameter('controller_mode').value).strip().lower()
        slowdown = float(self.get_parameter('curve_slowdown_gain').value)

        if ctrl_mode == 'stanley' and self.pose_error_received:
            k_head = float(self.get_parameter('stanley_k_head').value)
            k_lat = float(self.get_parameter('stanley_k_lat').value)
            k_cte = float(self.get_parameter('stanley_k_cte').value)
            v_soft = float(self.get_parameter('stanley_v_soft').value)
            k_d_cte = float(self.get_parameter('stanley_k_d_cte').value)
            use_curv = bool(self.get_parameter('enable_curvature_preview').value) and self.curvature_received
            curv_ff = float(self.get_parameter('curv_ff_gain').value)
            curv_deadband = float(self.get_parameter('curv_ff_deadband').value)
            curv_spd = float(self.get_parameter('curv_speed_gain').value)

            raw_d_cte = (self.y_cte_m - self.last_y_cte_m) / dt
            self.d_cte_filtered = 0.7 * self.d_cte_filtered + 0.3 * raw_d_cte
            self.last_y_cte_m = self.y_cte_m
            self.last_error = self.current_error

            severity = max(abs(self.current_error), 0.70 * min(1.0, abs(self.psi_rad)))
            speed_scale = max(0.0, 1.0 - slowdown * severity)
            v_err = v_min + (v_max - v_min) * speed_scale
            if use_curv:
                v_curv = v_max / (1.0 + curv_spd * abs(self.curvature_rad_m))
                v_target = max(v_min, min(v_err, v_curv))
                # Since BEV slope psi_rad already covers gentle curve feedforward, apply w_ff only on tight bends
                excess_k = max(0.0, abs(self.curvature_rad_m) - curv_deadband)
                signed_excess_k = math.copysign(excess_k, self.curvature_rad_m) if excess_k > 0.0 else 0.0
                w_ff = curv_ff * v_target * signed_excess_k
            else:
                v_target = max(v_min, min(v_max, v_err))
                w_ff = 0.0

            cross_term = math.atan2(k_cte * self.y_cte_m, max(0.05, abs(self.last_v)) + v_soft)
            w_raw = k_head * self.psi_rad + k_lat * cross_term + k_d_cte * self.d_cte_filtered + w_ff
            w_target = max(-w_max, min(w_max, w_raw))
            return v_target, w_target

        if ctrl_mode == 'pure_pursuit' and self.lookahead_valid:
            pp_gain = float(self.get_parameter('pp_gain').value)
            pp_min_v_eff = float(self.get_parameter('pp_min_v_eff').value)
            pp_slow = float(self.get_parameter('pp_curvature_slowdown').value)
            use_curv = bool(self.get_parameter('enable_curvature_preview').value) and self.curvature_received

            ld_sq = max(0.04, self.lookahead_x_m ** 2 + self.lookahead_y_m ** 2)
            kappa = (2.0 * self.lookahead_y_m) / ld_sq
            kappa_slow = max(abs(kappa), abs(self.curvature_rad_m)) if use_curv else abs(kappa)
            self.last_error = self.current_error

            v_target = max(v_min, min(v_max, v_max / (1.0 + pp_slow * kappa_slow)))
            v_eff = max(v_target, pp_min_v_eff)
            w_target = max(-w_max, min(w_max, pp_gain * v_eff * kappa))
            return v_target, w_target

        # Legacy PID controller (also safe fallback before metric topics arrive)
        kp = float(self.get_parameter('kp').value)
        ki = float(self.get_parameter('ki').value)
        kd = float(self.get_parameter('kd').value)
        i_max = float(self.get_parameter('integral_max').value)

        e = self.current_error
        self.integral_error = max(-i_max, min(i_max, self.integral_error + e * dt))
        raw_deriv = (e - self.last_error) / dt
        self.derivative_filtered = 0.7 * self.derivative_filtered + 0.3 * raw_deriv
        self.last_error = e

        w_raw = -(kp * e + ki * self.integral_error + kd * self.derivative_filtered)
        w_target = max(-w_max, min(w_max, w_raw))

        speed_scale = max(0.0, 1.0 - slowdown * abs(e))
        v_target = max(v_min, min(v_max, v_min + (v_max - v_min) * speed_scale))
        return v_target, w_target

    def control_loop(self):
        now = time.monotonic()
        dt = max(1e-3, min(0.1, now - self.last_control_time))
        self.last_control_time = now

        # 1. Sensor Watchdog: Wait until camera detector is publishing (preserve active LiDAR bypass)
        watchdog_sec = float(self.get_parameter('vision_watchdog_sec').value)
        if self.last_vision_msg_time is None or (
            self.state != self.STATE_AVOIDING and (now - self.last_vision_msg_time) > watchdog_sec
        ):
            self.set_state(self.STATE_STOPPED)
            self.publish_immediate_stop()
            self.publish_telemetry(0.0, 0.0)
            return

        # 2. Highest Priority: LiDAR Dynamic Yielding, Adaptive Bypass, or Safety Halt
        enable_avoid = bool(self.get_parameter('enable_obstacle_avoidance').value)
        enable_yield = bool(self.get_parameter('enable_dynamic_yield').value)
        dyn_thresh = float(self.get_parameter('dynamic_obs_speed_thresh').value)
        yield_static_sec = float(self.get_parameter('yield_static_confirm_sec').value)
        yield_max_sec = float(self.get_parameter('yield_max_wait_sec').value)

        if self.state == self.STATE_AVOIDING:
            out = self._step_obstacle_avoidance(now, dt)
            if out is not None:
                v_cmd, w_cmd = out
                cmd = Twist()
                cmd.linear.x = float(v_cmd)
                cmd.angular.z = float(w_cmd)
                self.pub_cmd.publish(cmd)
                self.publish_telemetry(v_cmd, w_cmd)
                return
        elif self.state == self.STATE_YIELDING:
            if self.obstacle_detected:
                if self.obs_world_speed_filt >= 0.55 * dyn_thresh:
                    self.yield_last_motion_time = now
                stalled = (now - self.yield_last_motion_time) >= yield_static_sec
                timed_out = (now - self.yield_start_time) >= yield_max_sec
                if (stalled or timed_out) and enable_avoid and self.odom_ready and now >= self.avoid_cooldown_until:
                    if self._start_obstacle_avoidance(now):
                        out = self._step_obstacle_avoidance(now, dt)
                        if out is not None:
                            v_cmd, w_cmd = out
                            cmd = Twist()
                            cmd.linear.x = float(v_cmd)
                            cmd.angular.z = float(w_cmd)
                            self.pub_cmd.publish(cmd)
                            self.publish_telemetry(v_cmd, w_cmd)
                            return
                self.publish_immediate_stop()
                self.publish_telemetry(0.0, 0.0)
                return
        elif self.obstacle_detected:
            if enable_yield and self.obs_is_dynamic:
                self.yield_start_time = now
                self.yield_last_motion_time = now
                self.set_state(self.STATE_YIELDING)
                self.publish_immediate_stop()
                self.publish_telemetry(0.0, 0.0)
                return
            if enable_avoid and self.odom_ready and now >= self.avoid_cooldown_until:
                if self._start_obstacle_avoidance(now):
                    out = self._step_obstacle_avoidance(now, dt)
                    if out is not None:
                        v_cmd, w_cmd = out
                        cmd = Twist()
                        cmd.linear.x = float(v_cmd)
                        cmd.angular.z = float(w_cmd)
                        self.pub_cmd.publish(cmd)
                        self.publish_telemetry(v_cmd, w_cmd)
                        return
            self.set_state(self.STATE_HALTED_OBSTACLE)
            self.publish_immediate_stop()
            self.publish_telemetry(0.0, 0.0)
            return

        # 3. Advance Line-Tracking State Machine
        self._update_state_machine(now)

        # 4. Compute Velocity Commands per Active State
        v_max = float(self.get_parameter('v_max').value)
        v_min = float(self.get_parameter('v_min').value)
        w_max = float(self.get_parameter('w_max').value)

        if self.state == self.STATE_TRACKING:
            v_target, w_target = self._compute_tracking_targets(dt, v_min, v_max, w_max)
            v_cmd, w_cmd = self.apply_slew_rate(v_target, w_target, dt)

        elif self.state == self.STATE_INTERSECTION_LOCK:
            v_target = max(v_min, 0.80 * v_max)
            v_cmd, w_cmd = self.apply_slew_rate(v_target, self.locked_w, dt)

        elif self.state == self.STATE_STATION_STOP:
            self.publish_immediate_stop()
            self.publish_telemetry(0.0, 0.0)
            return

        elif self.state == self.STATE_COASTING:
            coast_v = float(self.get_parameter('coast_speed').value)
            v_cmd, w_cmd = self.apply_slew_rate(coast_v, self.coast_w, dt)

        elif self.state == self.STATE_SEARCHING:
            w_search = float(self.get_parameter('search_angular_speed').value)
            w_target = -self.last_error_sign * w_search
            v_cmd, w_cmd = self.apply_slew_rate(0.0, w_target, dt)

        else:  # STATE_STOPPED
            self.publish_immediate_stop()
            self.publish_telemetry(0.0, 0.0)
            return

        cmd = Twist()
        cmd.linear.x = float(v_cmd)
        cmd.angular.z = float(w_cmd)
        self.pub_cmd.publish(cmd)
        self.publish_telemetry(v_cmd, w_cmd)

    def publish_telemetry(self, v_cmd: float, w_cmd: float):
        obs_str = (
            f'{self.min_front_obstacle_dist:.2f}m'
            if self.min_front_obstacle_dist < 10.0 else 'CLEAR'
        )
        state_str = f'{self.state}({self.avoid_phase})' if self.state == self.STATE_AVOIDING else self.state
        msg = String()
        msg.data = (
            f'state={state_str} | v={v_cmd:.2f} m/s | w={w_cmd:+.2f} rad/s | '
            f'err={self.current_error:+.3f} | obs={obs_str} | '
            f'dist={self.total_distance:.1f}m | laps={self.lap_count}'
        )
        self.pub_status.publish(msg)

        self.status_log_counter += 1
        if self.status_log_counter >= 60:
            self.status_log_counter = 0
            self.get_logger().info(msg.data)


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = MotionControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(5):
            node.publish_immediate_stop()
            time.sleep(0.03)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
