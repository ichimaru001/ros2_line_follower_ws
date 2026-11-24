#!/usr/bin/env python3
"""
ROS 2 Control & Autonomy Node: PID Motion Controller + Finite State Machine

Features:
  1. PID Angular Controller with Integral Anti-Windup and Derivative Filtering:
         w_raw = -(Kp * e + Ki * integral(e) + Kd * de/dt)
  2. Dynamic Adaptive Linear Velocity:
         v_raw = clamp(v_max * (1.0 - curve_slowdown_gain * |e|), v_min, v_max)
  3. Slew-Rate Acceleration Limiter for smooth, slip-free torque transitions.
  4. 6-State Autonomy State Machine:
       - TRACKING          : Following the line with adaptive PID control.
       - INTERSECTION_LOCK : (#3) Holds pre-crossing heading briefly across intersections.
       - COASTING          : (#4) Coasts slowly forward across short broken-tape gaps.
       - SEARCHING         : 'Last-Turn Memory' in-place rotation when line is lost.
       - HALTED_OBSTACLE   : Front LiDAR sector (+/-20 deg) detects obstacle < stop_dist.
       - STOPPED           : Fail-safe timeout after search_timeout without line.
  5. Odometry Lap Timer & Live Telemetry Publisher (/line_follower/status).
"""

import math
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, Float32, String


class MotionControllerNode(Node):
    STATE_TRACKING = 'TRACKING'
    STATE_INTERSECTION_LOCK = 'INTERSECTION_LOCK'
    STATE_COASTING = 'COASTING'
    STATE_SEARCHING = 'SEARCHING'
    STATE_HALTED_OBSTACLE = 'HALTED_OBSTACLE'
    STATE_STOPPED = 'STOPPED'

    def __init__(self):
        super().__init__('node_motion_controller')

        # PID Parameters
        self.declare_parameter('kp', 1.15)
        self.declare_parameter('ki', 0.01)
        self.declare_parameter('kd', 0.22)
        self.declare_parameter('integral_max', 0.40)

        # Velocity & Adaptive Speed Parameters
        self.declare_parameter('v_max', 0.20)
        self.declare_parameter('v_min', 0.05)
        self.declare_parameter('w_max', 1.80)
        self.declare_parameter('curve_slowdown_gain', 0.85)

        # Slew-Rate Limiters
        self.declare_parameter('accel_linear_max', 0.45)
        self.declare_parameter('accel_angular_max', 4.00)

        # Feature #3: Intersection Heading-Lock Parameters
        self.declare_parameter('enable_intersection_lock', True)
        self.declare_parameter('intersection_lock_sec', 0.45)
        self.declare_parameter('intersection_cooldown_sec', 0.60)

        # Feature #4: Broken-Tape Forward Coasting Parameters
        self.declare_parameter('enable_broken_tape_coast', True)
        self.declare_parameter('coast_duration_sec', 1.20)
        self.declare_parameter('coast_speed', 0.14)
        self.declare_parameter('coast_max_last_error', 0.45)

        # Lost-Line Recovery Parameters
        self.declare_parameter('lost_line_debounce_sec', 0.15)
        self.declare_parameter('search_angular_speed', 0.60)
        self.declare_parameter('search_timeout_sec', 3.0)

        # LiDAR Obstacle Detection Parameters
        self.declare_parameter('enable_obstacle_stop', True)
        self.declare_parameter('obstacle_front_angle_deg', 20.0)
        self.declare_parameter('obstacle_min_range', 0.08)
        self.declare_parameter('obstacle_stop_distance', 0.40)
        self.declare_parameter('obstacle_resume_distance', 0.48)

        # Internal State Variables
        self.state = self.STATE_STOPPED
        self.line_detected = False
        self.intersection_active = False
        self.current_error = 0.0
        self.last_error = 0.0
        self.last_error_sign = 1.0  # +1.0 = line right (CW), -1.0 = left (CCW)
        self.integral_error = 0.0
        self.derivative_filtered = 0.0

        self.last_vision_msg_time = None
        self.line_lost_start_time = None
        self.search_start_time = None

        # Intersection Lock State (#3)
        self.intersection_lock_start = 0.0
        self.intersection_lock_until = 0.0
        self.intersection_cooldown_until = 0.0
        self.locked_w = 0.0

        # Broken-Tape Coast State (#4)
        self.coast_end_time = 0.0
        self.coast_attempted_for_loss = False
        self.coast_w = 0.0

        # Obstacle State
        self.obstacle_detected = False
        self.min_front_obstacle_dist = float('inf')

        # Slew-rate State
        self.last_v = 0.0
        self.last_w = 0.0
        self.last_control_time = time.monotonic()

        # Odometry & Lap Timing Telemetry
        self.start_xy = None
        self.last_xy = None
        self.total_distance = 0.0
        self.lap_start_distance = 0.0
        self.lap_start_time = time.monotonic()
        self.lap_count = 0
        self.last_lap_duration = 0.0

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_status = self.create_publisher(String, '/line_follower/status', 10)

        self.create_subscription(Float32, '/line/error', self.error_callback, 10)
        self.create_subscription(Bool, '/line/detected', self.detected_callback, 10)
        self.create_subscription(Bool, '/line/intersection', self.intersection_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, sensor_qos)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        self.timer = self.create_timer(1.0 / 30.0, self.control_loop)
        self.status_log_counter = 0

        self.get_logger().info(
            'MotionControllerNode initialized (PID + Intersection Lock + Broken-Tape Coast + LiDAR Safety).'
        )

    def error_callback(self, msg: Float32):
        self.current_error = float(msg.data)
        if abs(self.current_error) > 0.03:
            self.last_error_sign = 1.0 if self.current_error >= 0.0 else -1.0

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

    def scan_callback(self, msg: LaserScan):
        if not self.get_parameter('enable_obstacle_stop').value:
            self.obstacle_detected = False
            self.min_front_obstacle_dist = float('inf')
            return

        cone_rad = math.radians(float(self.get_parameter('obstacle_front_angle_deg').value))
        r_min = float(self.get_parameter('obstacle_min_range').value)
        stop_dist = float(self.get_parameter('obstacle_stop_distance').value)
        resume_dist = float(self.get_parameter('obstacle_resume_distance').value)

        closest = float('inf')
        angle = msg.angle_min
        for r in msg.ranges:
            norm_angle = math.atan2(math.sin(angle), math.cos(angle))
            if abs(norm_angle) <= cone_rad:
                if not math.isinf(r) and not math.isnan(r) and r >= r_min:
                    if r < closest:
                        closest = r
            angle += msg.angle_increment

        self.min_front_obstacle_dist = closest

        if self.obstacle_detected:
            if closest > resume_dist:
                self.obstacle_detected = False
                self.get_logger().info(
                    f'Obstacle cleared ({closest:.2f} m > {resume_dist:.2f} m). Resuming track.'
                )
        else:
            if closest <= stop_dist:
                self.obstacle_detected = True
                self.get_logger().warn(
                    f'OBSTACLE DETECTED at {closest:.2f} m! Halting robot.'
                )

    def odom_callback(self, msg: Odometry):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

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

    def _update_state_machine(self, now: float):
        """Evaluate transitions across TRACKING, INTERSECTION_LOCK, COASTING, SEARCHING, and STOPPED."""
        enable_inter_lock = bool(self.get_parameter('enable_intersection_lock').value)
        inter_lock_sec = float(self.get_parameter('intersection_lock_sec').value)
        inter_cooldown = float(self.get_parameter('intersection_cooldown_sec').value)

        enable_coast = bool(self.get_parameter('enable_broken_tape_coast').value)
        coast_sec = float(self.get_parameter('coast_duration_sec').value)
        coast_max_err = float(self.get_parameter('coast_max_last_error').value)

        debounce_sec = float(self.get_parameter('lost_line_debounce_sec').value)
        search_timeout = float(self.get_parameter('search_timeout_sec').value)

        # Handle active Intersection Lock (#3)
        if self.state == self.STATE_INTERSECTION_LOCK:
            min_elapsed = (now - self.intersection_lock_start) >= 0.20
            if now < self.intersection_lock_until and not (min_elapsed and not self.intersection_active and self.line_detected):
                return
            self.intersection_cooldown_until = now + inter_cooldown

        if (
            enable_inter_lock
            and self.state == self.STATE_TRACKING
            and self.intersection_active
            and now >= self.intersection_cooldown_until
        ):
            self.intersection_lock_start = now
            self.intersection_lock_until = now + inter_lock_sec
            self.locked_w = max(-0.25, min(0.25, 0.35 * self.last_w))
            self.set_state(self.STATE_INTERSECTION_LOCK)
            return

        # Line is visible
        if self.line_detected:
            self.coast_attempted_for_loss = False
            self.search_start_time = None
            self.set_state(self.STATE_TRACKING)
            return

        # Line lost: evaluate debounce -> forward coast (#4) -> spin search -> stopped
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

    def control_loop(self):
        now = time.monotonic()
        dt = max(1e-3, min(0.1, now - self.last_control_time))
        self.last_control_time = now

        # 1. Highest Priority: LiDAR Obstacle Safety Halt
        if self.obstacle_detected:
            self.set_state(self.STATE_HALTED_OBSTACLE)
            self.publish_immediate_stop()
            self.publish_telemetry(0.0, 0.0)
            return

        # 2. Sensor Watchdog: Wait until camera detector is publishing
        if self.last_vision_msg_time is None or (now - self.last_vision_msg_time) > 1.0:
            self.set_state(self.STATE_STOPPED)
            self.publish_immediate_stop()
            self.publish_telemetry(0.0, 0.0)
            return

        # 3. Advance State Machine
        self._update_state_machine(now)

        # 4. Compute Velocity Commands per Active State
        v_max = float(self.get_parameter('v_max').value)
        v_min = float(self.get_parameter('v_min').value)

        if self.state == self.STATE_TRACKING:
            kp = float(self.get_parameter('kp').value)
            ki = float(self.get_parameter('ki').value)
            kd = float(self.get_parameter('kd').value)
            i_max = float(self.get_parameter('integral_max').value)
            w_max = float(self.get_parameter('w_max').value)
            slowdown = float(self.get_parameter('curve_slowdown_gain').value)

            e = self.current_error
            self.integral_error = max(-i_max, min(i_max, self.integral_error + e * dt))
            raw_deriv = (e - self.last_error) / dt
            self.derivative_filtered = 0.7 * self.derivative_filtered + 0.3 * raw_deriv
            self.last_error = e

            w_raw = -(kp * e + ki * self.integral_error + kd * self.derivative_filtered)
            w_target = max(-w_max, min(w_max, w_raw))

            speed_scale = max(0.0, 1.0 - slowdown * abs(e))
            v_target = max(v_min, min(v_max, v_min + (v_max - v_min) * speed_scale))
            v_cmd, w_cmd = self.apply_slew_rate(v_target, w_target, dt)

        elif self.state == self.STATE_INTERSECTION_LOCK:
            v_target = max(v_min, 0.80 * v_max)
            v_cmd, w_cmd = self.apply_slew_rate(v_target, self.locked_w, dt)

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
        msg = String()
        msg.data = (
            f'state={self.state} | v={v_cmd:.2f} m/s | w={w_cmd:+.2f} rad/s | '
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
