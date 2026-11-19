#!/usr/bin/env python3
"""
ROS 2 Control & Autonomy Node: PID Motion Controller + Finite State Machine

Features:
  1. PID Angular Controller with Integral Anti-Windup and Derivative Filtering:
         w_raw = -(Kp * e + Ki * integral(e) + Kd * de/dt)
  2. Dynamic Adaptive Linear Velocity:
         v_raw = clamp(v_max * (1.0 - curve_slowdown_gain * |e|), v_min, v_max)
  3. Slew-Rate Acceleration Limiter for smooth, slip-free torque transitions.
  4. 4-State Autonomy State Machine:
       - TRACKING        : Following the line with adaptive PID control.
       - SEARCHING       : 'Last-Turn Memory' in-place rotation when line is lost.
       - HALTED_OBSTACLE : Front LiDAR sector (+/-20 deg) detects obstacle < 0.45m.
       - STOPPED         : Fail-safe timeout after >3.0s without line or sensor watchdog.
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
    STATE_SEARCHING = 'SEARCHING'
    STATE_HALTED_OBSTACLE = 'HALTED_OBSTACLE'
    STATE_STOPPED = 'STOPPED'

    def __init__(self):
        super().__init__('node_motion_controller')

        # PID Parameters
        self.declare_parameter('kp', 1.35)
        self.declare_parameter('ki', 0.02)
        self.declare_parameter('kd', 0.28)
        self.declare_parameter('integral_max', 0.50)

        # Velocity & Adaptive Speed Parameters
        self.declare_parameter('v_max', 0.22)
        self.declare_parameter('v_min', 0.06)
        self.declare_parameter('w_max', 1.60)
        self.declare_parameter('curve_slowdown_gain', 0.85)

        # Slew-Rate Limiters
        self.declare_parameter('accel_linear_max', 0.45)
        self.declare_parameter('accel_angular_max', 3.50)

        # Lost-Line Recovery Parameters
        self.declare_parameter('lost_line_debounce_sec', 0.15)
        self.declare_parameter('search_angular_speed', 0.55)
        self.declare_parameter('search_timeout_sec', 3.0)

        # LiDAR Obstacle Detection Parameters
        self.declare_parameter('enable_obstacle_stop', True)
        self.declare_parameter('obstacle_front_angle_deg', 20.0)
        self.declare_parameter('obstacle_min_range', 0.10)
        self.declare_parameter('obstacle_stop_distance', 0.45)
        self.declare_parameter('obstacle_resume_distance', 0.52)

        # Internal State Variables
        self.state = self.STATE_STOPPED
        self.line_detected = False
        self.current_error = 0.0
        self.last_error = 0.0
        self.last_error_sign = 1.0  # +1.0 = line was right (turn CW), -1.0 = left (turn CCW)
        self.integral_error = 0.0
        self.derivative_filtered = 0.0

        self.last_vision_msg_time = None
        self.line_lost_start_time = None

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

        # QoS for LiDAR /scan
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )

        # Publishers & Subscribers
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_status = self.create_publisher(String, '/line_follower/status', 10)

        self.create_subscription(Float32, '/line/error', self.error_callback, 10)
        self.create_subscription(Bool, '/line/detected', self.detected_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, sensor_qos)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)

        # Control loop at 30 Hz (dt = 0.0333s)
        self.timer = self.create_timer(1.0 / 30.0, self.control_loop)
        self.status_log_counter = 0

        self.get_logger().info(
            'MotionControllerNode initialized (30 Hz PID + Adaptive Speed + LiDAR Safety).'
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
            # Normalize ray angle to [-pi, pi] where 0 is straight ahead
            norm_angle = math.atan2(math.sin(angle), math.cos(angle))
            if abs(norm_angle) <= cone_rad:
                if not math.isinf(r) and not math.isnan(r) and r >= r_min:
                    if r < closest:
                        closest = r
            angle += msg.angle_increment

        self.min_front_obstacle_dist = closest

        # Hysteresis threshold to prevent chattering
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

        # Detect lap completion when crossing within 0.30 m of start after >= 5.0 m driven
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

        # 3. Evaluate Line Presence vs Lost-Line Recovery
        debounce_sec = float(self.get_parameter('lost_line_debounce_sec').value)
        search_timeout = float(self.get_parameter('search_timeout_sec').value)

        if self.line_detected:
            self.set_state(self.STATE_TRACKING)
        else:
            lost_elapsed = (
                (now - self.line_lost_start_time)
                if self.line_lost_start_time is not None else 0.0
            )
            if lost_elapsed < debounce_sec and self.state == self.STATE_TRACKING:
                # Brief glitch debounce: keep tracking with last error
                pass
            elif lost_elapsed <= search_timeout:
                self.set_state(self.STATE_SEARCHING)
            else:
                self.set_state(self.STATE_STOPPED)

        # 4. Compute Velocity Commands per Active State
        if self.state == self.STATE_TRACKING:
            kp = float(self.get_parameter('kp').value)
            ki = float(self.get_parameter('ki').value)
            kd = float(self.get_parameter('kd').value)
            i_max = float(self.get_parameter('integral_max').value)

            v_max = float(self.get_parameter('v_max').value)
            v_min = float(self.get_parameter('v_min').value)
            w_max = float(self.get_parameter('w_max').value)
            slowdown = float(self.get_parameter('curve_slowdown_gain').value)

            e = self.current_error
            self.integral_error = max(-i_max, min(i_max, self.integral_error + e * dt))
            raw_deriv = (e - self.last_error) / dt
            self.derivative_filtered = 0.7 * self.derivative_filtered + 0.3 * raw_deriv
            self.last_error = e

            # Positive e = line on RIGHT -> turn clockwise (negative angular.z)
            w_raw = -(kp * e + ki * self.integral_error + kd * self.derivative_filtered)
            w_target = max(-w_max, min(w_max, w_raw))

            # Dynamic Adaptive Linear Speed: slows down smoothly on sharp turns
            speed_scale = max(0.0, 1.0 - slowdown * abs(e))
            v_target = max(v_min, min(v_max, v_min + (v_max - v_min) * speed_scale))

            v_cmd, w_cmd = self.apply_slew_rate(v_target, w_target, dt)

        elif self.state == self.STATE_SEARCHING:
            w_search = float(self.get_parameter('search_angular_speed').value)
            # Rotate toward the side where the line was last observed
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
        if self.status_log_counter >= 60:  # Log every 2.0 seconds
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
