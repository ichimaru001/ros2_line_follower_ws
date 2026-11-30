#!/usr/bin/env python3
"""
ROS 2 Patrol Controller for Dynamic Moving Obstacle in track7_dynamic_obstacles.world.

Drives the /moving_obstacle planar-move entity smoothly back and forth across the
upper return straight so the line-follower robot must detect dynamic motion via LiDAR,
yield safely while traffic crosses, and resume tracking once clear.
"""

import math
import time

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry


class MovingObstacleNode(Node):
    def __init__(self):
        super().__init__('node_moving_obstacle')

        self.declare_parameter('patrol_x', 1.15)
        self.declare_parameter('patrol_y_min', 2.25)
        self.declare_parameter('patrol_y_max', 3.75)
        self.declare_parameter('patrol_speed', 0.24)
        self.declare_parameter('dwell_sec', 0.40)

        # Optional synchronized crossing trigger (used on track9/track10 to guarantee YIELDING test)
        self.declare_parameter('wait_for_robot_trigger', False)
        self.declare_parameter('trigger_x', 1.75)
        self.declare_parameter('trigger_y', 1.70)
        self.declare_parameter('trigger_radius', 0.40)
        self.declare_parameter('trigger_reset_dist', 1.40)

        self.target_idx = 1  # Start moving from y_min -> y_max
        self.dwell_until = 0.0
        self.current_xy = None
        self.robot_xy = None
        self.crossing_active = False
        self.trigger_armed = True

        self.pub_cmd = self.create_publisher(Twist, '/moving_obstacle/cmd_vel', 10)
        self.create_subscription(Odometry, '/moving_obstacle/odom', self.odom_callback, 10)
        self.create_subscription(Odometry, '/odom', self.robot_odom_callback, 10)
        self.timer = self.create_timer(0.05, self.step)

        self.get_logger().info('MovingObstacleNode active (patrolling /moving_obstacle).')

    def _sim_now(self) -> float:
        ns = self.get_clock().now().nanoseconds
        if ns > 0:
            return ns * 1e-9
        return time.monotonic()

    def odom_callback(self, msg: Odometry):
        self.current_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def robot_odom_callback(self, msg: Odometry):
        self.robot_xy = (msg.pose.pose.position.x, msg.pose.pose.position.y)

    def step(self):
        if self.current_xy is None:
            return

        now = self._sim_now()
        wait_trigger = bool(self.get_parameter('wait_for_robot_trigger').value)
        if wait_trigger:
            tx_trig = float(self.get_parameter('trigger_x').value)
            ty_trig = float(self.get_parameter('trigger_y').value)
            r_trig = float(self.get_parameter('trigger_radius').value)
            r_reset = float(self.get_parameter('trigger_reset_dist').value)
            if self.robot_xy is not None:
                d_trig = math.hypot(self.robot_xy[0] - tx_trig, self.robot_xy[1] - ty_trig)
                if not self.trigger_armed and d_trig > r_reset:
                    self.trigger_armed = True
                if self.trigger_armed and not self.crossing_active and d_trig <= r_trig:
                    self.crossing_active = True
                    self.trigger_armed = False
                    self.get_logger().info('Robot approached crossing -> triggering synchronized obstacle pass!')
            if not self.crossing_active:
                self.pub_cmd.publish(Twist())
                return

        if now < self.dwell_until:
            self.pub_cmd.publish(Twist())
            return

        tx = float(self.get_parameter('patrol_x').value)
        y_min = float(self.get_parameter('patrol_y_min').value)
        y_max = float(self.get_parameter('patrol_y_max').value)
        speed = float(self.get_parameter('patrol_speed').value)
        dwell = float(self.get_parameter('dwell_sec').value)

        ty = y_max if self.target_idx == 1 else y_min
        dx = tx - self.current_xy[0]
        dy = ty - self.current_xy[1]
        dist = math.hypot(dx, dy)

        if dist <= 0.06:
            self.target_idx = 1 - self.target_idx
            self.dwell_until = now + dwell
            if wait_trigger:
                self.crossing_active = False
            self.pub_cmd.publish(Twist())
            return

        scale = min(1.0, dist / 0.15)
        vx = max(-speed, min(speed, 1.5 * dx))
        vy = (dy / max(1e-6, abs(dy))) * speed * scale if abs(dy) > 0.02 else 0.0

        cmd = Twist()
        cmd.linear.x = float(vx)
        cmd.linear.y = float(vy)
        self.pub_cmd.publish(cmd)


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = MovingObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        for _ in range(3):
            node.pub_cmd.publish(Twist())
            time.sleep(0.02)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
