#!/usr/bin/env python3
"""
ROS 2 Evaluation Node: Automated Lap Benchmark & Telemetry Logger

Responsibilities:
  1. Subscribes to /odom, /line/error, /line/detected, and /line_follower/status.
  2. Tracks per-lap and cumulative performance metrics:
       - Lap completion count, lap duration (s), driven distance (m), avg speed (m/s)
       - Lateral error RMSE, MAE, and peak |error| during TRACKING
       - Line-detection percentage across vision frames
       - Event counts for INTERSECTION_LOCK, COASTING, SEARCHING, and AVOIDING
  3. Publishes live formatted metrics to /line_follower/benchmark every 2.0s.
  4. Exports a CSV report automatically to ~/ros2_line_follower_ws/benchmarks/
     on each completed lap and on clean shutdown.
"""

import csv
import datetime
import math
import os
import re
import time

import rclpy
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32, String


class BenchmarkLoggerNode(Node):
    CSV_HEADERS = [
        'track', 'record_type', 'lap_number', 'duration_sec', 'distance_m',
        'avg_speed_mps', 'rmse_error', 'mae_error', 'max_error',
        'detected_pct', 'intersection_locks', 'coasts', 'searches',
        'avoidances', 'station_stops', 'yields'
    ]

    def __init__(self):
        super().__init__('node_benchmark_logger')

        default_dir = os.path.expanduser('~/ros2_line_follower_ws/benchmarks')
        self.declare_parameter('track_name', 'unspecified')
        self.declare_parameter('run_label', 'line_follower_run')
        self.declare_parameter('output_dir', default_dir)
        self.declare_parameter('min_lap_distance', 5.0)
        self.declare_parameter('lap_radius', 0.35)
        self.declare_parameter('save_csv', True)

        self.track_name = str(self.get_parameter('track_name').value).strip() or 'unspecified'
        raw_label = str(self.get_parameter('run_label').value).strip()
        if (not raw_label or raw_label == 'line_follower_run') and self.track_name != 'unspecified':
            self.run_label = self.track_name
        else:
            self.run_label = raw_label or 'run'
        self.output_dir = str(self.get_parameter('output_dir').value)
        self.save_csv = bool(self.get_parameter('save_csv').value)

        stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
        self.csv_path = os.path.join(self.output_dir, f'benchmark_{self.run_label}_{stamp}.csv')
        self.lap_rows = []

        # Odometry & Timing State
        self.start_xy = None
        self.last_xy = None
        self.total_distance = 0.0
        self.run_start_time = time.monotonic()

        # Current Lap Accumulators
        self.lap_count = 0
        self.lap_start_time = self.run_start_time
        self.lap_start_distance = 0.0
        self.lap_stats = self._new_bucket()
        self.total_stats = self._new_bucket()

        # State tracking
        self.current_state = 'UNKNOWN'

        self.pub_benchmark = self.create_publisher(String, '/line_follower/benchmark', 10)
        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(Float32, '/line/error', self.error_callback, 10)
        self.create_subscription(Bool, '/line/detected', self.detected_callback, 10)
        self.create_subscription(String, '/line_follower/status', self.status_callback, 10)

        self.timer = self.create_timer(2.0, self.publish_summary)
        self.get_logger().info(
            f'BenchmarkLoggerNode started. Publishing /line_follower/benchmark | CSV: {self.csv_path}'
        )

    @staticmethod
    def _new_bucket():
        return {
            'err_sq_sum': 0.0,
            'err_abs_sum': 0.0,
            'err_max': 0.0,
            'err_count': 0,
            'det_true': 0,
            'det_total': 0,
            'inter_locks': 0,
            'coasts': 0,
            'searches': 0,
            'avoidances': 0,
            'station_stops': 0,
            'yields': 0,
        }

    def status_callback(self, msg: String):
        m = re.search(r'state=([A-Z_]+)', msg.data)
        if not m:
            return
        new_state = m.group(1)
        if new_state != self.current_state:
            self.current_state = new_state
            key_map = {
                'INTERSECTION_LOCK': 'inter_locks',
                'COASTING': 'coasts',
                'SEARCHING': 'searches',
                'AVOIDING': 'avoidances',
                'STATION_STOP': 'station_stops',
                'YIELDING': 'yields',
            }
            stat_key = key_map.get(new_state)
            if stat_key:
                self.lap_stats[stat_key] += 1
                self.total_stats[stat_key] += 1

    def detected_callback(self, msg: Bool):
        if self.current_state == 'AVOIDING':
            return
        for bucket in (self.lap_stats, self.total_stats):
            bucket['det_total'] += 1
            if msg.data:
                bucket['det_true'] += 1

    def error_callback(self, msg: Float32):
        if self.current_state not in ('TRACKING', 'UNKNOWN'):
            return
        val = abs(float(msg.data))
        for bucket in (self.lap_stats, self.total_stats):
            bucket['err_sq_sum'] += val * val
            bucket['err_abs_sum'] += val
            if val > bucket['err_max']:
                bucket['err_max'] = val
            bucket['err_count'] += 1

    def odom_callback(self, msg: Odometry):
        x = msg.pose.pose.position.x
        y = msg.pose.pose.position.y

        if self.start_xy is None:
            self.start_xy = (x, y)
            self.last_xy = (x, y)
            self.run_start_time = time.monotonic()
            self.lap_start_time = self.run_start_time
            return

        step = math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        self.total_distance += step
        self.last_xy = (x, y)

        min_lap_dist = float(self.get_parameter('min_lap_distance').value)
        lap_radius = float(self.get_parameter('lap_radius').value)
        lap_dist = self.total_distance - self.lap_start_distance
        dist_start = math.hypot(x - self.start_xy[0], y - self.start_xy[1])

        if lap_dist >= min_lap_dist and dist_start <= lap_radius:
            now = time.monotonic()
            self.lap_count += 1
            dur = max(1e-3, now - self.lap_start_time)
            row = self._build_row('LAP', self.lap_count, dur, lap_dist, self.lap_stats)
            self.lap_rows.append(row)
            self.get_logger().info(
                f'[BENCHMARK LAP {self.lap_count}] time={dur:.2f}s | dist={lap_dist:.2f}m | '
                f'v_avg={row["avg_speed_mps"]} m/s | RMSE={row["rmse_error"]} | '
                f'locks={row["intersection_locks"]} | coasts={row["coasts"]} | '
                f'searches={row["searches"]} | avoids={row["avoidances"]}'
            )
            self.lap_start_time = now
            self.lap_start_distance = self.total_distance
            self.lap_stats = self._new_bucket()
            self.flush_csv(include_total=False)

    def _build_row(self, record_type: str, lap_num: int, dur: float, dist: float, bucket: dict):
        n_err = max(1, bucket['err_count'])
        n_det = max(1, bucket['det_total'])
        rmse = math.sqrt(bucket['err_sq_sum'] / n_err)
        mae = bucket['err_abs_sum'] / n_err
        det_pct = 100.0 * bucket['det_true'] / n_det if bucket['det_total'] > 0 else 0.0
        avg_v = dist / max(1e-3, dur)
        return {
            'track': self.track_name,
            'record_type': record_type,
            'lap_number': lap_num,
            'duration_sec': f'{dur:.2f}',
            'distance_m': f'{dist:.2f}',
            'avg_speed_mps': f'{avg_v:.3f}',
            'rmse_error': f'{rmse:.4f}',
            'mae_error': f'{mae:.4f}',
            'max_error': f'{bucket["err_max"]:.4f}',
            'detected_pct': f'{det_pct:.1f}',
            'intersection_locks': bucket['inter_locks'],
            'coasts': bucket['coasts'],
            'searches': bucket['searches'],
            'avoidances': bucket['avoidances'],
            'station_stops': bucket['station_stops'],
            'yields': bucket['yields'],
        }

    def publish_summary(self):
        dur = max(1e-3, time.monotonic() - self.run_start_time)
        row = self._build_row('LIVE', self.lap_count, dur, self.total_distance, self.total_stats)
        msg = String()
        msg.data = (
            f'track={self.track_name} | laps={self.lap_count} | dist={row["distance_m"]}m | '
            f'v_avg={row["avg_speed_mps"]}m/s | RMSE={row["rmse_error"]} | MAE={row["mae_error"]} | '
            f'det={row["detected_pct"]}% | locks={row["intersection_locks"]} coasts={row["coasts"]} '
            f'searches={row["searches"]} avoids={row["avoidances"]} stops={row["station_stops"]} '
            f'yields={row["yields"]}'
        )
        self.pub_benchmark.publish(msg)

    def flush_csv(self, include_total: bool = True):
        if not self.save_csv:
            return
        try:
            os.makedirs(self.output_dir, exist_ok=True)
            rows = list(self.lap_rows)
            if include_total:
                dur = max(1e-3, time.monotonic() - self.run_start_time)
                rows.append(self._build_row('TOTAL_SUMMARY', self.lap_count, dur, self.total_distance, self.total_stats))
            with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=self.CSV_HEADERS)
                writer.writeheader()
                writer.writerows(rows)
        except OSError as exc:
            self.get_logger().warn(f'Failed writing benchmark CSV: {exc}')


def main(args=None):
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = BenchmarkLoggerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.flush_csv(include_total=True)
        dur = max(1e-3, time.monotonic() - node.run_start_time)
        summary = node._build_row('TOTAL_SUMMARY', node.lap_count, dur, node.total_distance, node.total_stats)
        node.get_logger().info(
            f'=== FINAL BENCHMARK SUMMARY ({node.csv_path}) === '
            f'laps={summary["lap_number"]} | dist={summary["distance_m"]}m | '
            f'v_avg={summary["avg_speed_mps"]}m/s | RMSE={summary["rmse_error"]} | '
            f'MAE={summary["mae_error"]} | det={summary["detected_pct"]}% | '
            f'locks={summary["intersection_locks"]} | coasts={summary["coasts"]} | '
            f'searches={summary["searches"]} | avoids={summary["avoidances"]}'
        )
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
