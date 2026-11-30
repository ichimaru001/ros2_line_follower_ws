#!/usr/bin/env python3
"""
Automated Headless Multi-Track & Multi-Controller Benchmark Suite.

Runs Gazebo Classic headless (`gui:=false`, `use_rviz:=false`) across any subset of
tracks (track1..track10) and controllers (stanley, pure_pursuit, pid, ir_pid), monitors CSV
lap completions written by node_benchmark_logger, tears down cleanly, and generates:
  - suite_summary.csv
  - suite_report.md
  - benchmark_comparison.png (RMSE & Avg Speed comparison chart)

Usage Examples:
  ros2 run line_follower_sim benchmark_suite --model custom --tracks track8 --controllers stanley pure_pursuit pid ir_pid --laps 1
  ros2 run line_follower_sim benchmark_suite --model custom --tracks track10 --controllers stanley --laps 1
  ros2 run line_follower_sim benchmark_suite --report-only ~/ros2_line_follower_ws/benchmarks/suite_20261130_171258
"""

import argparse
import csv
import datetime
import glob
import os
import signal
import subprocess
import sys
import tempfile
import time

import yaml
from ament_index_python.packages import get_package_share_directory

DEFAULT_TRACKS = ['track1', 'track2', 'track3', 'track4', 'track5', 'track6', 'track7', 'track8', 'track9', 'track10']
DEFAULT_CONTROLLERS = ['stanley']

SUMMARY_HEADERS = [
    'track', 'controller', 'status', 'laps', 'duration_sec', 'distance_m',
    'avg_speed_mps', 'rmse_error', 'mae_error', 'max_error', 'detected_pct',
    'intersection_locks', 'coasts', 'searches', 'avoidances', 'station_stops',
    'yields', 'csv_file',
]


def _read_csv_rows(csv_path: str):
    if not os.path.isfile(csv_path):
        return []
    try:
        with open(csv_path, 'r', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def _count_completed_laps(run_dir: str, prefix: str) -> tuple:
    matches = sorted(glob.glob(os.path.join(run_dir, f'benchmark_{prefix}_*.csv')))
    if not matches:
        return 0, None
    latest = matches[-1]
    rows = _read_csv_rows(latest)
    laps = sum(1 for r in rows if r.get('record_type') == 'LAP')
    return laps, latest


def _extract_summary_row(track: str, controller: str, csv_path: str, target_laps: int):
    rows = _read_csv_rows(csv_path) if csv_path else []
    lap_rows = [r for r in rows if r.get('record_type') == 'LAP']
    total_rows = [r for r in rows if r.get('record_type') == 'TOTAL_SUMMARY']

    chosen = total_rows[-1] if total_rows else (lap_rows[-1] if lap_rows else None)
    if chosen is None:
        return {
            'track': track,
            'controller': controller,
            'status': 'FAIL_NO_DATA',
            'laps': 0,
            'duration_sec': '0.00',
            'distance_m': '0.00',
            'avg_speed_mps': '0.000',
            'rmse_error': '0.0000',
            'mae_error': '0.0000',
            'max_error': '0.0000',
            'detected_pct': '0.0',
            'intersection_locks': 0,
            'coasts': 0,
            'searches': 0,
            'avoidances': 0,
            'station_stops': 0,
            'yields': 0,
            'csv_file': os.path.basename(csv_path) if csv_path else '',
        }

    laps_done = len(lap_rows)
    if laps_done == 0:
        try:
            laps_done = int(chosen.get('lap_number', 0))
        except (TypeError, ValueError):
            laps_done = 0

    try:
        det_pct = float(chosen.get('detected_pct', 0.0))
    except (TypeError, ValueError):
        det_pct = 0.0

    passed = (laps_done >= target_laps) and (det_pct >= 80.0)
    status = 'PASS' if passed else ('PARTIAL' if float(chosen.get('distance_m', 0.0)) > 1.0 else 'FAIL')

    return {
        'track': track,
        'controller': controller,
        'status': status,
        'laps': laps_done,
        'duration_sec': chosen.get('duration_sec', '0.00'),
        'distance_m': chosen.get('distance_m', '0.00'),
        'avg_speed_mps': chosen.get('avg_speed_mps', '0.000'),
        'rmse_error': chosen.get('rmse_error', '0.0000'),
        'mae_error': chosen.get('mae_error', '0.0000'),
        'max_error': chosen.get('max_error', '0.0000'),
        'detected_pct': chosen.get('detected_pct', '0.0'),
        'intersection_locks': chosen.get('intersection_locks', 0),
        'coasts': chosen.get('coasts', 0),
        'searches': chosen.get('searches', 0),
        'avoidances': chosen.get('avoidances', 0),
        'station_stops': chosen.get('station_stops', 0),
        'yields': chosen.get('yields', 0),
        'csv_file': os.path.basename(csv_path) if csv_path else '',
    }


def _kill_process_group(proc: subprocess.Popen, timeout_sigint: float = 10.0):
    if proc.poll() is not None:
        return
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return

    try:
        os.killpg(pgid, signal.SIGINT)
        deadline = time.monotonic() + timeout_sigint
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            time.sleep(0.25)
    except OSError:
        pass

    if proc.poll() is None:
        try:
            os.killpg(pgid, signal.SIGTERM)
            time.sleep(2.0)
        except OSError:
            pass

    if proc.poll() is None:
        try:
            os.killpg(pgid, signal.SIGKILL)
        except OSError:
            pass

    # Ensure gzserver has exited cleanly before next world launch
    subprocess.run(['pkill', '-f', 'gzserver'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(['pkill', '-f', 'gzclient'], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.5)


def run_single_benchmark(
    track: str,
    controller: str,
    model: str,
    target_laps: int,
    timeout_sec: float,
    suite_dir: str,
    base_params: dict,
    color_preset: str = 'auto',
):
    run_label = f'{track}_{controller}'
    params = yaml.safe_load(yaml.safe_dump(base_params))

    params.setdefault('node_line_detector', {}).setdefault('ros__parameters', {})
    params['node_line_detector']['ros__parameters']['publish_debug_image'] = False
    params['node_line_detector']['ros__parameters']['enable_rviz_markers'] = False

    params.setdefault('node_ir_array', {}).setdefault('ros__parameters', {})
    params['node_ir_array']['ros__parameters']['publish_debug_image'] = False
    params['node_ir_array']['ros__parameters']['enable_rviz_markers'] = False

    params.setdefault('node_motion_controller', {}).setdefault('ros__parameters', {})
    params['node_motion_controller']['ros__parameters']['controller_mode'] = controller
    params['node_motion_controller']['ros__parameters']['enable_rviz_markers'] = False

    params.setdefault('node_benchmark_logger', {}).setdefault('ros__parameters', {})
    params['node_benchmark_logger']['ros__parameters']['track_name'] = track
    params['node_benchmark_logger']['ros__parameters']['run_label'] = run_label
    params['node_benchmark_logger']['ros__parameters']['output_dir'] = suite_dir
    params['node_benchmark_logger']['ros__parameters']['save_csv'] = True

    with tempfile.NamedTemporaryFile('w', suffix='.yaml', delete=False, encoding='utf-8') as tf:
        yaml.safe_dump(params, tf, sort_keys=False)
        temp_params_path = tf.name

    log_path = os.path.join(suite_dir, f'launch_{run_label}.log')
    cmd = [
        'ros2', 'launch', 'line_follower_sim', 'full_demo.launch.py',
        f'track:={track}',
        f'model:={model}',
        f'color_preset:={color_preset}',
        'gui:=false',
        'use_rviz:=false',
        'enable_benchmark:=true',
        f'params_file:={temp_params_path}',
    ]

    print(f'\n[SUITE] Starting {track} ({controller}) | target_laps={target_laps} | timeout={timeout_sec:.0f}s ...')
    start_t = time.monotonic()
    csv_path = None

    with open(log_path, 'w', encoding='utf-8') as logf:
        proc = subprocess.Popen(
            cmd,
            stdout=logf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            while True:
                elapsed = time.monotonic() - start_t
                laps_done, found_csv = _count_completed_laps(suite_dir, run_label)
                if found_csv:
                    csv_path = found_csv

                if laps_done >= target_laps:
                    print(f'[SUITE] {run_label}: completed {laps_done}/{target_laps} lap(s) in {elapsed:.1f}s.')
                    time.sleep(0.5)
                    break

                if elapsed >= timeout_sec:
                    print(f'[SUITE] {run_label}: timeout ({timeout_sec:.0f}s) reached at {laps_done} lap(s).')
                    break

                if proc.poll() is not None:
                    print(f'[SUITE] {run_label}: launch exited early (code={proc.returncode}).')
                    break

                time.sleep(1.0)
        finally:
            _kill_process_group(proc)
            try:
                os.unlink(temp_params_path)
            except OSError:
                pass

    # Re-read latest CSV after SIGINT flush (TOTAL_SUMMARY is written on shutdown)
    _, final_csv = _count_completed_laps(suite_dir, run_label)
    if final_csv:
        csv_path = final_csv
    row = _extract_summary_row(track, controller, csv_path, target_laps)
    print(
        f'[SUITE] Result {run_label}: status={row["status"]} | laps={row["laps"]} | '
        f'dist={row["distance_m"]}m | v_avg={row["avg_speed_mps"]}m/s | '
        f'RMSE={row["rmse_error"]} | avoids={row["avoidances"]} | yields={row["yields"]}'
    )
    return row


def generate_report(summary_rows: list, out_dir: str, make_plots: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    summary_csv = os.path.join(out_dir, 'suite_summary.csv')
    with open(summary_csv, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_HEADERS)
        writer.writeheader()
        writer.writerows(summary_rows)

    md_path = os.path.join(out_dir, 'suite_report.md')
    lines = [
        '# Automated Line Follower Benchmark Suite Report',
        '',
        f'Generated: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}',
        '',
        '| Track | Controller | Status | Laps | Duration (s) | Dist (m) | Avg Speed (m/s) | RMSE | MAE | Max Err | Det (%) | Locks | Coasts | Searches | Avoids | Stops | Yields |',
        '| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |',
    ]
    for r in summary_rows:
        lines.append(
            f'| {r["track"]} | {r["controller"]} | {r["status"]} | {r["laps"]} | '
            f'{r["duration_sec"]} | {r["distance_m"]} | {r["avg_speed_mps"]} | '
            f'{r["rmse_error"]} | {r["mae_error"]} | {r["max_error"]} | '
            f'{r["detected_pct"]} | {r["intersection_locks"]} | {r["coasts"]} | '
            f'{r["searches"]} | {r["avoidances"]} | {r["station_stops"]} | {r["yields"]} |'
        )
    with open(md_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')

    plot_path = None
    if make_plots and summary_rows:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            labels = [f'{r["track"]}\n({r["controller"]})' for r in summary_rows]
            rmses = [float(r['rmse_error']) for r in summary_rows]
            maes = [float(r['mae_error']) for r in summary_rows]
            max_errs = [float(r['max_error']) for r in summary_rows]
            det_pcts = [float(r['detected_pct']) for r in summary_rows]
            speeds = [float(r['avg_speed_mps']) for r in summary_rows]
            durations = [float(r['duration_sec']) for r in summary_rows]
            avoids = [int(r['avoidances']) for r in summary_rows]
            yields = [int(r['yields']) for r in summary_rows]
            coasts = [int(r['coasts']) for r in summary_rows]
            searches = [int(r['searches']) for r in summary_rows]
            colors = ['#2ca02c' if r['status'] == 'PASS' else '#d62728' for r in summary_rows]

            fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(
                2, 2, figsize=(max(11, len(labels) * 1.9), 8.5), sharex=True
            )
            x = list(range(len(labels)))
            w = 0.36

            # 1. Tracking RMSE & MAE
            ax1.bar([xi - w / 2 for xi in x], rmses, width=w, color=colors, alpha=0.88, label='RMSE')
            ax1.bar([xi + w / 2 for xi in x], maes, width=w, color='#9467bd', alpha=0.80, label='MAE')
            ax1.set_ylabel('Normalized Error')
            ax1.set_title('Tracking Accuracy (RMSE vs MAE)')
            ax1.legend(loc='upper right', fontsize=8)
            ax1.grid(axis='y', linestyle='--', alpha=0.4)

            # 2. Peak Error & Detection Rate
            ax2.bar(x, max_errs, width=0.45, color='#ff7f0e', alpha=0.85, label='Max Err')
            ax2.set_ylabel('Peak |Error| (norm)')
            ax2.set_title('Peak Error & Line Detection (%)')
            ax2.grid(axis='y', linestyle='--', alpha=0.4)
            ax2b = ax2.twinx()
            ax2b.plot(x, det_pcts, color='#17becf', marker='o', linewidth=2, label='Det %')
            ax2b.set_ylim(0, 108)
            ax2b.set_ylabel('Detection (%)')

            # 3. Average Speed & Lap Duration
            ax3.bar(x, speeds, width=0.45, color='#1f77b4', alpha=0.85, label='Avg Speed (m/s)')
            ax3.set_ylabel('Avg Speed (m/s)')
            ax3.set_title('Speed vs Lap Duration')
            ax3.grid(axis='y', linestyle='--', alpha=0.4)
            ax3b = ax3.twinx()
            ax3b.plot(x, durations, color='#34495e', marker='s', linewidth=1.8, linestyle='--', label='Duration (s)')
            ax3b.set_ylabel('Duration (s)')

            # 4. Autonomy Event Counts
            ax4.bar([xi - 0.30 for xi in x], avoids, width=0.18, color='#00bcd4', label='Avoids')
            ax4.bar([xi - 0.10 for xi in x], yields, width=0.18, color='#e91e63', label='Yields')
            ax4.bar([xi + 0.10 for xi in x], coasts, width=0.18, color='#ffc107', label='Coasts')
            ax4.bar([xi + 0.30 for xi in x], searches, width=0.18, color='#795548', label='Searches')
            ax4.set_ylabel('Event Count')
            ax4.set_title('Autonomy Events (Avoid / Yield / Coast / Search)')
            ax4.legend(loc='upper right', fontsize=8)
            ax4.grid(axis='y', linestyle='--', alpha=0.4)

            for ax in (ax3, ax4):
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=15, ha='right')

            fig.suptitle('Line Follower Multi-Metric Benchmark Comparison', fontsize=13, fontweight='bold')
            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plot_path = os.path.join(out_dir, 'benchmark_comparison.png')
            plt.savefig(plot_path, dpi=150)
            plt.close(fig)
        except Exception as exc:
            print(f'[SUITE] Warning: plot generation skipped ({exc}).')

    return summary_csv, md_path, plot_path


def _rebuild_report_from_dir(target_dir: str, target_laps: int, make_plots: bool):
    csvs = sorted(glob.glob(os.path.join(target_dir, 'benchmark_*.csv')))
    rows = []
    for path in csvs:
        if os.path.basename(path) == 'suite_summary.csv':
            continue
        raw = _read_csv_rows(path)
        if not raw:
            continue
        track = raw[0].get('track', 'unspecified')
        base = os.path.basename(path)
        ctrl = 'stanley'
        for c in ('pure_pursuit', 'stanley', 'ir_pid', 'pid'):
            if f'_{c}_' in base:
                ctrl = c
                break
        rows.append(_extract_summary_row(track, ctrl, path, target_laps))
    return generate_report(rows, target_dir, make_plots=make_plots)


def main(args=None):
    parser = argparse.ArgumentParser(description='Automated Headless ROS 2 Line Follower Benchmark Suite')
    parser.add_argument('--tracks', nargs='+', default=DEFAULT_TRACKS, help='Tracks to run (e.g. track1 track8)')
    parser.add_argument('--controllers', nargs='+', default=DEFAULT_CONTROLLERS, help='Controllers: stanley pure_pursuit pid ir_pid')
    parser.add_argument('--model', default='burger', help='Robot model: burger, waffle_pi, or custom')
    parser.add_argument('--color-preset', default='auto', help='Color preset: auto, yellow, black, or custom')
    parser.add_argument('--laps', type=int, default=1, help='Target laps per benchmark run')
    parser.add_argument('--timeout', type=float, default=320.0, help='Wall-clock timeout per run (sec)')
    parser.add_argument('--out-dir', default='', help='Output directory for suite artifacts')
    parser.add_argument('--no-plots', action='store_true', help='Skip matplotlib PNG generation')
    parser.add_argument('--report-only', default='', help='Rebuild report & plot from existing CSV directory')
    parsed = parser.parse_args(args)

    if parsed.report_only:
        target = os.path.expanduser(parsed.report_only)
        s_csv, md_p, plt_p = _rebuild_report_from_dir(target, parsed.laps, not parsed.no_plots)
        print(f'[SUITE] Report rebuilt:\n  CSV: {s_csv}\n  MD : {md_p}\n  PNG: {plt_p}')
        return

    pkg_share = get_package_share_directory('line_follower_sim')
    params_path = os.path.join(pkg_share, 'config', 'params.yaml')
    with open(params_path, 'r', encoding='utf-8') as f:
        base_params = yaml.safe_load(f)

    stamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
    suite_dir = os.path.expanduser(parsed.out_dir) if parsed.out_dir else os.path.expanduser(
        f'~/ros2_line_follower_ws/benchmarks/suite_{stamp}'
    )
    os.makedirs(suite_dir, exist_ok=True)

    summary_rows = []
    for track in parsed.tracks:
        for ctrl in parsed.controllers:
            row = run_single_benchmark(
                track=track,
                controller=ctrl,
                model=parsed.model,
                target_laps=parsed.laps,
                timeout_sec=parsed.timeout,
                suite_dir=suite_dir,
                base_params=base_params,
                color_preset=parsed.color_preset,
            )
            summary_rows.append(row)

    s_csv, md_p, plt_p = generate_report(summary_rows, suite_dir, make_plots=not parsed.no_plots)
    print(f'\n[SUITE] All runs complete!\n  Summary CSV: {s_csv}\n  Report MD  : {md_p}')
    if plt_p:
        print(f'  Chart PNG  : {plt_p}')


if __name__ == '__main__':
    main()
