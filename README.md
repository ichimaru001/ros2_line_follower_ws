# ROS 2 Autonomous Line Follower Simulation (`line_follower_sim`)

A modular **ROS 2 Humble** autonomous line-following simulation built in **Gazebo Classic 11** and **RViz2**, featuring a **custom Autodesk Fusion 360 differential-drive robot** (`custom_linefollower`, alongside `turtlebot3_burger` and `turtlebot3_waffle_pi`), **Bird's-Eye View (BEV) Inverse Perspective Mapping**, **Shadow-Invariant Black-Hat (`BLACK+SI`)** perception, an **8-Channel Virtual IR Reflectance Array**, a **9-State Autonomy Machine**, **Dynamic Moving-Obstacle Yielding**, **Adaptive Contour-Following LiDAR Bypass**, **10 Progressive Tracks (`track1`–`track10`)**, and an **Automated Multi-Metric Benchmark Suite**.

---

## 1. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────────────────┐
│                                 GAZEBO CLASSIC 11 SIMULATION WORLD                              │
│                                                                                                 │
│  • Tracks 1–7 (Yellow on Asphalt): Simple oval -> Extreme chicanes -> Labyrinth -> Junctions    │
│  • Tracks 8–10 (Black on White)  : Shadow gantries, glare spots, Y-fork, X-crossing, obstacles  │
│  • Robot Models                  : custom_linefollower (11 Fusion STLs), burger, waffle_pi      │
│  • Obstacles                     : Static U-barriers & synchronized moving block (Tracks 7/9/10)│
└───────┬───────────────────────────┬───────────────────────────┬─────────────────────────────▲───┘
        │ /camera/image_raw (30 Hz) │ /ir_bar/image_raw (30 Hz) │ /scan (360° LiDAR, 8 Hz)    │ /cmd_vel
        ▼                           ▼                           │ /odom (Diff-Drive Odometry) │ (Twist)
┌───────────────────────────┐ ┌───────────────────────────┐     │                             │
│    node_line_detector     │ │       node_ir_array       │     ▼                             │
├───────────────────────────┤ ├───────────────────────────┤ ┌─────────────────────────────────┴───┐
│ • Yellow HSV + BLACK+SI   │ │ • 8-CH downward IR bins   │ │       node_motion_controller        │
│   Black-Hat morphology    │ │   across 0.160 m span     │ ├─────────────────────────────────────┤
│ • BEV IPM (500 px/m) +    │ │ • Threshold = 0.52        │ │ • 4 Steering Laws:                  │
│   6-slice contour lock    │ │ • Normalized centroid     │ │   stanley | pure_pursuit | pid |    │
│ • Quadratic curve fit     │ │   error e_IR in [-1, +1]  │ │   ir_pid                            │
│   y(x) = a*x^2 + b*x + c  │ └─────────────┬─────────────┘ │ • Curvature preview + Slew limiter  │
│ • Junction Color Markers  │               │ /ir_bar/*     │ • 9-State Autonomy FSM:             │
│   (Green/Blue/Red)        ├───────────────┴──────────────►│   TRACKING, INTERSECTION_LOCK,      │
└───────┬───────────────────┘                               │   STATION_STOP, COASTING, YIELDING, │
        │ /line/debug_image + /line/bev_markers             │   AVOIDING (6-phase bypass),          │
        ▼                                                   │   SEARCHING, HALTED_OBSTACLE, STOPPED │
┌─────────────────────────────────────────────────────────┐ └───────────────────┬─────────────────┘
│                 RViz2 Dual HUD & 3D Overlays            │                     │ /line_follower/
│  • Line Detector HUD (with live CTE sparkline)          │                     ▼ status + /odom
│  • IR Sensor Bar HUD + 8 glowing 3D IR LED markers      │ ┌─────────────────────────────────────┐
│  • Pink BEV curve, orange lookahead, LaserScan, cyan    │ │ node_benchmark_logger & Suite Runner│
│    driven path                                          │ │  • CSV metrics + suite_report.md +  │
└─────────────────────────────────────────────────────────┘ │    2x2 PNG comparison plots         │
                                                            └─────────────────────────────────────┘
```

---

## 2. Custom Fusion 360 Robot & Supported Platforms

Pass `model:=custom`, `model:=burger` (default), or `model:=waffle_pi` to any launch file:

| Robot Option | Source Model | Key Physical & Sensor Configuration |
| :--- | :--- | :--- |
| `custom` | Fusion 360 `custom_linefollower` (`11` binary STLs, `1.072 kg`) | Wheel track `0.1180 m`, wheel dia `0.0340 m`; Front Camera (`x=0.125 m, z=0.050 m, pitch=0.5236 rad, 640x480, hfov=1.320 rad`); Overhead Virtual IR Camera (`160x32, hfov=2.05 rad`); 360° `hls_lfcd_lds` LiDAR (`8 Hz`); IMU (`200 Hz`). Launch automatically loads matched camera/IR/Stanley parameters. |
| `burger` | `turtlebot3_burger_linefollower` | Compact round differential drive with tilted front camera (`28°`), downward virtual IR sensor, and 360° LDS-01 LiDAR. |
| `waffle_pi` | `turtlebot3_waffle_pi_linefollower` | Wide TurtleBot3 frame with tilted front camera (`28°`), virtual IR sensor, and 360° LiDAR. |

---

## 3. Progressive 10-Track Arena Suite (`track1`–`track10`)

| Track Argument | World File | Surface / Line | Course Challenges & Verification Target |
| :--- | :--- | :--- | :--- |
| `track1` | `track1_simple.world` | Yellow on asphalt | Smooth closed oval calibration loop |
| `track2` | `track2_circuit.world` | Yellow on asphalt | S-curves, 90° bends, adaptive speed slowdown |
| `track3` | `track3_extreme.world` | Yellow on asphalt | Sharp hairpins & tight chicanes |
| `track4` | `track4_hyper_extreme.world` | Yellow on asphalt | High-curvature continuous slalom stability |
| `track5` | `track5_labyrinth.world` | Yellow on asphalt | Self-crossing diamond intersections (`INTERSECTION_LOCK`) |
| `track6` | `track6_junctions.world` | Yellow + Color Markers | Forks with Green (`Left`), Blue (`Right`), and Red (`3.0 s Stop`) markers |
| `track7` | `track7_dynamic_obstacles.world` | Yellow on asphalt | Static U-barriers + moving obstacle bypass (`AVOIDING`) |
| `track8` | `track8_white_arena.world` | Black on white | S-chicane, dark gantry shadow & spotlight glare (`BLACK+SI`) |
| `track9` | `track9_white_competition.world` | Black on white | Unified finals: gantry shadow + glare + curved dashed gap + static box + synchronized crossing purple block |
| `track10` | `track10_gauntlet.world` | Black on white + Color Markers | **6-Intersection Championship Gauntlet (`41.8 m`)**: 6x `90°` crossings (`12` passes), 2 shadow gantries, 2 glare spots, right & left static LiDAR bypasses, `GREEN_LEFT` Y-fork, curved dashed-tape gap, synchronized moving block (`YIELDING`), and `RED_STOP` (`3.0 s`) |

---

## 4. Directory Structure

```
~/ros2_line_follower_ws/
├── README.md
├── .gitignore
├── scripts/
│   └── install_ros2_humble_deps.sh               # Ubuntu 22.04 ROS 2 Humble + Gazebo + OpenCV setup
├── benchmarks/                                   # Saved per-lap CSVs, suite_report.md, 2x2 PNG charts
└── src/
    └── line_follower_sim/
        ├── package.xml
        ├── setup.py
        ├── setup.cfg
        ├── config/
        │   ├── params.yaml                       # Master parameters (HSV/BLACK+SI, BEV, IR bar, controllers, LiDAR)
        │   └── line_follower.rviz                # RViz2 Dual HUD + 3D markers layout
        ├── launch/
        │   ├── simulation.launch.py              # Gazebo (127.0.0.1 loopback, clean paths, paused spawn sync) + mover
        │   ├── line_follower.launch.py           # Detector + 8-CH IR bar + Controller + Benchmark Logger + RViz2
        │   └── full_demo.launch.py               # All-in-one launcher (model, track, color_preset, gui, use_rviz)
        ├── line_follower_sim/
        │   ├── node_line_detector.py             # HSV / BLACK+SI + BEV IPM + quadratic fit + markers + sparkline HUD
        │   ├── node_ir_array.py                  # Virtual 8-channel downward IR array + 3D LED markers
        │   ├── node_motion_controller.py         # 9-state FSM + Stanley/Pure Pursuit/PID/IR-PID + Yield + LiDAR Bypass
        │   ├── node_moving_obstacle.py           # Patrol & synchronized robot-triggered obstacle mover
        │   ├── node_benchmark_logger.py          # Odometry lap counter, RMSE/MAE/Det% telemetry & CSV export
        │   ├── benchmark_suite.py                # Automated multi-track/multi-controller headless benchmark runner
        │   └── calibrate_hsv.py                  # Interactive OpenCV HSV threshold calibrator
        ├── models/
        │   ├── custom_linefollower/              # Fusion 360 SDF + 11 STL meshes in meshes/
        │   ├── turtlebot3_burger_linefollower/
        │   └── turtlebot3_waffle_pi_linefollower/
        ├── urdf/
        │   ├── custom_linefollower.urdf
        │   ├── turtlebot3_burger_tilted.urdf
        │   └── turtlebot3_waffle_pi_tilted.urdf
        ├── worlds/
        │   └── track1_simple.world .. track10_gauntlet.world
        └── test/
            ├── test_models_and_worlds.py
            └── test_perception_and_control.py
```

---

## 5. Prerequisites & Build Instructions (Ubuntu 22.04 / WSL2)

### First-Time Dependency Setup
```bash
bash ~/ros2_line_follower_ws/scripts/install_ros2_humble_deps.sh
source ~/.bashrc
```

### Building the Workspace
```bash
cd ~/ros2_line_follower_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
```

> **WSLg / Gazebo GUI Note:** `launch/simulation.launch.py` automatically configures `ALSOFT_DRIVERS=null`, forces `GAZEBO_IP`/`GAZEBO_HOSTNAME=127.0.0.1` on an isolated master port, uses a clean `GAZEBO_MODEL_PATH`, and launches `gzserver --pause` before spawning with a `3.0 s` sync delay + `-unpause` so `gzclient` never freezes or desyncs under WSLg.

---

## 6. Running the Simulation

### Option A: Single-Command Full Demo (Recommended)
```bash
source ~/ros2_line_follower_ws/install/setup.bash

# Grand Championship Gauntlet: Custom Fusion 360 robot on Track 10 (every feature active)
ros2 launch line_follower_sim full_demo.launch.py model:=custom track:=track10

# Competition Finals: Fusion 360 custom robot on Track 9 (black line + shadow + gap + static + moving obstacle)
ros2 launch line_follower_sim full_demo.launch.py model:=custom track:=track9

# Lighting Stress Test: Black-on-white Track 8 under gantry shadow and spotlight glare
ros2 launch line_follower_sim full_demo.launch.py model:=custom track:=track8

# Yellow Track Static U-Barrier Bypass (Track 7)
ros2 launch line_follower_sim full_demo.launch.py model:=custom track:=track7

# Overlapping Figure-8 Labyrinth (Track 5 with TurtleBot3 Burger)
ros2 launch line_follower_sim full_demo.launch.py model:=burger track:=track5
```

### Option B: Two-Terminal Development Workflow
**Terminal 1 — Gazebo World & Robot Spawn:**
```bash
source ~/ros2_line_follower_ws/install/setup.bash
ros2 launch line_follower_sim simulation.launch.py model:=custom track:=track10
```

**Terminal 2 — Perception, Virtual IR Bar, Controller & RViz2 HUD:**
```bash
source ~/ros2_line_follower_ws/install/setup.bash
ros2 launch line_follower_sim line_follower.launch.py model:=custom track:=track10
```

---

## 7. Automated Unit Tests & Headless Benchmarks

### Unit Verification (`pytest`)
```bash
cd ~/ros2_line_follower_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
python3 -m pytest src/line_follower_sim/test -v
```
Expected result: **6 passed** (`test_all_worlds_sdfs_and_urdfs_parse_cleanly`, `test_benchmark_suite_multi_metric_report_generation`, `test_shadow_invariant_black_line_ignores_shadow_step_and_glare`, `test_ir_centroid_polarity_and_dropout`, `test_curved_coast_extrapolation`, `test_dynamic_parameter_callbacks`).

### Running the Headless Benchmark Suite
```bash
source ~/ros2_line_follower_ws/install/setup.bash

# Compare all 4 controllers on Track 8 using the custom Fusion 360 robot
ros2 run line_follower_sim benchmark_suite --model custom --tracks track8 --controllers stanley pure_pursuit pid ir_pid --laps 1

# Competition Finals (Track 9) Stanley vs 8-Channel IR PID
ros2 run line_follower_sim benchmark_suite --model custom --tracks track9 --controllers stanley ir_pid --laps 1

# Track 10 Six-Intersection Championship Gauntlet (uses default 320 s timeout)
ros2 run line_follower_sim benchmark_suite --model custom --tracks track10 --controllers stanley --laps 1
```

### Verified Benchmark Highlights (`custom_linefollower` / `1` Lap)

| Track | Controller | Status | Duration (s) | Dist (m) | Avg Speed (m/s) | RMSE (norm) | Det (%) | Notes |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `track8` | `stanley` | PASS | 55.67 | 8.79 | 0.158 | **0.0509** | 100.0 | Best accuracy; 0 coasts / 0 searches |
| `track8` | `pure_pursuit` | PASS | 65.87 | 9.19 | 0.139 | 0.0684 | 100.0 | Smooth metric lookahead tracking |
| `track8` | `ir_pid` | PASS | 47.73 | 9.31 | 0.195 | 0.1102 | 100.0 | Fastest lap via 8-CH IR bar |
| `track8` | `pid` | PASS | 49.87 | 9.54 | 0.191 | 0.1714 | 94.2 | 3 coasts, 1 search on tight bends |
| `track9` | `stanley` (Final Fusion STL) | PASS | 71.02 | 10.56 | 0.149 | **0.0553** | 100.0 | Shadow + glare + dashed gap + 1 avoid + 1 dynamic yield |
| `track10` | `stanley` (Final Fusion STL) | PASS | 278.54 | 41.76 | 0.150 | **0.0711** | 100.0 | 6-Intersection Gauntlet (`suite_20261130_171258`): `16` locks, `2` avoids, `1` stop, `1` yield, `0` searches |

> **Live GUI Track 10 Verification:** Recorded live in Gazebo GUI + RViz2 ([`benchmarks/benchmark_track10_20261130_171935.csv`](benchmarks/benchmark_track10_20261130_171935.csv)): Lap 1 completed in `285.66 s` over `41.85 m` (`v_avg = 0.146 m/s`, `RMSE = 0.0684 norm`, `Det = 100.0%`, `13` locks, `2` avoids, `1` stop, `1` yield, `0` searches).

---

## 8. Live Parameter Tuning & HSV Calibration

All parameters in [`config/params.yaml`](src/line_follower_sim/config/params.yaml) support live `on_set_parameters` updates while driving:

```bash
# Switch control law live ("stanley", "pure_pursuit", "pid", "ir_pid")
ros2 param set /node_motion_controller controller_mode stanley

# Adjust Stanley gains & speed live
ros2 param set /node_motion_controller stanley_k_head 0.70
ros2 param set /node_motion_controller v_max 0.22

# Interactive OpenCV HSV slider calibrator (press y=yellow, b=black, s=print YAML)
ros2 run line_follower_sim calibrate_hsv
```
