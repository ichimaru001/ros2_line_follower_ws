# ROS 2 Autonomous Line Follower Simulation (`line_follower_sim`)

A modular **ROS 2 Humble** autonomous visual line-following simulation built for **TurtleBot3 Waffle Pi** in **Gazebo Classic 11**, inspired by the [OriginBot Visual Line Follower](https://www.originbot.org/en/application/gazebo_line_follower.html) architecture.

---

## 1. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────────────────┐
│                                   GAZEBO SIMULATION WORLD                                   │
│                                                                                             │
│   • track1_simple.world  : Smooth oval loop (Yellow track on dark floor + Start Marker)     │
│   • track2_circuit.world : Competition circuit (S-curve chicane, 90° bends, hairpin turns)  │
│   • track_obstacle_box   : Movable red obstacle cube for testing LiDAR emergency stop       │
└───────────────┬───────────────────────────────────────────▲─────────────────────────────────┘
                │ /camera/image_raw                         │ /cmd_vel
                │ (Tilted 28° downward)                     │ (geometry_msgs/msg/Twist)
                ▼                                           │
┌───────────────────────────────┐           ┌───────────────┴─────────────────────────────────┐
│     node_line_detector        │           │      node_motion_controller                     │
│  (Perception & Vision)        │           │     (State Machine & Control)                   │
├───────────────────────────────┤           ├─────────────────────────────────────────────────┤
│ • Gaussian Blur + HSV Mask    │           │ • PID Angular Controller (kp, ki, kd)           │
│ • Primary + Lookahead ROIs    │  /line/   │ • Dynamic Adaptive Speed (throttles on curves)  │
│ • Spatial Moments (M00, M10)  │  error    │ • Slew-Rate Acceleration Limiter                │
│ • Normalized error e in [-1,1]├──────────►│ • 4-State Autonomy Machine:                     │
│ • Publishes /line/detected    │           │   1. TRACKING        (PID + Adaptive Speed)     │
└───────────────┬───────────────┘           │   2. SEARCHING       (Last-Turn Memory Spin)    │
                │ /line/debug_image         │   3. HALTED_OBSTACLE (Front ±20° LiDAR < 0.45m) │
                ▼                           │   4. STOPPED         (3.0s Timeout / Watchdog)  │
┌───────────────────────────────┐           └───────────────▲─────────────────────────────────┘
│     RViz2 / OpenCV HUD        │                           │ /scan (LDS-01 2D LiDAR)
│  • Centroid + Contour overlay │                           │ /odom (Lap Counter & Distance)
│  • calibrate_hsv Trackbar GUI │───────────────────────────┘
└───────────────────────────────┘
```

---

## 2. Directory Structure

```
~/ros2_line_follower_ws/
├── README.md
├── scripts/
│   └── install_ros2_humble_deps.sh               # One-step native Ubuntu 22.04 ROS 2 Humble installer
└── src/
    └── line_follower_sim/
        ├── package.xml
        ├── setup.py
        ├── setup.cfg
        ├── config/
        │   ├── params.yaml                       # Master YAML (HSV bounds, PID gains, speeds, LiDAR stop)
        │   └── line_follower.rviz                # Pre-configured RViz2 layout with Camera HUD & LaserScan
        ├── launch/
        │   ├── simulation.launch.py              # Starts Gazebo world + spawns tilted-camera Waffle Pi
        │   ├── line_follower.launch.py           # Starts detector + controller + RViz2 HUD
        │   └── full_demo.launch.py               # All-in-one launch (Gazebo + Nodes + RViz2)
        ├── line_follower_sim/
        │   ├── node_line_detector.py             # OpenCV HSV segmentation & spatial moments node
        │   ├── node_motion_controller.py         # PID + Dynamic Speed + 4-State Machine + Lap Timer
        │   └── calibrate_hsv.py                  # Interactive OpenCV slider window for HSV calibration
        ├── models/
        │   └── turtlebot3_waffle_pi_linefollower/
        │       ├── model.config
        │       └── model.sdf                     # Waffle Pi SDF with 28° downward-pitched camera
        ├── urdf/
        │   └── turtlebot3_waffle_pi_tilted.urdf  # Matching URDF with 28° (0.4887 rad) camera pitch
        └── worlds/
            ├── track1_simple.world               # Stage 1: Smooth oval calibration loop
            └── track2_circuit.world              # Stage 2: Competition circuit (S-curve + hairpins)
```

---

## 3. Prerequisites & Build Instructions (Ubuntu 22.04 WSL)

### First-Time Native ROS 2 Humble Installation (if `/opt/ros/humble` is not installed yet)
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

---

## 4. Running the Simulation

### Option A: Two-Terminal Workflow (Recommended for Development & Tuning)

**Terminal 1 — Launch Gazebo World & Robot:**
```bash
source ~/ros2_line_follower_ws/install/setup.bash

# Stage 1: Simple Oval Loop (Track 1)
ros2 launch line_follower_sim simulation.launch.py track:=track1

# OR Stage 2: Competition Circuit (Track 2)
ros2 launch line_follower_sim simulation.launch.py track:=track2
```

**Terminal 2 — Launch Perception, PID Controller & RViz2 HUD:**
```bash
source ~/ros2_line_follower_ws/install/setup.bash
ros2 launch line_follower_sim line_follower.launch.py
```

### Option B: Single-Command Full Demo
```bash
source ~/ros2_line_follower_ws/install/setup.bash
ros2 launch line_follower_sim full_demo.launch.py track:=track1
```

---

## 5. Interactive HSV Calibration & Live Parameter Tuning

### 1. Interactive OpenCV Trackbars (`calibrate_hsv`)
While Gazebo (`simulation.launch.py`) is running, open a terminal and run:
```bash
ros2 run line_follower_sim calibrate_hsv
```
* Slide `H_min`, `S_min`, `V_min`, `H_max`, `S_max`, `V_max` in real time.
* Press **`y`** for the default Yellow Track preset, or **`b`** for the Black Track preset.
* Press **`s`** to print the exact YAML snippet to paste into `src/line_follower_sim/config/params.yaml`.

### 2. Live PID & Speed Tuning via ROS 2 Parameters
All parameters in [`config/params.yaml`](src/line_follower_sim/config/params.yaml) can be modified on the fly while the robot is driving:
```bash
# Adjust PID proportional and derivative gains live
ros2 param set /node_motion_controller kp 1.50
ros2 param set /node_motion_controller kd 0.35

# Increase straightaway speed
ros2 param set /node_motion_controller v_max 0.25
```

### 3. Testing the LiDAR Obstacle Avoidance Feature
In Gazebo, select the **Move Tool (`T`)** in the top toolbar and drag the **red cube (`track_obstacle_box`)** onto the yellow line ahead of the robot:
1. When the robot enters within **0.45 m** of the box (within the front $\pm 20^\circ$ LiDAR sector), `node_motion_controller` transitions to `[HALTED_OBSTACLE]` and stops smoothly.
2. Drag the red cube off the track (> **0.52 m** away); the robot automatically transitions back to `[TRACKING]` and continues its lap.
