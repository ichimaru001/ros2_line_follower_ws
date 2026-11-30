#!/usr/bin/env python3
"""
All-in-One Launch File: Gazebo World + Robot (Custom Fusion 360, Burger, or Waffle Pi) +
Line Detector + Virtual 8-CH IR Array + Motion Controller + Benchmark Logger + RViz2

Usage Examples:
  # Run Track 10 Championship Gauntlet with custom Fusion 360 robot:
  ros2 launch line_follower_sim full_demo.launch.py model:=custom track:=track10

  # Run Track 9 Competition Finals with custom Fusion 360 robot:
  ros2 launch line_follower_sim full_demo.launch.py model:=custom track:=track9

  # Run Track 1 baseline with Burger (default) or Waffle Pi:
  ros2 launch line_follower_sim full_demo.launch.py model:=burger track:=track1
  ros2 launch line_follower_sim full_demo.launch.py model:=waffle_pi track:=track1
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    pkg_share = get_package_share_directory('line_follower_sim')
    default_params_file = os.path.join(pkg_share, 'config', 'params.yaml')

    model = LaunchConfiguration('model')
    track = LaunchConfiguration('track')
    use_rviz = LaunchConfiguration('use_rviz')
    gui = LaunchConfiguration('gui')
    params_file = LaunchConfiguration('params_file')
    enable_benchmark = LaunchConfiguration('enable_benchmark')
    color_preset = LaunchConfiguration('color_preset')

    sim_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'simulation.launch.py')
        ),
        launch_arguments={'model': model, 'track': track, 'gui': gui}.items(),
    )

    follower_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_share, 'launch', 'line_follower.launch.py')
        ),
        launch_arguments={
            'use_rviz': use_rviz,
            'track': track,
            'model': model,
            'params_file': params_file,
            'enable_benchmark': enable_benchmark,
            'color_preset': color_preset,
        }.items(),
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'model',
            default_value='burger',
            description='Robot model: "burger", "waffle_pi", or "custom" (Fusion 360 custom_linefollower)',
        ),
        DeclareLaunchArgument(
            'track',
            default_value='track1',
            description='Track world to load: "track1" .. "track10"',
        ),
        DeclareLaunchArgument(
            'color_preset',
            default_value='auto',
            description='Line color preset: "auto", "yellow", "black", or "custom"',
        ),
        DeclareLaunchArgument(
            'use_rviz',
            default_value='true',
            description='Launch RViz2 HUD alongside Gazebo',
        ),
        DeclareLaunchArgument(
            'gui',
            default_value='true',
            description='Launch Gazebo GUI client (false for headless benchmarking)',
        ),
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params_file,
            description='Full path to ROS 2 parameter YAML override file',
        ),
        DeclareLaunchArgument(
            'enable_benchmark',
            default_value='true',
            description='Launch Automated Lap Benchmark Logger node',
        ),
        sim_launch,
        follower_launch,
    ])
