#!/usr/bin/env python3
"""
Launch File: Decoupled Line Detector + PID Motion Controller + Optional RViz2 HUD

Usage Examples:
  # Standard launch with RViz2 HUD:
  ros2 launch line_follower_sim line_follower.launch.py

  # Launch without RViz2:
  ros2 launch line_follower_sim line_follower.launch.py use_rviz:=false
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('line_follower_sim')
    default_params_file = os.path.join(pkg_share, 'config', 'params.yaml')
    default_rviz_file = os.path.join(pkg_share, 'config', 'line_follower.rviz')

    params_file = LaunchConfiguration('params_file')
    use_sim_time = LaunchConfiguration('use_sim_time')
    use_rviz = LaunchConfiguration('use_rviz')
    enable_benchmark = LaunchConfiguration('enable_benchmark')
    track = LaunchConfiguration('track')

    detector_node = Node(
        package='line_follower_sim',
        executable='node_line_detector',
        name='node_line_detector',
        output='screen',
        parameters=[params_file, {'use_sim_time': use_sim_time}],
    )

    controller_node = Node(
        package='line_follower_sim',
        executable='node_motion_controller',
        name='node_motion_controller',
        output='screen',
        parameters=[params_file, {'use_sim_time': use_sim_time}],
    )

    benchmark_node = Node(
        package='line_follower_sim',
        executable='node_benchmark_logger',
        name='node_benchmark_logger',
        output='screen',
        parameters=[params_file, {'use_sim_time': use_sim_time, 'track_name': track}],
        condition=IfCondition(enable_benchmark),
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', default_rviz_file],
        parameters=[{'use_sim_time': use_sim_time}],
        condition=IfCondition(use_rviz),
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            'params_file',
            default_value=default_params_file,
            description='Full path to the ROS 2 YAML parameter file',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation (/clock) time',
        ),
        DeclareLaunchArgument(
            'use_rviz',
            default_value='true',
            description='Launch RViz2 with the Line Follower HUD configuration',
        ),
        DeclareLaunchArgument(
            'enable_benchmark',
            default_value='true',
            description='Launch Automated Lap Benchmark Logger node',
        ),
        DeclareLaunchArgument(
            'track',
            default_value='unspecified',
            description='Track label recorded in benchmark CSV and telemetry',
        ),
        detector_node,
        controller_node,
        benchmark_node,
        rviz_node,
    ])
