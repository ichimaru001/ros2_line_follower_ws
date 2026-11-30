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
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _build_nodes(context, *args, **kwargs):
    pkg_share = get_package_share_directory('line_follower_sim')
    default_rviz_file = os.path.join(pkg_share, 'config', 'line_follower.rviz')

    params_file = LaunchConfiguration('params_file').perform(context)
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    use_rviz = LaunchConfiguration('use_rviz')
    enable_benchmark = LaunchConfiguration('enable_benchmark')
    track = LaunchConfiguration('track')
    track_choice = track.perform(context).strip().lower()
    model_choice = LaunchConfiguration('model').perform(context).strip().lower()
    color_preset_arg = LaunchConfiguration('color_preset').perform(context).strip().lower()

    det_overrides = {'use_sim_time': use_sim_time}
    ir_overrides = {'use_sim_time': use_sim_time}
    ctrl_overrides = {'use_sim_time': use_sim_time}

    if color_preset_arg in ('yellow', 'black', 'custom'):
        det_overrides['color_preset'] = color_preset_arg
        ir_overrides['color_preset'] = color_preset_arg
    elif track_choice in (
        'track8', 'track8_white_arena', 'track9', 'track9_white_competition',
        'track10', 'track10_gauntlet', 'gauntlet', 'championship',
        'white', 'black', 'competition', 'finals', '8', '9', '10'
    ):
        det_overrides['color_preset'] = 'black'
        ir_overrides['color_preset'] = 'black'

    if 'custom' in model_choice:
        # Extrinsics matched to low-profile custom_linefollower (camera x=0.125, z=0.050; LiDAR z=0.064)
        det_overrides.update({
            'camera_x_m': 0.125,
            'camera_height_m': 0.050,
            'camera_pitch_rad': 0.5236,
            'camera_hfov_rad': 1.320,
            'bev_x_min_m': 0.195,
            'bev_x_max_m': 0.580,
            'lookahead_dist_m': 0.37,
        })
        ir_overrides.update({
            'ir_x_m': 0.125,
            'ir_z_m': 0.018,
            'sensor_span_m': 0.160,
        })
        ctrl_overrides.update({
            'obstacle_min_range': 0.10,
            'stanley_k_head': 0.62,
            'stanley_k_lat': 1.05,
            'curv_speed_gain': 0.28,
            'v_max': 0.22,
        })

    detector_node = Node(
        package='line_follower_sim',
        executable='node_line_detector',
        name='node_line_detector',
        output='screen',
        parameters=[params_file, det_overrides],
    )

    ir_array_node = Node(
        package='line_follower_sim',
        executable='node_ir_array',
        name='node_ir_array',
        output='screen',
        parameters=[params_file, ir_overrides],
    )

    controller_node = Node(
        package='line_follower_sim',
        executable='node_motion_controller',
        name='node_motion_controller',
        output='screen',
        parameters=[params_file, ctrl_overrides],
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

    return [detector_node, ir_array_node, controller_node, benchmark_node, rviz_node]


def generate_launch_description():
    pkg_share = get_package_share_directory('line_follower_sim')
    default_params_file = os.path.join(pkg_share, 'config', 'params.yaml')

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
        DeclareLaunchArgument(
            'model',
            default_value='burger',
            description='Robot model ("burger", "waffle_pi", or "custom") for camera extrinsics calibration',
        ),
        DeclareLaunchArgument(
            'color_preset',
            default_value='auto',
            description='Color preset ("auto", "yellow", "black", or "custom"); auto uses "black" on track8/track9/track10',
        ),
        OpaqueFunction(function=_build_nodes),
    ])
