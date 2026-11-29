#!/usr/bin/env python3
"""
Launch File: Gazebo Simulation Environment + Line Follower Robot (Burger or Waffle Pi)

Usage Examples:
  # Launch with TurtleBot3 Burger (default, round model):
  ros2 launch line_follower_sim simulation.launch.py track:=track1

  # Launch with TurtleBot3 Burger on Track 2 (competition circuit):
  ros2 launch line_follower_sim simulation.launch.py track:=track2

  # Launch with TurtleBot3 Waffle Pi (wide model):
  ros2 launch line_follower_sim simulation.launch.py model:=waffle_pi track:=track1
"""

import os
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from launch import LaunchDescription
from launch.actions import (
    AppendEnvironmentVariable,
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _launch_world_and_spawn(context, *args, **kwargs):
    pkg_share = get_package_share_directory('line_follower_sim')
    pkg_gazebo_ros = get_package_share_directory('gazebo_ros')

    track_choice = LaunchConfiguration('track').perform(context).strip().lower()
    model_choice = LaunchConfiguration('model').perform(context).strip().lower()
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    x_pose = LaunchConfiguration('x_pose').perform(context)
    y_pose = LaunchConfiguration('y_pose').perform(context)
    yaw_pose = LaunchConfiguration('yaw_pose').perform(context)

    # 1. Select World File
    is_dynamic_track = False
    obs_params = {'use_sim_time': use_sim_time}
    if track_choice in ('track9', 'track9_white_competition', 'competition', 'finals', '9'):
        world_file = os.path.join(pkg_share, 'worlds', 'track9_white_competition.world')
        is_dynamic_track = True
        obs_params.update({
            'patrol_x': 1.05,
            'patrol_y_min': 1.18,
            'patrol_y_max': 2.22,
            'patrol_speed': 0.22,
            'dwell_sec': 0.60,
            'wait_for_robot_trigger': True,
            'trigger_x': 1.75,
            'trigger_y': 1.70,
            'trigger_radius': 0.35,
            'trigger_reset_dist': 1.40,
        })
    elif track_choice in ('track8', 'track8_white_arena', 'white', 'black', '8'):
        world_file = os.path.join(pkg_share, 'worlds', 'track8_white_arena.world')
    elif track_choice in ('track7', 'track7_dynamic_obstacles', 'dynamic', 'obstacles', '7'):
        world_file = os.path.join(pkg_share, 'worlds', 'track7_dynamic_obstacles.world')
        is_dynamic_track = True
    elif track_choice in ('track6', 'track6_junctions', 'junctions', 'markers', '6'):
        world_file = os.path.join(pkg_share, 'worlds', 'track6_junctions.world')
    elif track_choice in ('track5', 'track5_labyrinth', 'labyrinth', 'overlap', '5'):
        world_file = os.path.join(pkg_share, 'worlds', 'track5_labyrinth.world')
    elif track_choice in ('track4', 'track4_hyper_extreme', 'hyper_extreme', 'hyper', '4'):
        world_file = os.path.join(pkg_share, 'worlds', 'track4_hyper_extreme.world')
    elif track_choice in ('track3', 'track3_extreme', 'extreme', '3'):
        world_file = os.path.join(pkg_share, 'worlds', 'track3_extreme.world')
    elif track_choice in ('track2', 'track2_circuit', 'circuit', '2'):
        world_file = os.path.join(pkg_share, 'worlds', 'track2_circuit.world')
    else:
        world_file = os.path.join(pkg_share, 'worlds', 'track1_simple.world')

    # 2. Select Robot Model (Custom, Waffle Pi, or Burger)
    if 'custom' in model_choice:
        urdf_name = 'custom_linefollower.urdf'
        sdf_model_dir = 'custom_linefollower'
        entity_name = 'custom_linefollower'
    elif 'waffle' in model_choice:
        urdf_name = 'turtlebot3_waffle_pi_tilted.urdf'
        sdf_model_dir = 'turtlebot3_waffle_pi_linefollower'
        entity_name = 'turtlebot3_waffle_pi'
    else:
        urdf_name = 'turtlebot3_burger_tilted.urdf'
        sdf_model_dir = 'turtlebot3_burger_linefollower'
        entity_name = 'turtlebot3_burger'

    urdf_path = os.path.join(pkg_share, 'urdf', urdf_name)
    with open(urdf_path, 'r', encoding='utf-8') as urdf_file:
        robot_desc = urdf_file.read()

    sdf_path = os.path.join(pkg_share, 'models', sdf_model_dir, 'model.sdf')

    gzserver_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gzserver.launch.py')
        ),
        launch_arguments={'world': world_file, 'verbose': 'true'}.items(),
    )

    gui_choice = LaunchConfiguration('gui')

    gzclient_cmd = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_gazebo_ros, 'launch', 'gzclient.launch.py')
        ),
        condition=IfCondition(gui_choice),
    )

    robot_state_publisher_node = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': use_sim_time,
            'robot_description': robot_desc,
        }],
    )

    spawn_turtlebot_node = Node(
        package='gazebo_ros',
        executable='spawn_entity.py',
        arguments=[
            '-entity', entity_name,
            '-file', sdf_path,
            '-timeout', '120.0',
            '-unpause',
            '-x', x_pose,
            '-y', y_pose,
            '-z', '0.01',
            '-Y', yaw_pose,
        ],
        output='screen',
    )

    actions = [
        gzserver_cmd,
        gzclient_cmd,
        robot_state_publisher_node,
        spawn_turtlebot_node,
    ]

    if is_dynamic_track:
        actions.append(
            Node(
                package='line_follower_sim',
                executable='node_moving_obstacle',
                name='node_moving_obstacle',
                output='screen',
                parameters=[obs_params],
            )
        )

    return actions


def generate_launch_description():
    pkg_share = get_package_share_directory('line_follower_sim')
    models_dir = os.path.join(pkg_share, 'models')
    user_models = os.path.expanduser('~/.gazebo/models')

    env_actions = [
        SetEnvironmentVariable('GAZEBO_MODEL_DATABASE_URI', ''),
        SetEnvironmentVariable('ALSOFT_DRIVERS', 'null'),
        AppendEnvironmentVariable('GAZEBO_MODEL_PATH', models_dir),
        AppendEnvironmentVariable('GAZEBO_MODEL_PATH', user_models),
        AppendEnvironmentVariable('GAZEBO_MODEL_PATH', '/usr/share/gazebo-11/models'),
    ]

    try:
        tb3_gazebo_share = get_package_share_directory('turtlebot3_gazebo')
        tb3_models_dir = os.path.join(tb3_gazebo_share, 'models')
        env_actions.append(
            AppendEnvironmentVariable('GAZEBO_MODEL_PATH', tb3_models_dir)
        )
    except PackageNotFoundError:
        pass

    return LaunchDescription([
        *env_actions,
        DeclareLaunchArgument(
            'model',
            default_value='burger',
            description='Robot model: "burger", "waffle_pi", or "custom" (Fusion 360 custom_linefollower)',
        ),
        DeclareLaunchArgument(
            'track',
            default_value='track1',
            description='Track world: "track1" .. "track9" (track8/9 = black-on-white arena)',
        ),
        DeclareLaunchArgument(
            'gui',
            default_value='true',
            description='Launch Gazebo GUI client (false for headless CI/benchmarking)',
        ),
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='true',
            description='Use simulation (/clock) time',
        ),
        DeclareLaunchArgument('x_pose', default_value='0.0', description='Spawn X coordinate'),
        DeclareLaunchArgument('y_pose', default_value='0.0', description='Spawn Y coordinate'),
        DeclareLaunchArgument('yaw_pose', default_value='0.0', description='Spawn Yaw angle (rad)'),
        OpaqueFunction(function=_launch_world_and_spawn),
    ])
