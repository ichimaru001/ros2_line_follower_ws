#!/usr/bin/env python3
"""
Launch File: Gazebo Simulation Environment + Line Follower Robot (Burger, Waffle Pi, or Custom Fusion 360)

Usage Examples:
  ros2 launch line_follower_sim simulation.launch.py track:=track1
  ros2 launch line_follower_sim simulation.launch.py model:=custom track:=track10
"""

import os
import socket
from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    OpaqueFunction,
    SetEnvironmentVariable,
    Shutdown,
    TimerAction,
)
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _pick_gazebo_master_port(preferred: int = 11345) -> int:
    """Use standard 11345 if free; otherwise pick an ephemeral localhost port to avoid stale gzserver collisions."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if probe.connect_ex(('127.0.0.1', preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as eph:
        eph.bind(('127.0.0.1', 0))
        return int(eph.getsockname()[1])


def _launch_world_and_spawn(context, *args, **kwargs):
    pkg_share = get_package_share_directory('line_follower_sim')

    track_choice = LaunchConfiguration('track').perform(context).strip().lower()
    model_choice = LaunchConfiguration('model').perform(context).strip().lower()
    gui_enabled = LaunchConfiguration('gui').perform(context).strip().lower() == 'true'
    use_sim_time = LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'
    x_pose = LaunchConfiguration('x_pose').perform(context)
    y_pose = LaunchConfiguration('y_pose').perform(context)
    yaw_pose = LaunchConfiguration('yaw_pose').perform(context)

    # 1. Select World File
    is_dynamic_track = False
    obs_params = {'use_sim_time': use_sim_time}
    if track_choice in ('track10', 'track10_gauntlet', 'gauntlet', 'championship', '10'):
        world_file = os.path.join(pkg_share, 'worlds', 'track10_gauntlet.world')
        is_dynamic_track = True
        obs_params.update({
            'patrol_x': -0.45,
            'patrol_y_min': 0.65,
            'patrol_y_max': 1.58,
            'patrol_speed': 0.22,
            'dwell_sec': 0.60,
            'wait_for_robot_trigger': True,
            'trigger_x': 0.15,
            'trigger_y': 1.10,
            'trigger_radius': 0.35,
            'trigger_reset_dist': 1.40,
        })
    elif track_choice in ('track9', 'track9_white_competition', 'competition', 'finals', '9'):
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
    params_yaml = os.path.join(pkg_share, 'config', 'params.yaml')

    # Clean, non-polluted Gazebo paths (avoids gazebo_ros scanning 300+ unrelated /opt/ros/humble/share dirs
    # on gzclient's Qt UI thread, preventing startup stalls and visual queue overflows)
    model_paths = [
        os.path.join(pkg_share, 'models'),
        os.path.expanduser('~/.gazebo/models'),
        '/usr/share/gazebo-11/models',
    ]
    try:
        tb3_gazebo_share = get_package_share_directory('turtlebot3_gazebo')
        model_paths.append(os.path.join(tb3_gazebo_share, 'models'))
    except PackageNotFoundError:
        pass
    clean_model_path = os.pathsep.join(model_paths)
    clean_plugin_path = '/opt/ros/humble/lib:/usr/lib/x86_64-linux-gnu/gazebo-11/plugins'
    clean_resource_path = '/usr/share/gazebo-11:/opt/ros/humble/share/gazebo_ros'

    gz_port = _pick_gazebo_master_port(11345)
    gz_master_uri = os.environ.get('GAZEBO_MASTER_URI') or f'http://127.0.0.1:{gz_port}'
    if gz_port != 11345 and 'GAZEBO_MASTER_URI' not in os.environ:
        print(
            f'[simulation.launch] Port 11345 is busy (stale Gazebo process?); '
            f'isolating simulation on {gz_master_uri}'
        )

    gz_env = {
        'GAZEBO_MODEL_DATABASE_URI': '',
        'ALSOFT_DRIVERS': 'null',
        'GAZEBO_MASTER_URI': gz_master_uri,
        'GAZEBO_IP': '127.0.0.1',
        'GAZEBO_HOSTNAME': '127.0.0.1',
        'GAZEBO_MODEL_PATH': clean_model_path,
        'GAZEBO_PLUGIN_PATH': clean_plugin_path,
        'GAZEBO_RESOURCE_PATH': clean_resource_path,
    }

    gzserver_args = [
        'gzserver',
        world_file,
        '--verbose',
    ]
    if gui_enabled:
        gzserver_args.append('--pause')
    gzserver_args.extend([
        '-s', 'libgazebo_ros_init.so',
        '-s', 'libgazebo_ros_factory.so',
        '-s', 'libgazebo_ros_force_system.so',
        '--ros-args', '--params-file', params_yaml, '--',
    ])

    gzserver_cmd = ExecuteProcess(
        cmd=gzserver_args,
        output='screen',
        additional_env=gz_env,
        on_exit=Shutdown(),
    )

    gzclient_cmd = ExecuteProcess(
        cmd=['gzclient', '--gui-client-plugin=libgazebo_ros_eol_gui.so', '--verbose'],
        output='screen',
        additional_env=gz_env,
        condition=IfCondition(LaunchConfiguration('gui')),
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
        additional_env=gz_env,
        output='screen',
    )

    # When GUI is enabled, let gzclient open & attach to the paused world FIRST,
    # then spawn the robot and unpause so gzclient never drops initial model/visual state.
    spawn_action = (
        TimerAction(period=3.0, actions=[spawn_turtlebot_node])
        if gui_enabled
        else spawn_turtlebot_node
    )

    actions = [
        SetEnvironmentVariable('GAZEBO_MASTER_URI', gz_master_uri),
        SetEnvironmentVariable('GAZEBO_IP', '127.0.0.1'),
        SetEnvironmentVariable('GAZEBO_HOSTNAME', '127.0.0.1'),
        SetEnvironmentVariable('GAZEBO_MODEL_PATH', clean_model_path),
        gzserver_cmd,
        gzclient_cmd,
        robot_state_publisher_node,
        spawn_action,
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
    return LaunchDescription([
        SetEnvironmentVariable('GAZEBO_MODEL_DATABASE_URI', ''),
        SetEnvironmentVariable('ALSOFT_DRIVERS', 'null'),
        DeclareLaunchArgument(
            'model',
            default_value='burger',
            description='Robot model: "burger", "waffle_pi", or "custom" (Fusion 360 custom_linefollower)',
        ),
        DeclareLaunchArgument(
            'track',
            default_value='track1',
            description='Track world: "track1" .. "track10" (track8/9/10 = black-on-white arena)',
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
