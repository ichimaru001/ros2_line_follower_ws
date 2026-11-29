from glob import glob
import os
from setuptools import find_packages, setup

package_name = 'line_follower_sim'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*.launch.py'))),
        (os.path.join('share', package_name, 'config'),
            glob(os.path.join('config', '*'))),
        (os.path.join('share', package_name, 'worlds'),
            glob(os.path.join('worlds', '*.world'))),
        (os.path.join('share', package_name, 'urdf'),
            glob(os.path.join('urdf', '*.urdf'))),
        (os.path.join('share', package_name, 'models', 'turtlebot3_burger_linefollower'),
            glob(os.path.join('models', 'turtlebot3_burger_linefollower', '*'))),
        (os.path.join('share', package_name, 'models', 'turtlebot3_waffle_pi_linefollower'),
            glob(os.path.join('models', 'turtlebot3_waffle_pi_linefollower', '*'))),
        (os.path.join('share', package_name, 'models', 'custom_linefollower'),
            [p for p in glob(os.path.join('models', 'custom_linefollower', '*')) if os.path.isfile(p)]),
        (os.path.join('share', package_name, 'models', 'custom_linefollower', 'meshes'),
            glob(os.path.join('models', 'custom_linefollower', 'meshes', '*.stl'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Group 1 Robotics',
    maintainer_email='ichi@robotics.edu',
    description='ROS 2 Line Follower Simulation with Custom Fusion 360 Robot, BEV Vision, 8-CH Virtual IR, Stanley/PID Control, and LiDAR Obstacle Avoidance',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'node_line_detector = line_follower_sim.node_line_detector:main',
            'node_ir_array = line_follower_sim.node_ir_array:main',
            'node_motion_controller = line_follower_sim.node_motion_controller:main',
            'node_benchmark_logger = line_follower_sim.node_benchmark_logger:main',
            'node_moving_obstacle = line_follower_sim.node_moving_obstacle:main',
            'benchmark_suite = line_follower_sim.benchmark_suite:main',
            'calibrate_hsv = line_follower_sim.calibrate_hsv:main',
        ],
    },
)
