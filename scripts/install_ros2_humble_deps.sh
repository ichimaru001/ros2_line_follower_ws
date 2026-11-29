#!/usr/bin/env bash
# ============================================================================
# Native Ubuntu 22.04 WSL Setup Script for ROS 2 Humble + Gazebo + TurtleBot3
# Usage: bash ~/ros2_line_follower_ws/scripts/install_ros2_humble_deps.sh
# ============================================================================
set -e

echo "[1/4] Configuring Ubuntu universe repository and ROS 2 apt source..."
sudo apt-get update
sudo apt-get install -y software-properties-common curl gnupg lsb-release
sudo add-apt-repository -y universe

if [ ! -f /usr/share/keyrings/ros-archive-keyring.gpg ]; then
  sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
fi

echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
  | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

echo "[2/4] Installing ROS 2 Humble Desktop, Gazebo Classic, TurtleBot3, and OpenCV..."
sudo apt-get update
sudo apt-get install -y \
  build-essential \
  python3-colcon-common-extensions \
  python3-rosdep \
  python3-pip \
  python3-opencv \
  python3-numpy \
  python3-yaml \
  python3-matplotlib \
  python3-pytest \
  ros-humble-desktop \
  ros-humble-cv-bridge \
  ros-humble-vision-opencv \
  ros-humble-image-transport \
  ros-humble-gazebo-ros-pkgs \
  ros-humble-turtlebot3 \
  ros-humble-turtlebot3-msgs \
  ros-humble-turtlebot3-simulations \
  ros-humble-turtlebot3-gazebo

echo "[3/4] Configuring ~/.bashrc environment..."
if ! grep -q "/opt/ros/humble/setup.bash" ~/.bashrc; then
  echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
fi
if ! grep -q "TURTLEBOT3_MODEL=waffle_pi" ~/.bashrc; then
  echo "export TURTLEBOT3_MODEL=waffle_pi" >> ~/.bashrc
fi

echo "[4/4] Building ros2_line_follower_ws..."
source /opt/ros/humble/setup.bash
cd ~/ros2_line_follower_ws
colcon build --symlink-install

if ! grep -q "ros2_line_follower_ws/install/setup.bash" ~/.bashrc; then
  echo "[ -f ~/ros2_line_follower_ws/install/setup.bash ] && source ~/ros2_line_follower_ws/install/setup.bash" >> ~/.bashrc
fi

echo "============================================================================"
echo "Setup and build complete! Run: source ~/.bashrc"
echo "============================================================================"
