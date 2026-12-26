#!/usr/bin/env bash
# Installs ROS 2 and what the node and its tests need, on the Ubuntu of that ROS
# version (Humble: 22.04, Jazzy and Kilted: 24.04).
#
# usage: ros_install.sh humble|jazzy|kilted
set -euo pipefail
distro=$1
codename=$(. /etc/os-release && echo "$VERSION_CODENAME")
key=$(mktemp)
curl -fsSL --retry 3 https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o "$key"
gpg --show-keys --with-colons "$key" | grep -q '^fpr:*C1CF6E31E6BADE8868B172B4F42ED6FBAB17C654:'
sudo install -m644 "$key" /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $codename main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list
sudo apt-get update
packages=(ros-base tf2-ros-py vision-msgs visualization-msgs diagnostic-msgs derived-object-msgs)
sudo apt-get install -y --no-install-recommends "${packages[@]/#/ros-$distro-}" \
    python3-pytest python3-setuptools python3-colcon-common-extensions
