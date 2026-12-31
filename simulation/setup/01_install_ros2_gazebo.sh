#!/usr/bin/env bash
# Phase 1a: ROS 2 Jazzy desktop + Gazebo Harmonic + ros_gz bridge on Ubuntu 24.04.
# Idempotent-ish; safe to re-run. Run inside the Ubuntu-24.04 WSL distro.
set -euo pipefail

echo "==> Checking OS (expect Ubuntu 24.04 'noble')"
. /etc/os-release
echo "    $PRETTY_NAME ($VERSION_CODENAME)"
if [ "${VERSION_CODENAME:-}" != "noble" ]; then
  echo "!! This is not Ubuntu 24.04 (noble). ROS 2 Jazzy targets noble. Aborting." >&2
  exit 1
fi

echo "==> Disk free:"; df -h / | tail -1

echo "==> Base tooling + universe repo"
sudo apt update
sudo apt install -y curl gnupg lsb-release software-properties-common
sudo add-apt-repository -y universe

echo "==> Add the ROS 2 apt source (ros-apt-source package)"
ROS_APT_SOURCE_VERSION="$(curl -s https://api.github.com/repos/ros-infrastructure/ros-apt-source/releases/latest \
  | grep -F '"tag_name"' | awk -F'"' '{print $4}')"
echo "    ros-apt-source version: ${ROS_APT_SOURCE_VERSION}"
curl -L -o /tmp/ros2-apt-source.deb \
  "https://github.com/ros-infrastructure/ros-apt-source/releases/download/${ROS_APT_SOURCE_VERSION}/ros2-apt-source_${ROS_APT_SOURCE_VERSION}.${VERSION_CODENAME}_all.deb"
sudo apt install -y /tmp/ros2-apt-source.deb
sudo apt update

echo "==> Install ROS 2 Jazzy desktop (includes Gazebo Harmonic), dev tools, ros_gz bridge"
sudo apt install -y ros-jazzy-desktop ros-dev-tools ros-jazzy-ros-gz

echo "==> Source ROS 2 on every shell"
if ! grep -q "/opt/ros/jazzy/setup.bash" "$HOME/.bashrc"; then
  echo "source /opt/ros/jazzy/setup.bash" >> "$HOME/.bashrc"
fi
# ROS setup scripts reference unbound env vars (AMENT_PREFIX_PATH, etc.), which trip `set -u`.
# Relax nounset just around the source, then restore it.
set +u
# shellcheck disable=SC1091
source /opt/ros/jazzy/setup.bash
set -u

echo "==> Verify"
echo -n "    ros2: "; ros2 --version 2>/dev/null || echo "ros2 CLI present (version cmd may vary)"
echo -n "    gz:   "; (gz sim --versions 2>/dev/null | head -1) || echo "gz not on PATH yet (comes via ros_gz / gz-harmonic)"
echo "==> Done. ROS 2 Jazzy + Gazebo Harmonic installed. Next: 02_build_px4_gazebo.sh"
