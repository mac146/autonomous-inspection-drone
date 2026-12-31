#!/usr/bin/env bash
# Fly the drone yourself. Opens the Gazebo window (via WSLg) with an on-screen
# Teleop panel; drive the drone with the arrows/keyboard -- no extra terminal.
#   ./fly.sh
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
set +u; source /opt/ros/jazzy/setup.bash 2>/dev/null; set -u
mkdir -p "$HOME/sim"
cp "$HERE/worlds/fly.sdf" "$HOME/sim/fly.sdf"
echo "Opening Gazebo... use the Teleop panel (bottom-left) to fly the drone."
exec gz sim -r "$HOME/sim/fly.sdf"
