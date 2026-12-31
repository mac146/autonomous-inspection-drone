#!/usr/bin/env bash
# Everything in one window: starts the simulator and opens the cockpit in a browser.
#   bash simulation/cockpit.sh [--engine budget|rules|heuristic] [--port 8765] [--no-browser]
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -f /opt/ros/jazzy/setup.bash ]; then
  echo "The simulator is not installed here. Run simulation/setup/01_install_ros2_gazebo.sh first."
  exit 1
fi
set +u; source /opt/ros/jazzy/setup.bash; set -u
export GZ_PARTITION="cockpit_$$"      # keep separate from any other running simulator
PY=python3; [ -x "$HOME/venv-drone/bin/python" ] && PY="$HOME/venv-drone/bin/python"
exec "$PY" "$HERE/cockpit/server.py" "$@"
