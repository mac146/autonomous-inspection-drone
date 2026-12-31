#!/usr/bin/env bash
# Launch the AI-driven inspection sim: Gazebo world + ros_gz bridge + decision node.
#
#   ./run_sim.sh            # headless (no GUI) - good for CI / verification
#   ./run_sim.sh gui        # with the Gazebo GUI via WSLg
#   RUN_SECONDS=60 ./run_sim.sh   # stop after N seconds (default: run until Ctrl-C)
#
# Run inside the Ubuntu-24.04 WSL distro after ROS 2 Jazzy + Gazebo are installed.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORLD_SRC="${HERE}/worlds/inspection.sdf"
NODE="${HERE}/bridge/decision_node.py"
MODE="${1:-headless}"
RUN_SECONDS="${RUN_SECONDS:-0}"

# ROS env (relax nounset: ROS setup touches unbound vars).
set +u; source /opt/ros/jazzy/setup.bash 2>/dev/null; set -u

# Gazebo loads faster from a local, space-free path.
mkdir -p "${HOME}/sim"
cp "${WORLD_SRC}" "${HOME}/sim/inspection.sdf"
WORLD="${HOME}/sim/inspection.sdf"

pids=()
cleanup() {
  echo "==> stopping sim..."
  for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null; done
  pkill -f "gz sim" 2>/dev/null
  pkill -f "parameter_bridge" 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "==> starting Gazebo (${MODE})"
if [ "${MODE}" = "gui" ]; then
  gz sim -r "${WORLD}" >"${HOME}/sim/gz.log" 2>&1 &
else
  gz sim -s -r "${WORLD}" >"${HOME}/sim/gz.log" 2>&1 &
fi
pids+=($!)
sleep 6

echo "==> starting ros_gz bridge (pose + cmd_vel)"
ros2 run ros_gz_bridge parameter_bridge \
  "/model/drone/pose@geometry_msgs/msg/Pose[gz.msgs.Pose" \
  "/model/drone/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist" \
  >"${HOME}/sim/bridge.log" 2>&1 &
pids+=($!)
sleep 3

echo "==> starting AI decision node"
if [ "${RUN_SECONDS}" -gt 0 ]; then
  timeout "${RUN_SECONDS}" python3 "${NODE}"
else
  python3 "${NODE}"
fi
