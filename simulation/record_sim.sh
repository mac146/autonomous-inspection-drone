#!/usr/bin/env bash
# Record the AI-driven inspection sim to an mp4 using a virtual X display (Xvfb)
# + ffmpeg screen capture. Xvfb is used because WSLg shows apps as rootless
# (RAIL) windows that x11grab cannot capture; a virtual framebuffer grabs cleanly.
#
#   AI_MODEL=deepseek/deepseek-v4-flash ./record_sim.sh      # LLM-driven
#   ./record_sim.sh                                          # rule-based
#   OUT=/path/out.mp4 DUR=150 ./record_sim.sh
#
# Needs: ffmpeg, Xvfb (apt install ffmpeg xvfb x11-utils).
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HOME/sim/inspection_run.mp4}"
DUR="${DUR:-150}"
RES="${RES:-1280x720}"

set +u; source /opt/ros/jazzy/setup.bash 2>/dev/null; set -u
mkdir -p "$HOME/sim"
cp "$HERE/worlds/inspection.sdf" "$HOME/sim/inspection.sdf"
WORLD="$HOME/sim/inspection.sdf"

# Software GL: the Xvfb server has no GPU, so Gazebo's ogre2 renders via llvmpipe.
export LIBGL_ALWAYS_SOFTWARE=1
export DISPLAY=:99

pids=()
cleanup() {
  for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null; done
  pkill -f "gz sim" 2>/dev/null
  pkill -f parameter_bridge 2>/dev/null
  pkill -f "Xvfb :99" 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "==> virtual display Xvfb :99 ($RES)"
Xvfb :99 -screen 0 "${RES}x24" >/tmp/xvfb.log 2>&1 &
pids+=($!); sleep 2

echo "==> Gazebo GUI on :99"
gz sim -r "$WORLD" >"$HOME/sim/gz.log" 2>&1 &
pids+=($!); sleep 10

echo "==> ros_gz bridge"
ros2 run ros_gz_bridge parameter_bridge \
  "/model/drone/pose@geometry_msgs/msg/Pose[gz.msgs.Pose" \
  "/model/drone/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist" \
  >"$HOME/sim/bridge.log" 2>&1 &
pids+=($!); sleep 3

echo "==> ffmpeg recording -> $OUT (max ${DUR}s)"
ffmpeg -y -f x11grab -video_size "$RES" -framerate 20 -i :99 -t "$DUR" \
  -vcodec libx264 -preset ultrafast -pix_fmt yuv420p "$OUT" \
  >/tmp/ffmpeg.log 2>&1 &
FF=$!; pids+=($FF)

echo "==> running mission (node self-terminates on complete)"
timeout "$DUR" python3 "$HERE/bridge/decision_node.py" || true

# Stop capture cleanly so the mp4 finalizes.
kill -INT "$FF" 2>/dev/null
wait "$FF" 2>/dev/null
echo "==> done"
ls -la "$OUT" 2>/dev/null || echo "no output produced"
