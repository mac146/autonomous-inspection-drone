#!/usr/bin/env bash
# Record the side-by-side demo: hard-rules drone vs AI (Jev) drone, to mp4
# (Xvfb + ffmpeg x11grab). Set AI_MODEL for the Jev drone's model.
#   AI_MODEL=jev-latest ./record_compare.sh
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="${OUT:-$HOME/sim/compare_demo.mp4}"
DUR="${DUR:-120}"
RES="${RES:-1280x720}"

set +u; source /opt/ros/jazzy/setup.bash 2>/dev/null; set -u
mkdir -p "$HOME/sim"
cp "$HERE/worlds/compare.sdf" "$HOME/sim/compare.sdf"
WORLD="$HOME/sim/compare.sdf"

export LIBGL_ALWAYS_SOFTWARE=1
export DISPLAY=:99

pids=()
cleanup() {
  for p in "${pids[@]:-}"; do kill "$p" 2>/dev/null; done
  pkill -f "gz sim" 2>/dev/null; pkill -f parameter_bridge 2>/dev/null; pkill -f "Xvfb :99" 2>/dev/null
}
trap cleanup EXIT INT TERM

echo "==> Xvfb :99"
Xvfb :99 -screen 0 "${RES}x24" >/tmp/xvfb.log 2>&1 &
pids+=($!); sleep 2

echo "==> Gazebo GUI"
gz sim -r "$WORLD" >"$HOME/sim/gz_cmp.log" 2>&1 &
pids+=($!); sleep 10

echo "==> ros_gz bridge (two drones: pose + cmd_vel each)"
ros2 run ros_gz_bridge parameter_bridge \
  "/model/drone_rule/pose@geometry_msgs/msg/Pose[gz.msgs.Pose" \
  "/model/drone_rule/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist" \
  "/model/drone_ai/pose@geometry_msgs/msg/Pose[gz.msgs.Pose" \
  "/model/drone_ai/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist" \
  >"$HOME/sim/bridge_cmp.log" 2>&1 &
pids+=($!); sleep 3

echo "==> ffmpeg recording -> $OUT (title overlay)"
ffmpeg -y -f x11grab -video_size "$RES" -framerate 20 -i :99 -t "$DUR" \
  -vf "drawtext=text='LEFT = AI brain / Jev (BLUE)      RIGHT = hard rules (RED)':x=(w-text_w)/2:y=12:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=8" \
  -vcodec libx264 -preset ultrafast -pix_fmt yuv420p "$OUT" >/tmp/ffmpeg_cmp.log 2>&1 &
FF=$!; pids+=($FF)

echo "==> running both drones (node ends when both finish)"
timeout "$DUR" python3 "$HERE/bridge/compare_node.py" || true

kill -INT "$FF" 2>/dev/null; wait "$FF" 2>/dev/null
echo "==> done"; ls -la "$OUT" 2>/dev/null || echo "no output"
