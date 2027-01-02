#!/usr/bin/env bash
# Install the official prebuilt PX4 (about 6 MB) into ~/px4, plus a MAVLink library.
# Needs Docker for the download only. No compiling, unlike 02_build_px4_gazebo.sh.
set -euo pipefail
IMAGE=px4io/px4-sitl:v1.18.0
if [ ! -x "$HOME/px4/bin/px4" ]; then
  id=$(docker create "$IMAGE")
  mkdir -p "$HOME/px4"
  docker cp "$id":/opt/px4/. "$HOME/px4/"
  docker rm "$id" >/dev/null
fi
if [ ! -x "$HOME/venv-drone/bin/python" ]; then
  sudo apt-get install -y python3-venv
  python3 -m venv --system-site-packages "$HOME/venv-drone"
fi
"$HOME/venv-drone/bin/pip" install pymavlink
# A faster damage detector. Not newer: Gazebo's Python packages need Ubuntu's own NumPy 1 and protobuf 4.
"$HOME/venv-drone/bin/pip" install "onnx==1.17.0" onnxruntime "numpy<2" "protobuf<5"
echo "PX4 is ready. Start the cockpit with: bash simulation/cockpit.sh"
