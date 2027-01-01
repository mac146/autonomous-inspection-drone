#!/usr/bin/env bash
# One conveyor inspection on PX4 and Gazebo; then shows the film of it. About ten minutes.
#   bash conveyor/fly.sh [--seed 7] [--site usual|warm] [--wind 3]
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -f /opt/ros/jazzy/setup.bash ] || [ ! -x "${PX4_DIR:-$HOME/px4}/bin/px4" ]; then
  echo "This needs the simulator and PX4: see simulation/setup/README.md"
  exit 1
fi
set +u; source /opt/ros/jazzy/setup.bash; set -u
export GZ_PARTITION="conveyor_$$"     # keep separate from any other running simulator
PY=python3; [ -x "$HOME/venv-drone/bin/python" ] && PY="$HOME/venv-drone/bin/python"
OUT="$HERE/../results/conveyor_flight"
"$PY" "$HERE/fly.py" --film "$OUT" "$@"
echo "Making the film..."
"$PY" "$HERE/make_film.py" "$OUT" --out "$OUT"
rm -f "$OUT/chase.mp4" "$OUT/thermal.mp4"
/mnt/c/Windows/explorer.exe "$(wslpath -w "$OUT/conveyor.mp4")" || true
