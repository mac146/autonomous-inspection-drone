#!/usr/bin/env bash
# Phase 1b: PX4 SITL + Gazebo. Clones PX4-Autopilot, installs its deps, builds the
# gz_x500 SITL target. Run inside the Ubuntu-24.04 WSL distro, AFTER 01_install_ros2_gazebo.sh.
set -euo pipefail

PX4_DIR="${HOME}/PX4-Autopilot"

echo "==> Disk free before:"; df -h / | tail -1

# Resilient git settings for a throttled/flaky link: HTTP/1.1 avoids the HTTP/2
# "early EOF / stream not closed cleanly" failures, and a big post buffer + low
# speed-limit gives slow transfers room before aborting.
git config --global http.version HTTP/1.1
git config --global http.postBuffer 524288000
# Abort a stalled transfer after 45s (not 5min) so the retry loop moves on fast.
git config --global http.lowSpeedLimit 1000
git config --global http.lowSpeedTime 45

# FAST path: shallow clone (latest snapshot only, no history) — far less data, so
# far fewer connection resets on a flaky link. Submodules shallow too. PX4's build
# needs a version tag, so we fetch just the tags (small) afterward.
if [ ! -d "${PX4_DIR}/.git" ]; then
  echo "==> Shallow-cloning PX4-Autopilot main repo (with retries)"
  n=0
  until git clone --depth 1 https://github.com/PX4/PX4-Autopilot.git "${PX4_DIR}"; do
    n=$((n+1)); [ "$n" -ge 8 ] && { echo "!! clone failed after $n attempts" >&2; exit 1; }
    echo "   clone attempt $n failed; cleaning partial and retrying..."; rm -rf "${PX4_DIR}"; sleep 4
  done
else
  echo "==> PX4-Autopilot already present; will (re)sync submodules"
fi

echo "==> Fetching tags for the firmware version string"
git -C "${PX4_DIR}" fetch --depth 1 --tags 2>/dev/null || echo "   (tags fetch skipped; build will use a fallback version)"

echo "==> Fetching submodules shallow (retrying until complete)"
n=0
until git -C "${PX4_DIR}" submodule update --init --recursive --depth 1; do
  n=$((n+1)); [ "$n" -ge 10 ] && { echo "!! submodule fetch incomplete after $n attempts" >&2; exit 1; }
  echo "   submodule attempt $n incomplete; retrying the remaining ones..."; sleep 4
done

echo "==> Running PX4's Ubuntu setup (toolchain + sim deps). May prompt for sudo."
# --no-nuttx skips the hardware cross-compiler we don't need for SITL; keep sim deps.
bash "${PX4_DIR}/Tools/setup/ubuntu.sh" --no-nuttx || bash "${PX4_DIR}/Tools/setup/ubuntu.sh"

echo "==> Building PX4 SITL with Gazebo (gz_x500). First build is long."
cd "${PX4_DIR}"
# Build only (don't launch) first, so failures are clear:
make px4_sitl

echo "==> Disk free after:"; df -h / | tail -1
echo
echo "==> Build complete. To FLY the drone (opens a Gazebo window via WSLg):"
echo "      cd ${PX4_DIR} && make px4_sitl gz_x500"
echo "    then in the pxh> shell:  commander takeoff   (and later)  commander land"
