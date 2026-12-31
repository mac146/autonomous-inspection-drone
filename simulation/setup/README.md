> **PX4 the easy way:** `03_install_px4.sh` installs the official prebuilt PX4 (6 MB) for the
> cockpit. The long source build in `02_...` below is only needed to change PX4 itself.

# Simulation setup — ROS 2 Jazzy + Gazebo Harmonic + PX4 SITL (WSL2 / Ubuntu 24.04)

Phase 1 of the project: get a **visible quadcopter flying in Gazebo** on this laptop.
Runs in a dedicated **Ubuntu 24.04** WSL2 distro (separate from the existing 26.04 one,
because ROS 2 Jazzy targets 24.04 Noble).

Verified pairing (official):
- Ubuntu 24.04 Noble — Tier-1 platform for ROS 2 Jazzy
- `ros-jazzy-desktop` → includes **Gazebo Harmonic**; bridge `ros-jazzy-ros-gz`
- PX4: `make px4_sitl gz_x500` runs SITL + Gazebo with an x500 quadcopter

Hardware here: Intel i5-13420H, 16 GB RAM, **NVIDIA RTX 2050 (4 GB)**. WSLg + Direct3D
is active, so Gazebo's GUI renders through the GPU.

## Prerequisites (done / check)

- [x] WSL2 (2.6.3) with WSLg + Direct3D — confirmed
- [x] Ubuntu-24.04 distro installed (`wsl -l -v` shows it)
- [ ] ~25–35 GB free on C: — currently ~22 GB; if the PX4 build runs tight, reclaim the
      stopped Docker Desktop disk (rebuildable images only, never volumes)

## Phase 1 — run in order, inside the Ubuntu-24.04 distro

Open the distro:  `wsl -d Ubuntu-24.04`  (first run sets up your Linux user).

```bash
# from the Windows project, the scripts are at /mnt/c/Users/<you>/autonomous-inspection-drone/simulation/setup
# copy them into the Linux home for speed (optional), or run in place:
cd ~
bash "/mnt/c/Users/<you>/autonomous-inspection-drone/simulation/setup/01_install_ros2_gazebo.sh"
# ^ ROS 2 Jazzy desktop + Gazebo Harmonic + ros_gz + dev tools (~15-25 min, several GB)

bash "/mnt/c/Users/<you>/autonomous-inspection-drone/simulation/setup/02_build_px4_gazebo.sh"
# ^ clone PX4-Autopilot, run its ubuntu.sh, build px4_sitl gz_x500 (long: 20-40+ min)
```

### Verify Phase 1

```bash
# GPU rendering check (should NOT say "llvmpipe"; expect a D3D12/NVIDIA renderer)
glxinfo -B | grep -i "renderer"

# launch PX4 SITL + Gazebo with the x500 quadcopter
cd ~/PX4-Autopilot
make px4_sitl gz_x500
```
A Gazebo window should open with a quadcopter. In the PX4 shell (`pxh>`):
```
commander takeoff      # the drone lifts off — visible in Gazebo
commander land
```

Success = you see the x500 take off, hover, and land in the Gazebo GUI. That completes
PRD Phase 1 ("a working simulated drone visibly flying").

## Phase 2+ (later) — ROS 2 ↔ PX4 bridge, to connect our decision engine

- Build the **Micro XRCE-DDS Agent** and run `MicroXRCEAgent udp4 -p 8888` alongside PX4.
- Add `px4_msgs` to a colcon workspace so our `flight_interface/` can subscribe to
  telemetry and publish high-level offboard setpoints — the decision engine stays the
  same; only `flight_interface/` changes.
- Script `03_px4_ros2_bridge.sh` will be added for this once Phase 1 is confirmed.

## Troubleshooting

- **Gazebo window doesn't appear / black:** confirm WSLg (`echo $DISPLAY` should be set);
  update the NVIDIA Windows driver; `glxinfo -B` renderer must not be `llvmpipe`.
- **Disk full during PX4 build:** free C: (Docker disk), or move `~/PX4-Autopilot` and the
  build out of the VHDX growth path; re-run `02_...`.
- **`make px4_sitl` first run is slow:** it downloads the Gazebo model/world assets once.
- **Low RAM (16 GB):** close other apps + the browser while the sim runs; optionally cap
  WSL memory in `C:\Users\<you>\.wslconfig` (`[wsl2]\nmemory=12GB`).
