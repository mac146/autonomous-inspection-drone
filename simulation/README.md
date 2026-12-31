# Drone inspection simulation (ROS 2 Jazzy + Gazebo Harmonic)

> **To fly the drone, use the cockpit:** `fly.bat` on Windows or `bash simulation/cockpit.sh`.
> See the main README. The code is in `cockpit/`: `server.py` (simulator and web page),
> `control.py` (flying, safety limits, autopilot), `world.py` and `layout.py` (the site),
> `evaluate_perception.py` (detector accuracy). The rest of this page covers the older
> ROS-based demo.

An AI-decision-layer testbed: the existing pure-Python core (`perception →
environment_state → decision_engine → safety_policy`) autonomously flies a drone
through an inspection mission in Gazebo. **No PX4 required** — the drone is
commanded kinematically via Gazebo's `VelocityControl`, so the decision layer can
be exercised end-to-end today. PX4 SITL can replace the sim model later by
swapping only the pose/cmd plumbing, not the AI core.

## Layout

```
simulation/
  setup/          one-time install scripts (ROS 2 Jazzy + Gazebo; PX4 build)
  worlds/
    inspection.sdf   self-contained world: ground, a tower to inspect, the drone
  bridge/
    decision_node.py ROS 2 node = the AI core driving the drone
  run_sim.sh      launch: Gazebo + ros_gz bridge + decision node
```

## Prerequisites

Run `setup/01_install_ros2_gazebo.sh` once (inside the Ubuntu-24.04 WSL distro).
That installs ROS 2 Jazzy + Gazebo Harmonic + the `ros_gz` bridge.

> **WSL networking:** keep the distro on the **default NAT** networking mode.
> WSL *mirrored* mode breaks ROS 2 (FastDDS) discovery, so nodes can't find each
> other. (See the note in `~/.wslconfig`.)

## Run

```bash
# inside Ubuntu-24.04 WSL:
cd /mnt/c/Users/<you>/autonomous-inspection-drone/simulation
./run_sim.sh            # headless (prints the decision trace; good for CI)
./run_sim.sh gui        # with the Gazebo window via WSLg
RUN_SECONDS=60 ./run_sim.sh    # stop after N seconds
```

The node self-terminates when the mission completes.

## What the mission does

1. **Approach + climb** the tower (`CONTINUE_INSPECTION`).
2. **Detect** the seeded anomaly at z≈9–11 (high confidence) → **`INVESTIGATE_ANOMALY`**:
   close in and dwell, record the finding.
3. **Resume** the ascent once investigated (the finding is in
   `previous_inspection_results`, so it is not re-triggered).
4. **Return to base** once the tower is inspected to the top, or sooner if the
   safety policy forces it (e.g. low battery) → **`MISSION COMPLETE`**.

Every velocity command is the *approved* action from the safety policy, never a
raw engine output — the deterministic safety layer is never bypassed.

## Data flow

```
/model/drone/pose (gz)  --ros_gz-->  decision_node
    perception.Observation -> EnvironmentState
    DecisionEngine.decide() -> SafetyPolicy.validate()
    approved Action -> velocity setpoint (P-controller)
decision_node  --ros_gz-->  /model/drone/cmd_vel (gz)
```
