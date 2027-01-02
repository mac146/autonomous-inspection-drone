# Autonomous Inspection Drone

**A drone that inspects wind turbines and conveyor belts by itself. It flies around cranes that are not
on its map, and decides what deserves a closer look before its battery runs out.** It runs on real flight
software (PX4) in simulation, with a damage detector trained on photos of real turbine blades.

[![Demo: the drone finds damage on a turbine blade](docs/media/demo.gif)](docs/media/short.mp4)

*Click for the full film (63 seconds): two simulated flights, with no human input after takeoff. The
damage is real: photos of cracked, burnt and peeling blades that the detector never saw in training.*

## What it does

1. **Finds each turbine** with LiDAR, because maps and GPS are metres off, and sees with its
   camera at what angle the blades stopped.
2. **Scans both sides of every blade** with a zoom camera that keeps the blade centred.
3. **Spots damage** and stops in front of it until several photos agree.
4. **Decides** whether a closer look is worth the battery, keeping enough for the high-priority
   turbines still ahead. What it has no battery to examine is still reported, and marked so.
5. **Steers around what is not on its map** (cranes, masts, trees), seen with an all-round LiDAR. What
   it cannot reach it skips, and says so.
6. **Changes its battery and carries on** when one battery is not enough for the whole site.
7. **Flies home and writes a report** with photos, positions and what it could not check. Each damage
   gets a likely type and a rough size, and is compared with the last flight: new, seen before or grown.

Before takeoff it can read maintenance notes (`--notes`) and go first to the turbines they call urgent.

On a **conveyor belt** it reads the heat of every roller, goes back to the ones it is unsure of, closer or from
the other side, and names those that are failing.

Apart from the drone, a C++ program [works out a phone's path without GPS](cpp/odometry/README.md), from
its camera and motion sensors. The drone does not use it yet.

A separate safety layer checks every decision: distance to blades, wind, battery, flight area.

## How well it works

| Test, in simulation unless it says otherwise | Result |
|---|---|
| Whole inspections on PX4 with photos of real damage, 7 flights, before battery changes were added | 93 of 98 damages found, 3 false reports (the version before: 23 of 28, 1 false) |
| The newest version, which changes its battery on the way, 2 flights | 25 of 28 found, 1 false report, battery changed in both (with four flights made while building it: 76 of 84, 3 false) |
| Naming the type of damage in flight, 2 flights | named 22 of 24, 20 of them correctly |
| The same among cranes that are not on the map, 1 flight, detector before | 10 of 14 found, 1 false report, never closer than 1.7 m to an obstacle |
| Conveyor belt with a heat camera on PX4, 12 flights | all landed, 41 of 54 failing rollers found, among them all 36 that ran at least 14 degrees warmer than the belt, 4 false alarms (a single plain pass: 41 found, 40 false alarms) |
| Obstacles that are not on the map, 100 random sites, idealised drone | 0 crashes, against 58 without avoidance |
| The same on PX4 in gusty wind, 7 flights | all landed, no contact |
| Position without GPS, 20 simulated walks of 20 m | 0.64% drift (13 cm), worst 1.3% |
| Detector alone through the zoom camera, 4 layouts | 51 of 56 damages found, no false alarm on 205 healthy spots (the one before: 46 and 5) |
| **Photos a real drone took** of a turbine it never saw, 48 photos, checked after landing | 84 of 113 marked damages found, alarm on 14% of unmarked squares |
| Battery planning: 12 turbines, too little battery for all, PX4 | all 3 serious defects found in 5 of 5 flights |
| Gusty wind, 5 m/s average, close to the blades, PX4 | 14 of 14 flights landed, no contact |
| Choosing where to look, 200 random wind farms, idealised drone | 84% of serious defects, against 44% with fixed rules |

Two more flights froze on a known fault of the test setup and are not counted. Raw data:
[recorded_results/](recorded_results/). Method and failures: [RESEARCH.md](RESEARCH.md).

**What it cannot do yet:** it has never flown on real hardware. The small detector it uses in flight does
not work on photos of another real turbine: 53 of 113 marked damages found, with an alarm on 950 of
1,998 squares without marks. The larger one that checks photos after landing does much better (84 and
278), but still misses one in four, and that is one turbine, with the alarm level picked after seeing
these results ([RESEARCH.md](RESEARCH.md) section 6). The estimated damage sizes have not been checked
against the true ones. In the film's flights it found 10 of 14 damages with one
false report, and 2 of 3 failing rollers with none. The newest versions still miss one damage in ten to
twenty there. On a laptop too busy to judge the photos in time, one flight found only 6 of 14.
The detector misses faint damage,
and on photos of whole healthy blades from another source it raised false alarms on 34 to 44%. The back of a
blade behind the tower stays unseen, and the back is skipped when the wind blows towards it.

## Try it

With the simulator installed ([section 3](#3-run-the-3d-simulation-ros-2-jazzy--gazebo) and
`bash simulation/setup/03_install_px4.sh`), on Windows:

| Double-click | You get |
|---|---|
| `fly_photos.bat` | the flight in the film; press **Inspect for me** |
| `fly.bat` | a small site, and you can fly it yourself |
| `fly_farm.bat` | 12 turbines, too little battery for all of them |
| `fly_photos.bat --site obstacles_photos --seed 205` (in a terminal) | cranes that are not on its map |
| `check_photos.bat` | drag your own blade photos onto it for a damage report |

The film's flight also needs `bash simulation/setup/04_blade_detector_data.sh --network-only`
(14 MB). On Ubuntu, run `bash simulation/cockpit.sh --site photos --wind 4`.

## Does an AI decision layer help?

The project began with that question, and measures it with no assumed winner: planning the battery
beats fixed rules, and a hosted AI model only ties with the planner, except when it reads
free-text maintenance notes (tested on made-up notes). See **[COMPARISON.md](COMPARISON.md)**.

## Architecture

```
perception → environment_state → decision_engine → safety_policy → flight_interface → (Gazebo / PX4)
                                        ^                  ^
                               replaceable AI/rule   deterministic, NEVER bypassed
```

The decision layer only chooses **high-level actions** — it never issues motor
commands, and the deterministic safety layer validates every decision. Interchangeable decision engines:

| engine | what it is | keys? |
|---|---|---|
| `rule_based` | fixed thresholds on confidence + battery | no |
| `ai_heuristic` | a small hand-written policy weighing battery/distance/confidence | no |
| `budget_planner` | sets energy aside for high-priority targets before spending it | no |
| `jev` (TypeSafe System One) or OpenRouter models | a hosted decision model | yes |

**Actions:** `CONTINUE_INSPECTION · INVESTIGATE_ANOMALY · REVISIT_LOCATION · SKIP_LOW_PRIORITY_TARGET · PAUSE_INSPECTION · RETURN_TO_BASE`

---

## Fly the drone (one window)

On Windows, double-click **`fly.bat`**. It starts the simulator out of sight and opens
one browser page with the live view, the controls and an **Inspect for me** button.
On Ubuntu 24.04, run `bash simulation/cockpit.sh`. Install the simulator first (section 3).

| Key (hold) | Action |
|---|---|
| `W` `S` `A` `D` | forward, back, left, right |
| `↑` `↓` | up, down |
| `Q` `E` or `←` `→` | turn |
| `Space` | stop and hover |

Let go and the drone hovers. It also stops if the page loses focus or connection, keeps
clear of towers and blades, and returns by itself when the battery is critical.
Close the terminal window to stop everything.

### Real flight software

`bash simulation/setup/03_install_px4.sh` (once, in Ubuntu) installs the official PX4
autopilot, about 6 MB. The cockpit then flies on PX4 automatically: noisy GPS, motor and
arming checks, tilt, inertia and wind. Without it you get an idealised drone.

    fly.bat --wind 5                         wind in m/s (default 3; no takeoff above 5)
    fly.bat --wind-to turbines               the autopilot refuses: a squall could push it into a tower
    fly.bat --flight simple                  the idealised drone

**Inspect for me** checks each turbine with the nose camera. `--engine rules`,
`--engine heuristic` or `--engine budget` (default) picks who makes the decisions.

Every flight is saved in `flights/<date-time>/`: the route, decisions, defect photos and a
**`report.html`** with the defects, the turbines checked and not reached, and what changed
since the last flight of that site. The cockpit links to the latest one.

---

## 1. Run the comparison (no install, no keys)

Pure standard library. Rule-based vs the local heuristic across three scenarios:

```bash
cd autonomous-inspection-drone
python run_benchmark.py        # single scenario, rule-based vs AI
python run_comparison.py       # 3 scenarios (clear / tight-battery / revisit-memory)
python run_flight_comparison.py  # wind farm with real flight energy (needs numpy, rotorpy)
python -m pytest tests/        # or: python -m unittest discover -s tests
```

Output is a side-by-side metric table + `results/comparison_ai_vs_rules.json`.

## 2. Run with the AI brain (Jev / TypeSafe, or OpenRouter)

Provide a key (see `.env.example`) — copy it to `.env`, **or** export the variable,
**or** point `DRONE_AI_ENV` at an existing `.env`:

```bash
export TYPESAFE_API_KEY=...            # the Jev classifier
AI_PROVIDER=typesafe AI_MODEL=jev-latest python run_comparison.py

# or an OpenRouter model:
export OPENROUTER_API_KEY=...
AI_MODEL=deepseek/deepseek-v4-flash python run_comparison.py
```

The hosted model runs on a background thread (its latency never stalls the control/
safety loop) with retry-on-failure; the safety layer validates every decision.

## 3. Run the 3D simulation (ROS 2 Jazzy + Gazebo)

Needs the **Ubuntu 24.04** WSL distro (or native Ubuntu 24.04). One-time install:

```bash
bash simulation/setup/01_install_ros2_gazebo.sh    # ROS 2 Jazzy + Gazebo Harmonic + ros_gz
```

> **WSL note:** keep the distro on **default NAT** networking. WSL *mirrored* mode
> breaks ROS 2 (FastDDS) discovery. See `simulation/README.md`.

Then, inside the Ubuntu-24.04 shell:

```bash
cd simulation

# Single drone flying an inspection mission (AI or rule-based):
AI_PROVIDER=typesafe AI_MODEL=jev-latest ./run_sim.sh gui     # with the Gazebo window
./run_sim.sh                                                   # headless (prints decisions)

# Side-by-side demo: rules-drone vs Jev-drone, recorded to mp4:
AI_MODEL=jev-latest ./record_compare.sh                        # -> ~/sim/compare_demo.mp4
```

Recording uses a virtual display (Xvfb) + ffmpeg, so it works headless:
`sudo apt-get install -y ffmpeg xvfb x11-utils`.

PX4 SITL (optional flight dynamics) is in `simulation/setup/02_build_px4_gazebo.sh`.

## 4. Check real drone photos for blade damage

On Windows, drag a folder of photos onto **`check_photos.bat`**. The report opens by itself and is
saved next to the folder, as `<folder>_report`. Or, from the Ubuntu shell:

```bash
bash simulation/setup/04_blade_detector_data.sh --careful        # once, 89 MB
python3 perception/inspect_photos.py MY_PHOTOS --out report       # then open report/index.html
```

It looks at every square of 640 pixels, about a second each, so a large photo can take a minute. No GPU.
On 48 photos of a turbine it had never seen it found 84 of 113 marked damages, with an alarm on 14% of the
squares without marks. So have a person look at what it reports, and remember that **"nothing found" does not
mean a blade is healthy**. Results and limits are in [RESEARCH.md](RESEARCH.md) section 6.

`--quick` uses the drone's own small detector instead (set up with `--network-only`, 14 MB): about half a
second per photo, but unreliable on turbines it has not seen.

Trained on two photo sets: "Multiclass Dataset for Intelligent Detection of Wind Turbine Blade Defects Using
Drone Imagery" ([doi 10.6084/m9.figshare.30210175](https://doi.org/10.6084/m9.figshare.30210175),
CC BY 4.0) and WTBs2025 ([doi 10.6084/m9.figshare.28876406](https://doi.org/10.6084/m9.figshare.28876406), CC0).
It looks through Meta's DINOv2-small (Apache 2.0).

## Layout

```
environment_state/   structured state handed to the decision layer
perception/          damage detector for real photos, zoom camera, turbine finding
decision_engine/     rule_based · budget_planner · ai_adapter (+ heuristic) · openrouter_model · typesafe_model
safety_policy/       deterministic validation + fallback (never bypassed)
benchmarking/        repeatable scenarios, metrics, runner
simulation/          Gazebo worlds, ROS 2 bridge nodes, run/record scripts, setup
conveyor/            thermal inspection of conveyor rollers: looks again where it is unsure
cpp/                 the flight-safety code in C++
phone/               records an Android phone's camera and motion sensors over USB
tests/               unit tests
run_benchmark.py     single-scenario benchmark
run_comparison.py    3-scenario AI-vs-rules comparison
COMPARISON.md        methodology + results + conclusion
```

## Requirements

- **Core + comparison:** Python 3.10+, standard library only (hosted models use `urllib`).
- **Simulation:** ROS 2 Jazzy + Gazebo Harmonic on Ubuntu 24.04 (install script provided);
  `ffmpeg`/`xvfb` for recording.

## Credits

Blade photos in the film and in `simulation/assets/blade_photos/`: "Multiclass Dataset for
Intelligent Detection of Wind Turbine Blade Defects Using Drone Imagery",
[doi 10.6084/m9.figshare.30210175](https://doi.org/10.6084/m9.figshare.30210175), CC BY 4.0;
cropped and recoloured.

## Licence

The code is under the [MIT licence](LICENSE). The blade photos, and the detector trained on them, come from a
dataset under CC BY 4.0: see [their credits](simulation/assets/blade_photos/README.md).
