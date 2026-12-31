# Making it real: research and plan

The skeleton proved the pipeline (perception → state → decision → safety → sim). To
make it *real* we must answer one question honestly — **where does an adaptive
decision layer actually beat fixed rules for inspection drones?** — then build for
that, with real physics and real metrics. This document is the evidence base and the
plan.

## 1. Where an AI decision layer is actually useful (and where it isn't)

A classifier/decision model does **not** help everywhere. For simple, clear-cut,
fully-planned coverage (fly a fixed lawnmower path, image everything), a fixed rule is
cheaper, faster and more predictable — our own `pipeline` benchmark showed this.

The literature converges on where adaptive decisions pay off:

- **Battery / flight-time is the binding constraint, and targets are prioritized.**
  A failure analysis of offshore-wind inspection ranks the **battery as the most
  critical component** ([Robotics 10(1):26](https://doi.org/10.3390/robotics10010026));
  autonomous turbine inspection is **limited by flight time**, forcing splits across
  passes/drones ([arXiv 1901.05510](https://arxiv.org/pdf/1901.05510)).
- **Which detected anomaly to investigate, given remaining battery, is an open
  problem.** Offshore-wind inspection is modelled as **priority-weighted routing under
  a limited energy budget**; a *sequential* version that updates battery, position and
  revised priorities after each inspection — i.e. **adaptive replanning** — is named as
  future work, not a deployed system ([arXiv 2612.22718](https://arxiv.org/pdf/2612.22718)).
- **Learned/adaptive beats fixed coverage when high-value features are sparse.**
  LAIP learns to sample broadly then **switch to close inspection on high-value areas**
  and outperforms fixed baselines ([NSF PAR](https://par.nsf.gov/servlets/purl/10579763));
  adaptive IPP policies win mainly on **compute efficiency and performance under varied
  missions** ([CAtNIPP](https://openreview.net/pdf?id=cAIIbdNAeNa),
  [map-agnostic IPP](https://arxiv.org/html/2410.17166)).

**Conclusion — the target use case:** *battery-constrained inspection of many
prioritized assets with uncertain detections*, e.g. an **offshore wind farm or a
power-line corridor**, where each flight must adaptively decide — per asset — to
**investigate / skip / revisit / return-to-recharge** to maximise *high-value* coverage
per charge. This is exactly where our `tight_battery` and `revisit_memory` results
already showed the AI brain winning; we now make the *physics, energy and targets real*
so the win is credible, not synthetic.

## 2. Real stacks and physics surveyed

| layer | real-world option | our choice & why |
|---|---|---|
| flight control | PX4 / ArduPilot (SITL) | PX4 SITL later (network-gated); not needed to study *decisions* |
| ROS 2 autonomy | [Aerostack2](https://github.com/CoreSenseEU/aerostack2), [aerial-autonomy-stack](https://github.com/mini-1235/aerial-autonomy-stack) | reference architecture; we keep our thin interfaces compatible |
| **flight dynamics** | [gym-pybullet-drones](https://arxiv.org/pdf/2103.02142), [RotorPy](https://arxiv.org/pdf/2306.04485) (Python + aero) | **adopt** — real rigid-body + rotor physics in Python, no network/Gazebo dependency |
| comms | MAVSDK / MAVROS | only relevant once on PX4 |

The current kinematic `VelocityControl` (velocity = motion) is replaced by **real
quadrotor dynamics**: rotor thrust/torque, gravity, drag, 6-DOF rigid body, and a
**physics-based energy model** (power draw → battery), so "battery" stops being a fake
per-action cost and becomes what the literature says it is — the binding constraint.

## 3. Build plan (incremental, test-driven, each step committed)

Each step must *measurably* improve realism or the decision comparison — no building
for its own sake.

1. **Real quadrotor dynamics** — a validated rigid-body + rotor model (numpy), driven by
   a cascaded position/velocity controller. *Test:* hovers at `m·g` thrust, follows
   waypoints, energy integrates correctly.
2. **Physics-based energy model** — power from thrust/airspeed → battery %. *Test:*
   hover drain rate and distance-vs-energy match expected trends; replaces fake costs.
3. **Real mission & targets** — a wind-farm / power-line layout with real geometry,
   priorities and defect locations; legs cost *energy from the physics sim*.
4. **Realistic perception** — detections with precision/recall calibrated to inspection
   literature (and a path to a real detector), feeding `Observation`.
5. **Realistic benchmark** — re-run AI-vs-rules on the real physics + real energy + real
   mission, reporting the literature's metrics: **high-value coverage per charge,
   missed high-priority defects, energy per useful inspection, return-before-empty**.

Success criterion: on the *realistic* benchmark, does the adaptive decision layer still
beat fixed rules on high-value-per-charge — and by how much? If not, we report that
honestly (the PRD's stance).

## 4. Status (31 December 2026)

| step | state |
|---|---|
| 1. Real quadrotor dynamics | done (`dynamics/quadrotor.py`) |
| 2. Energy model | done (`dynamics/energy.py`) |
| 3. Wind-farm mission | done, plus random layouts (`missions/wind_farm.py`) |
| 4. Realistic perception | **done for photos** (section 6); the simulator still uses the simple rust detector |
| 5. Realistic benchmark | done for the local engines; Jev not run yet |

The camera detector (`perception/camera_detector.py`) found 56 of 56 defects with no false
alarms in 127 clean views, on simulated images it was not tuned on. That shows the images
are easy, **not** that the detector is good: it only looks for rust colour. Published
detectors on real blade photos report about 93% precision and recall
([WTB-DINO](https://pmc.ncbi.nlm.nih.gov/articles/PMC12923570)), and accuracy can collapse
on a different site (average precision 0.995 falling to 0.223 in
[BladeNet](https://arxiv.org/pdf/2112.00556)). So the benchmark keeps its assumed noise.

### Next, in order

1. **Run Jev on the random layouts** against `budget_planner`. This answers the project's
   main question, and needs an API key.
2. **Collect photos of healthy blades**, ideally from your own drone and site, then retrain
   and retest. This is now the detector's main gap.
3. **Build a larger simulator site where battery really limits the mission.** On the current
   four turbines a close look costs seconds, so energy budgeting has nothing to decide; the
   autopilot therefore passes battery level only.
4. **Move from PX4's built-in physics to a real flight controller** (hardware in the loop),
   then a small real drone.

## 5. Flying on PX4

The cockpit autopilot flies PX4 v1.18 with its built-in physics (SIH); Gazebo draws the
picture. Flight code sees only PX4's own position estimate. The scores below use the true
position (one run per wind speed, `simulation/cockpit/evaluate_flight.py`):

| wind | both defects found | landed on pad | closest to a tower | landing miss | mean / max position error |
|---|---|---|---|---|---|
| 0 m/s | yes | yes | 2.18 m | 0.23 m | 0.43 / 0.92 m |
| 4 m/s | yes | yes | 1.89 m | 0.34 m | 0.46 / 1.09 m |
| 8 m/s | yes | yes | 1.71 m | 0.20 m | 0.29 / 0.70 m |
| 12 m/s | no | no | 0.90 m | blown 263 m away | 0.31 / 0.88 m |

The 12 m/s failure led to two protections: no takeoff above 10 m/s, and an immediate
landing once the drone is pushed 2 m outside its area. In a repeat at 12 m/s with the
takeoff check bypassed, it landed 59 m away but passed 0.29 m from a tower. **Sudden
strong wind in flight is therefore still unsafe**; only the takeoff check prevents it.

Limits: constant wind with no gusts, a generic small quadrotor, one run per condition, and
defects "seen" geometrically in these runs rather than by the camera.

## 6. Damage detection on real photos

`perception/train_blade_detector.py` trains on 1,065 labelled blade photos (six defect types,
CC BY 4.0). A frozen, pretrained MobileNetV2 feeds a small trained network. Scores are on
photos not used for training; near-copies are kept on one side of the split.

| | defects found | alarms on real damage |
|---|---|---|
| New detector, 3 different splits | 73% to 77% | 84% to 88% |
| Old rust-colour rule, same photos as split 0 | 8% | 35% |

- "Found" means a detection overlaps the labelled defect (IoU at least 0.1). Outlines are
  rough: only 21% to 24% reach the usual, stricter 0.5.
- On damage-free areas cut from held-out photos it raised a false alarm on 10% (13 of 128),
  or 14% where the area had visible texture. It has not been tested on whole healthy blades.
- About a third of the photos have a near-copy in the set and some are edited. That did not
  inflate scores: the dataset's own split, which ignores copies, gives 72%.
- **Do not use it on simulator images:** it raised false alarms on 67% of clean simulated
  views (31 of 46). The cockpit keeps the rust-colour detector, which only suits the simulator.
- It says nothing yet about a different wind farm, camera or drone.

With the measured miss rate (27%), `budget_planner` still catches about 0.32 more of the
high-priority defects than the rules at any false-alarm rate tried (5%, 20%, 40%):

    python run_flight_comparison.py --miss 0.27 --false-alarm 0.2
