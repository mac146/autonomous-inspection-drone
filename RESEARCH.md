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
| 4. Realistic perception | **done for photos** (section 6), and flown in the simulator on photos of real damage (section 7) |
| 5. Realistic benchmark | done; Jev ties with the budget planner on 10 layouts (see COMPARISON.md) |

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
picture. Flight code sees only PX4's own position estimate; scores use the true position.
Wind is an average plus random gusts (20% spread). Full missions, run with
`simulation/cockpit/evaluate_flight.py`:

| average wind | strongest gust | valid flights | found both defects | back on the pad | closest to a tower |
|---|---|---|---|---|---|
| 4 m/s | 6.9 m/s | 27 | 27 | 27 | 1.35 m |
| 5 m/s | 8.9 m/s | 21 | 21 | 21 | 1.86 m |
| 6 m/s | 9.1 m/s | 4 | 0: turned back | 4, within 2 m | 2.85 m |
| 8 m/s | 12.5 m/s | 4 | 0: turned back | 0: landed 8 to 33 m away | 2.19 m |

Four more flights (one at 4 m/s, three at 5 m/s) froze and are not counted. In all four, PX4
failed to save its settings, which the test changes twice a second to create gusts. No other
flight had that failure or froze. In one early 4 m/s flight the motors were still running 15 s
after landing. The landing command is now repeated, and in the 22 valid flights since, every
drone stopped its motors.

**Sudden squalls** (5 m/s rising to 9 or 12 m/s in 3 s, one flight per direction):

| wind blows | 12 m/s, no protection | 12 m/s, protected | 9 m/s, protected |
|---|---|---|---|
| towards the turbines | **hit a tower** | **hit a tower** | missed by 0.64 m |
| other three directions | no hit, landed 78 to 103 m away | no hit, landed 29 to 40 m away | no hit, landed 8 to 29 m away |

What this led to:

- **The autopilot does not inspect when the wind blows towards the turbines**, and goes home if
  it turns that way. About 9.5 m/s overpowers this drone; after that it goes where the wind
  goes, and no reaction is quick enough 5 m from a tower.
- **No takeoff above 5 m/s average wind.** It heads home at 7.5 m/s and lands at 9.5 m/s.
- The drone works out the wind from its own lean and motion, about 1 m/s off on average. This
  needs a drag value measured for each real drone (`DRAG` in `px4_link.py`).
- It slows down when flying into wind, and climbs before moving sideways.

An earlier version of this section reported success at 8 m/s. That was in perfectly steady
wind and did not hold up: with gusts, none of the first 24 missions was completed.

Limits: a generic small simulated quadrotor; a squall that arrives from a new direction is not
tested; defects are "seen" geometrically in these runs rather than by the camera.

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
  or 14% where the area had visible texture. Whole healthy blades are much worse; see below.

**Whole healthy blades** (`perception/evaluate_healthy_blades.py`; photos of six small blades from
Utah Valley University, 200 of each kind, average of 3 splits). Share of photos with an alarm:

| trained on | healthy, indoor | healthy, outdoor | faulty, indoor | faulty, outdoor |
|---|---|---|---|---|
| damage photos only (the saved model) | 34% | 44% | 80% | 77% |
| plus healthy outdoor photos | 3% | (trained on) | 37% | (trained on) |
| plus healthy indoor photos | (trained on) | 16% | (trained on) | 42% |

So the saved model raises a false alarm on about 4 in 10 healthy blades of a kind it never saw.
Adding healthy photos cuts that sharply, but it then also flags only
about 4 in 10 faulty blades instead of 8 in 10: it mostly becomes quieter, not better. The saved model is therefore
unchanged. It needs damaged **and** healthy photos from the same real site.

- About a third of the photos have a near-copy in the set and some are edited. That did not
  inflate scores: the dataset's own split, which ignores copies, gives 72%.
- **Do not use it on the plain simulator sites:** it raised false alarms on 67% of their clean
  views (31 of 46). They keep the rust-colour detector. Zoomed in on the realistic `photos` site
  it does work: see section 7.
- These numbers do not carry over to a different wind farm, camera or drone; see below.

**Another turbine, photographed by a real drone** (`perception/evaluate_real_drone.py`, run on
GitHub's computers). 48 photos of the Nordtank turbine in Denmark
([doi 10.17632/hd96prn3nc](https://doi.org/10.17632/hd96prn3nc.2), CC BY-NC 3.0, used only for
testing), damage marked by Gohar et al. Cut into squares of 640 pixels:

| alarm threshold | marked damage found | squares without marks that raised an alarm |
|---|---|---|
| 0.5 | 53 of 113 (47%) | 950 of 1,998 (48%) |
| 0.7 | 35 (31%) | 720 (36%) |
| 0.9 | 22 (19%) | 390 (20%) |
| 0.95 | 13 (12%) | 232 (12%) |

At every threshold it alarms about as often where nothing is marked as it finds marked damage: far
too unreliable to use. It is not blind, though. Heads trained the same way on the same photos score a
damaged square above an unmarked one 66% to 70% of the time, where guessing gives 50%. Squares of 1,024 pixels were worse (37 of 110 found, alarms on
408 of 736). The comparison is rough: unmarked squares include background, and some damage may be
unmarked. The good scores in simulated flights use photos from the training source, and do not
show that it would work on a real turbine.

**A detector for another turbine** (`perception/train_many_turbines.py`, on GitHub's computers). Three
changes were tried: 3,695 more photos (WTBs2025), 430 frames of healthy full-size blades
([Risø videos](https://data.mendeley.com/datasets/6nzbdvjn87), CC BY 4.0), and a stronger frozen network,
DINOv2-small, in place of MobileNetV2. Averages of three runs on the same 48 Nordtank photos, which were
never trained on, at alarm level 0.9. "Ranking" is how often a damaged square scores above an unmarked one:

| network | trained on | found | alarms on unmarked squares | ranking | alarms on 120 healthy frames |
|---|---|---|---|---|---|
| MobileNetV2 | old photos | 20% | 21% | 68% | 2 to 10 |
| MobileNetV2 | old and new | 17% | 11% | 79% | 7 to 11 |
| MobileNetV2 | old, new, healthy | 15% | 12% | 78% | 1 to 4 |
| DINOv2 | old photos | 55% | 16% | 83% | 11 to 15 |
| DINOv2 | old and new | **76%** | 13% | **92%** | 7 to 12 |
| DINOv2 | old, new, healthy | 68% | 11% | 90% | 0 |

- **The network mattered most.** More photos helped both networks. Healthy frames removed the alarms on other
  frames of the same turbine, but hardly changed those on Nordtank, and cost some finds.
- **The saved one** (`perception/careful_detector.py`) finds 84 of 113 with an alarm on 278 of 1,998
  unmarked squares (14%). The level 0.9 was picked after seeing these results, so expect somewhat worse
  elsewhere. At 0.95, the level the training photos chose, it is 65 of 113 and 166 (8%).
- On held-out WTBs2025 photos it finds only 22% of the defects by the overlap rule above.
- It needs about a second per square, too slow for the drone, so it checks photos after landing.

With the measured miss rate (27%), `budget_planner` still catches about 0.32 more of the
high-priority defects than the rules at any false-alarm rate tried (5%, 20%, 40%):

    python run_flight_comparison.py --miss 0.27 --false-alarm 0.2

## 7. Flying with the real-photo detector

The `photos` site puts 14 photos of real damage and 8 of real healthy surface on the blades of
six turbines. All come from the part of the dataset the detector was not trained on, and were
picked for having enough blade around the damage, before the detector was run on them
(`perception/make_blade_patches.py`). A zoom camera on its own gimbal takes the pictures.

**Detector alone**, pictures taken in Gazebo at inspection distance (3.9 m in front, 6.4 m
behind), three layouts (`perception/evaluate_zoom_photos.py`):

| Side | Damages found | False alarms on healthy spots |
|---|---|---|
| Front | 19 of 22 | 2 of 30 |
| Back | 17 of 20 | 2 of 27 |

**Then it was also trained through the zoom camera.** In flight, 20 of 23 missed damages were in plain view
(the tower hid the other 3): the detector had learnt from ordinary photographs and never seen damage the way the drone
does. `perception/make_zoom_photos.py` puts damage from the *training* photos on simulated blades and
photographs it like the drone, and `perception/train_zoom_head.py` trains on both kinds. Its
threshold was chosen on validation photos. On the held-out photos above, four layouts, same pictures for both:

| Detector | Damages found | False alarms on healthy spots |
|---|---|---|
| Ordinary photos only | 46 of 56 | 5 of 205 |
| Ordinary and zoom photos | 51 of 56 | 0 of 205 |

Two whole flights with it: 12 of 14 on layout 0 (8 of 14 before, same program otherwise except for the true-height
repair in section 8) and 11 of 14 with one false report on layout 21, which had never been flown. That false report
is real damage, reported 1.2 m from its place, where 1 m is allowed; it counts as a miss and as a
false report. More flights are needed to be sure of the gain.

**Whole flights on PX4**, 4 m/s wind, no human input (`simulation/demo/record_flight.py`).
Each
version came from looking at what the one before it missed, so layouts 0 and 7 were used for tuning.
**Layout 11 was not.**

| Version | Layout | Damages found | False reports | Closest to a turbine |
|---|---|---|---|---|
| First complete flight | 0 | 7 of 14 | 1 | 2.59 m |
| Stops for a first sighting (this is the film) | 0 | 10 of 14 | 0 | 2.62 m |
| same | 7 | 7 of 14 | 3 | 2.58 m |
| Scans up to the blade tips, rounder tips | 0 | 10 of 14 | 1 | 2.48 m |
| same | **11** | 9 of 14 | 3 | 2.91 m |

All five landed on the pad by themselves after 13 to 15 minutes, with at least 16% battery left. All
four false reports of the last version are 5.6 to 6.1 m from the hub, at the tip, which the detector
takes for a broken blade. That version also spends more battery on scanning, so it took only one close look
in two flights; a close look is what rejects false alarms. Both are open problems.

What the first flights taught:

- **GPS and map errors of a few decimetres are enough to miss a 0.5 m wide blade.** The camera
  now finds the blade in its own picture and keeps it centred.
- **Waiting for three agreeing photos lost 5 of 7 missed damages:** the detector had seen them, but the
  drone had flown on. It now stops at the first suspicious photo until it is sure.
- **Damage it had no battery to examine was not reported at all.** Now it is, marked as such.
- Detections beside the blade (a tree, the tower) are ignored.

Limits: the photos lie flat on a clean, evenly lit blade, with no motion blur, glare or rain. Each
layout has 14 damages, so one more or less is 7 points. The same 32 photos are shared by all layouts.
The back of a blade behind the tower cannot be seen from where the drone flies.

**Blades in gusty wind** (5 m/s average, gusts to about 8; `flight_blades_gusty.json`): 14 valid
flights, all landed, closest 1.43 m from any part of a turbine. The version before, with narrower
margins, hit a blade once in 6 flights; 8 more flights in the same conditions did not reproduce it
(closest 1.14 m), so its cause is not proven.

**Battery planning** (`flight_farm_pace.json`): the drone used to miss the last serious defect on
the 12-turbine farm, because wind makes travel take 24 to 48% longer than planned. It now measures
its own pace: 5 of 5 valid flights found all three serious defects.

One flight in each of those two batches froze when PX4 failed to save a setting that the test
changes. They are not counted.

## 8. Conveyor belts: looking where it is unsure

`conveyor/` inspects rollers with a thermal camera. Instead of a fixed threshold, the drone keeps a
belief for each roller (healthy or failing, how hot, which side glares) and spends battery on the
look that improves its report most. Camera blur, noise and misreadings were measured in Gazebo's
thermal camera. 60 random 1.5 km conveyors, 8 m camera distance:

| Method | Faults found | False alarms per flight |
|---|---|---|
| Looks where it is unsure (`active`) | 75% | 5.0 |
| Looks at the most suspicious | 69% | 4.1 |
| Looks at the hottest | 71% | 7.7 |
| Same look at everything | 71% | 8.4 |

- **From 6 m the advantage nearly disappears:** the first pass is already sharp enough.
- **It loses when healthy rollers run warmer than it assumes:** 44 false alarms per flight, and two of
  the simpler methods score better. It should learn the normal temperature of a site; it does not yet.
- **Memory helps:** remembering each roller's temperature between flights raised faults found from
  73% to 82% by the fifth flight, with slightly fewer false alarms.

**Whole flights on PX4**, 90 m belt, 60 rollers, 3 m/s wind with gusts, map up to 0.5 m wrong
(`conveyor/fly.py --scored`). All landed. "Before" is `conveyor_flights_before_fixes.json`.

| Flights | Failing | Found | False alarms | One plain pass | Two plain passes |
|---|---|---|---|---|---|
| Conveyors 1 to 6, before | 28 | 17 | 3 | 22, with 17 false | 17, with 2 false |
| Conveyors 1 to 6, now | 28 | 21 | 1 | 22, with 16 false | 21, with 0 false |
| Conveyors 21 to 26, first flown after the repairs | 26 | 20 | 3 | 19, with 24 false | 19, with 0 false |

All 36 rollers at least 14 degrees warmer than the belt were found; the warmest one missed was at 13.3.
On these short belts, returning to doubtful rollers does no better than warning only when a roller is hot
from both sides: 41 found with 4 false alarms, against 40 with none.

What the first flights hid, and the later ones showed:

- **The heading, not the position, was wrong.** Position along the belt is right to 0.2 m, but the heading
  is up to 11 degrees off at first and keeps wandering. Seen from 8 m, that moves the rollers one way on
  the first pass and the other way on the second, so the drone was one roller off on the way back. It now
  estimates its heading error, and compares both passes' temperatures to check the count (`conveyor/count.py`).
- **The height estimate drifts by up to a metre**, which put the rollers outside the part of the picture it
  read. Our simulator hid this, because it measured the true height from PX4's own moving zero. Now the
  drone finds the belt in the picture and corrects its height by it.

All faults and temperatures are simulated from assumptions listed in `conveyor/site.py`.

## 9. After the demo film: fewer false reports, and no more freezes

**Blade photos** (`photo_flights_after_fixes.json`). Damage must now be found twice, the second time with
the background faded out, and the drone scans no faster than photos are judged. The battery plan
counts what is already done at the current turbine, and the landing.

| Layout | 0 | 7 | 11 | 12 | 13 | Together |
|---|---|---|---|---|---|---|
| Damages found, of 14 | 8 | 11 | 11 | 11 | 10 | 51 of 70 |
| False reports | 1 | 0 | 0 | 0 | 0 | 1 |

All five landed, with at least 19% battery left. The five flights of section 7 found 43 of 70 with 8
false reports, but on partly other layouts. Layouts 12 and 13 were new; 0, 7 and 11 had been flown before.
Layout 0 did worse than its earlier 10: single flights differ by a few damages.

**Damage seen but not reported** (`photo_flights_tracking.json`). With the newest detector, two flights
found 23 of 28. Each of the five misses was traced: the detector had seen most of them, but the report was
lost when the battery ran low, the sighting was placed beside the blade because the drone's own position
was off by up to a metre, or the camera looked past the blade. The drone now corrects where it
believes the blades are from its own photos, waits for the last photos before leaving a blade, keeps the
camera on spotted damage and reports before flying home.

| Layout | 7 | 13 | 11 | 22 | 12 | 0 | 21 | Together |
|---|---|---|---|---|---|---|---|---|
| Damages found, of 14 | 12 | 13 | 14 | 14 | 14 | 13 | 13 | 93 of 98 |
| False reports | 0 | 1 | 1 | 0 | 1 | 0 | 0 | 3 |

All seven landed, with at least 15% battery left. Misses on layouts 0, 7 and 21 guided the fixes; on the other
four it found 55 of 56. Of the false reports, one is real damage
put 1.3 m from its place, one a photo of healthy blade and one bare blade.
An earlier step of the same work, also in the file, found 6 of 14 on layout 7 and ran out of battery: the laptop
was busy and judged too few photos. The drone has no cure for that yet.

One flight more, among five cranes and a mast that are not on the map (`obstacles_photos`, layout 205,
`photo_flight_with_obstacles.json`): 10 of 14 found, 1 false report, landed, 1.71 m from the nearest
obstacle at its closest. With avoidance off, the idealised drone hit a crane on this site 5 to 6 s after the start
in 4 of 4 tries (`crane_without_avoidance.json`).

**PX4 freezes** (`px4_freeze_stress.json`). PX4 saves its settings every 2 s while they change, then compares
the file with memory. If the simulated wind changed in between, it waits for simulated time that
cannot advance until the save is done. PX4 now gets no settings file. Under constant wind changes the old
way froze in 11 of 16 runs, the new one in 0 of 16. This was a fault of the test, not of the drone.

## 10. Obstacles that are not on the map

A LiDAR that looks all round and 45 degrees up and down feeds a 3D map of half-metre cells. A planner finds a way
through it, and a last check on the newest scan never lets the drone fly faster than it can stop.

| 100 random sites, 6 obstacles each, idealised drone (`obstacles_simple.json`) | Without | With |
|---|---|---|
| Flights that hit an obstacle | 58 | **0** |
| Turbines finished, of 400 | 239 | 348 |
| Closest to an obstacle | hit | 1.32 m |

It does not finish all: an obstacle may stand exactly where the drone has to be. It then skips that part.

**On PX4**, 4.5 m/s wind with gusts to 8 (`obstacles_px4.json`): 7 of 7 flights landed without contact, closest
1.51 m. An earlier run of layouts 2000 to 2002 gave no result. That was before the freeze fix, which is
the likely cause but is not proven. All three layouts have since been flown.

Not seen: thin wires, things straight above or below, and anything moving was never tested.

## 11. Position without GPS

Method, numbers and limits are in [cpp/odometry/README.md](cpp/odometry/README.md). On 20 simulated walks the
typical error at the end was 0.64% of the distance. The first three recordings of a real phone could not be used:
it was turned too fast, and its two clocks were nine days apart. The clocks are handled now.

## 12. Battery changes, notes, damage type and growth

- **Battery change.** When the battery runs low with work left, the drone flies home, gets a fresh one and
  continues where it stopped. The simulator makes the swap, 30 seconds on the pad.
- **Notes before takeoff** (`--notes`). Plain keyword rules find the urgent ones and those turbines go first;
  a hosted model can read them instead (`--note-reader jev`, paid).
- **Type of damage** (`perception/train_damage_types.py`): five types, or none when it is unsure. On held-out
  photos it named 90% and was right on 92% of those. In two flights it named 22 of 24, 20 of them correctly.
- **Size and growth.** Size is estimated from the picture and the distance. Damage counts as grown only when it
  measures at least 1.5 times as long as last time. The sizes have not been checked against the true ones yet.
- **Faster looks.** A look took 324 ms on the laptop, most of it in one slow multiplication. Moving that
  into the network brought it to 80 ms with ONNX Runtime, 122 ms without.

Six flights on PX4 (`recorded_results/photo_flights_battery_change.json`), 14 damages each:

| Code | Layout | Found | False reports | Obstacles that were not there | Battery changed |
|---|---|---|---|---|---|
| f0ab36d | 41 | 13 | 0 | 1 | no |
| f0ab36d | 42 | 11 | 1 | 4 | yes |
| 13102c1 | 42 | 13 | 0 | 2 | yes |
| 13102c1 | 43 | 14 | 1 | 1 | yes |
| a7ed0c8 | 42 | 12 | 1 | 0 | yes |
| a7ed0c8 | 44 | 13 | 0 | 0 | yes |

Layout 42 flew with a smaller battery (11 minutes instead of 18).

The obstacles that were not there had three causes, each now covered by a test that failed before its repair:
flying slowly for a photo was taken for being blocked; the ground was taken for an obstacle when the
height was 1.5 m off; and Gazebo's LiDAR returns false points at the seam where its picture wraps around.
