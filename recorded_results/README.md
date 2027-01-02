# Recorded results

Raw output behind the numbers in RESEARCH.md and COMPARISON.md, recorded 31 Dec 2026 to 2 Jan 2027.
New runs write to `results/`, which git ignores; copy a file here when a document quotes it.

| File | What it is |
|---|---|
| `flight_reliability_before.json` | First 24 gusty PX4 flights, before the fixes: none completed |
| `flight_round3.json` | 24 flights at 4, 6 and 8 m/s and in squalls |
| `flight_limit.json` | 24 flights at 4 and 5 m/s |
| `flight_landing_fix.json` | 24 more at 4 and 5 m/s, after the landing fix |
| `flight_comparison_before_jev.json` | Decision engines on 200 random layouts |
| `flight_comparison.json` | The same with Jev, on 10 random layouts |
| `farm_comparison.json` | Cockpit autopilot over 200 random 12-turbine farms, ideal drone, no wind |
| `conveyor_8m.json`, `conveyor_6m.json` | Conveyor inspection methods with the measured thermal camera |
| `photo_flights_new_detector.json` | Two whole photo flights with the detector also trained through the zoom camera |
| `photo_flights_tracking.json` | Fourteen photo flights while the drone learnt to follow the blades; the last seven are the newest code |
| `conveyor_flights.json` | Twelve whole conveyor flights on PX4 |
| `conveyor_flights_before_fixes.json` | The first six, before the drone kept count of the rollers and saw the belt's height |
| `conveyor_memory.json` | Conveyor: remembering earlier visits, over five flights |
| `zoom_photos.json` | Real-damage detector on zoom pictures of the `photos` site |
| `real_drone_photos.json` | The damage detector on 48 photos a real drone took of another turbine |
| `real_drone_photos_careful.json` | The careful photo checker on the same 48 photos |
| `many_turbines_mobilenet.json`, `many_turbines_dinov2.json` | Training on more turbines and healthy blades, with the small and the stronger network |
| `photo_flights_battery_change.json` | Six photo flights with battery changes; the last two are the newest code |
| `photo_flights.json` | Scores of the five whole flights on the `photos` site |
| `photo_flights_after_fixes.json` | Five more, after damage had to be found twice |
| `photo_flight_with_obstacles.json` | The same kind of flight among cranes that are not on the map |
| `crane_without_avoidance.json` | That site with avoidance off: the path into the crane |
| `obstacles_simple.json`, `obstacles_px4.json` | Avoiding obstacles that are not on the map |
| `px4_freeze_stress.json` | PX4 under constant wind changes, old and new way |
| `odometry_points.json`, `odometry_pictures.json` | Position without GPS on simulated walks |
| `flight_farm_pace.json` | 12-turbine farm after the pace fix |
| `flight_blades_gusty.json` | 15 gusty blade flights with the wider margins |
| `comparison_ai_vs_rules.json` | The earlier scenario comparison |

A flight with `save_failures` above 0 is not counted: PX4 failed to save a setting the test changes.
