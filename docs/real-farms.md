# Does mid-flight choice matter on real wind farms?

**Short answer: sometimes, and less than our simulated farm suggests.** It matters when one drone
visits several turbines on a battery and nobody is there to swap it. For a normal job, filming every
blade from all sides with a crew on site, there is little to choose: the drone films everything.

This is a calculation from real turbine positions and three years of hourly modelled wind, not a
flight. Run it with `python simulation/real_farm_report.py`; numbers are in
`recorded_results/real_farms.json`, sources in `simulation/real_farm_data/README.md`.

## How much one battery covers (still air)

| Farm | Gap between turbines | Our drone: one side / all sides | Assumed commercial drone: one side / all sides |
|---|---|---|---|
| Block Island, US, offshore, 5 turbines | 836 m | 2 / 0 | 5 / 2 |
| Beethoven, US, onshore, 43 turbines | 380 m | 3 / 1 | 11 / 3 |
| Middelgrunden, Denmark, offshore, 20 turbines | 182 m | 5 / 1 | 14 / 4 |

"One side" is a pass along one side of all three blades; "all sides" is four passes, as in a
complete inspection. Our simulated farm used 45 m gaps, 4 to 19 times tighter than these.

**When does the drone have to choose?** After a quick one-side pass, each close look takes 2.5
minutes. We assume 0.4 defects per turbine, which is a guess. The commercial drone can then look
closely at everything it expects to find until it visits about 4 turbines at Block Island, 8 at
Beethoven or 9 at Middelgrunden. Only beyond that must it skip some. Landing for a fresh battery
avoids the choice, so skipping pays only if landing is expensive or impossible.

## How often it can fly (share of daylight hours)

| Farm | Our drone: wind and gusts within limits | ...and direction rule, all four sides | Commercial: wind and gusts | ...and direction rule, all four sides |
|---|---|---|---|---|
| Block Island | 21% | 2% | 64% | 10% |
| Beethoven | 33% | 4% | 77% | 16% |
| Middelgrunden | 31% | 4% | 71% | 15% |

**Our direction rule cannot survive contact with the real job.** We refuse to fly where the wind
blows at the turbine. A complete inspection needs every side, and some side nearly always has wind
blowing at the tower. The cure is a drone strong enough to hold its place in a squall, tested as
such, not a better decision engine.

## What is assumed

- **Commercial drone:** not a real product's performance. DJI states 55 minutes without payload and
  12 m/s wind resistance for the [Matrice 350 RTK](https://enterprise.dji.com/matrice-350-rtk/specs).
  We assume 45 minutes with a camera, 20% kept in reserve, 10 m/s between turbines, a 10 m/s average
  wind limit, and twice our limit for wind towards the tower.
- **Blade passes:** 2 m/s. For a 150 m rotor that is 15 minutes for all sides, in line with the 15
  minutes per turbine [DJI advertises](https://enterprise.dji.com/mobile/inspection/inspection-of-wind-turbines).
- **Our drone** has a 30 m ceiling in the simulator. We ignore it here; it could not reach real blades.
- Wind is at hub height, hourly, from a weather model. Gusts are at 10 m, so they are probably
  understated. Rain, fog, waves, icing, stopping the turbine and permits are all ignored, so real
  flying time is lower.
