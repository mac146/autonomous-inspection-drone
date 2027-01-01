# From simulator to a real drone

Move to the next step only when the one before passes. Do not fly near a turbine in any of them.

## Step 1: real flight controller on a desk, no propellers

PX4 can run our simulated flight [on the flight controller itself](https://docs.px4.io/main/en/sim_sih/hardware)
(`SYS_HITL=2`). It needs only the board and a USB cable. PX4 describes this mode as community
supported, so expect some setup work. Our autopilot then talks to a real board instead of a program.

**Go if**, with the same code and limits as now:
- 20 flights in a row finish at 4 and 5 m/s gusty wind, all landing within 2 m with motors off
- none freezes. Four simulated flights did, always when PX4 failed to save a setting. Find out
  whether a real board can do the same
- unplugging the computer link in flight makes PX4 return or land by itself, 10 times out of 10

## Step 2: small drone in an open field, no turbine

| Part | Note |
|---|---|
| Development kit, such as the [Holybro X500 v2](https://holybro.com/products/px4-development-kit-x500-v2) | Listed at $769 on the maker's shop, 1 January 2027; some shops charge more. Check what is included |
| Flight battery and charger, radio controller | Check whether the kit includes them. No price checked |
| Small onboard computer and camera | For our autopilot and detector. No price checked |
| Handheld wind meter | The 5 m/s limit means nothing without one |
| Propeller guards, fire-safe battery bag, first aid kit | |

A pilot holds the radio controller at all times and can take over instantly.

**Measure first, because the simulated drone is not this drone:**
- drag (`DRAG` in `px4_link.py`): fly at steady speeds on a calm day; the wind estimate depends on it
- battery use hovering and moving, to replace 18 Wh and 0.0166 Wh per second in `control.py`
- top speed through the air. Ours was overpowered at about 9.5 m/s

**Go if:**
- the drone's wind estimate is within 1.5 m/s of the meter (the simulator averaged about 1)
- position error stays under 1.5 m, and 20 of 20 landings are within 2 m
- it turns back by itself at the set wind and battery limits, tested one at a time
- it gets home with at least 15% battery every time

**Start at 3 m/s wind**, and raise it 1 m/s at a time only after 10 clean flights.

## Step 3: a dummy tower

Use a pole or soft mock-up, no people nearby, and the 3 m minimum distance. Repeat the step 2
checks. Our squall tests hit a simulated tower when wind blew towards it, so **that direction stays
banned**.

## A real turbine is a different drone

This drone is for learning. It could cover 1 turbine or none per battery and would have suitable
wind in only 21% to 33% of daylight hours ([numbers](real-farms.md)). Real blades need a stronger
aircraft, the turbine stopped, the owner's permission and a trained crew.

## Rules to check first

Rules depend on your country and change often. Check them with your national aviation authority
before the first outdoor flight.

- United States: [FAA Part 107](https://www.faa.gov/newsroom/small-unmanned-aircraft-systems-uas-regulations-part-107)
- European Union: [EASA drones](https://www.easa.europa.eu/en/node/139797)
- Anywhere else: your national aviation authority's own website

Ask about: registering the drone, pilot licence, height limit, staying in sight, flying under
software control, distance from people, restricted areas, insurance, and camera or privacy rules.
