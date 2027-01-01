"""Does choosing what to inspect in mid-flight matter at real spacing and in real wind?

    python simulation/real_farm_report.py       -> recorded_results/real_farms.json

A calculation, not a flight simulation. Every assumption is in DRONES and the constants below.
"""
from __future__ import annotations

import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation.cockpit import control as c
from simulation.real_farms import (
    FARMS, nearest_order, spacing_m, speed_at, turbines_m, wind_hours)

CLOSE_LOOK_S = 150.0             # as in the farm simulation
DEFECTS_PER_TURBINE = (3 * 0.7 + 9 * 0.35) / 12      # ASSUMED, as in random_wind_farm_mission
SIDES = 4                        # a complete inspection films each blade from four sides
WORK_WINDOW_H = 3                # a day counts as workable with this many good hours in a row


@dataclass
class Drone:
    name: str
    hover_s: float               # full battery, hovering
    reserve: float               # share of the battery kept for getting home
    cruise: float                # m/s over the ground between turbines
    max_airspeed: float
    scan_speed: float            # m/s along a blade
    climb: float
    max_wind: float              # average at hub height
    max_gust: float              # at 10 m
    max_wind_to_tower: float     # part of the wind blowing at the turbine
    note: str


DRONES = {
    "ours": Drone("Our simulated 18 Wh drone", c.BATTERY_WH / c.HOVER_WH_S, 0.15, c.MAX_SPEED,
                  c.MAX_AIRSPEED, c.SCAN_SPEED, c.MAX_CLIMB, c.MAX_WIND, 8.9,
                  c.MAX_WIND_TO_TOWERS,
                  "Limits from control.py; 8.9 m/s is the strongest gust it completed a flight in. "
                  "Its 30 m ceiling is ignored: at real hub heights it could not reach the blades."),
    "commercial": Drone("ASSUMED commercial-class drone", 45 * 60.0, 0.20, 10.0, 15.0,
                        c.SCAN_SPEED, 5.0, 10.0, 12.0, 3.0,
                        "Only anchored to one product: DJI states 55 min without payload and 12 m/s "
                        "wind resistance for the Matrice 350 RTK. 45 min with a camera and every "
                        "other value is assumed, including twice our limit towards the tower."),
}


def one_side_s(drone, rotor_m):
    """Film one side of three parked blades: hub to tip and back for each."""
    return 3 * rotor_m / drone.scan_speed


def leg_s(drone, a, b, wind):
    """Seconds from a to b with `wind` as a vector, staying below the airspeed limit."""
    length = math.dist(a, b)
    if length < 1e-6:
        return 0.0
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    along, across = wind[0] * ux + wind[1] * uy, -wind[0] * uy + wind[1] * ux
    return length / min(drone.cruise, along + math.sqrt(drone.max_airspeed ** 2 - across ** 2))


def spare_s(drone, route, work_s, hub, wind=(0.0, 0.0)):
    """Seconds left after working `work_s` at each turbine and returning to the first."""
    stops = [p[1:] for p in route] + [route[0][1:]]
    flying = sum(leg_s(drone, a, b, wind) for a, b in zip(stops, stops[1:]))
    return (drone.hover_s * (1 - drone.reserve) - 2 * hub / drone.climb
            - flying - work_s * len(route))


def winds(speed):
    return [(0.0, 0.0)] if not speed else [
        (speed * math.cos(a * math.pi / 4), speed * math.sin(a * math.pi / 4)) for a in range(8)]


def best_trip(drone, points, work_s, hub, wind_speed=0.0):
    """Most turbines on one battery, launching beside the best-placed turbine; the wind is
    from the worst of eight directions. Returns (turbines, seconds left)."""
    best = (0, 0.0)
    for start in range(len(points)):
        route = nearest_order(points, start)
        for n in range(best[0] or 1, len(route) + 1):
            left = min(spare_s(drone, route[:n], work_s, hub, w) for w in winds(wind_speed))
            if left < 0:
                break
            best = max(best, (n, left))
    return best


def coverage(drone, points, hub, rotor):
    side = one_side_s(drone, rotor)
    quick, left = best_trip(drone, points, side, hub)
    full = best_trip(drone, points, SIDES * side, hub)
    looks = []
    for n in range(1, quick + 1):    # best launch point for each trip length
        spare = max(spare_s(drone, nearest_order(points, s)[:n], side, hub)
                    for s in range(len(points)))
        looks.append({"turbines": n, "close_looks_left": max(0, int(spare // CLOSE_LOOK_S)),
                      "defects_expected": round(n * DEFECTS_PER_TURBINE, 1)})
    return {"one_side_of_a_turbine_min": round(side / 60, 1),
            "all_sides_of_a_turbine_min": round(SIDES * side / 60, 1),
            "turbines_one_side_still_air": quick,
            "turbines_one_side_at_wind_limit": best_trip(drone, points, side, hub, drone.max_wind)[0],
            "turbines_all_sides_still_air": full[0],
            "sides_of_one_turbine": next((k for k in range(SIDES, 0, -1)
                                          if best_trip(drone, points, k * side, hub)[0]), 0),
            "after_one_side_of_each": looks}


def worst_side_share(limit, speed):
    """Share of rotor headings for which no side has more than `limit` of wind blowing at it."""
    if speed <= limit:
        return 1.0
    angles = [math.radians(a + 0.5) for a in range(90)]
    return sum(speed * max(math.cos(a), math.sin(a)) <= limit for a in angles) / 90


def flyable(drone, hours, hub):
    """Shares of daylight hours."""
    light = [h for h in hours if h["is_day"]]
    mean_ok = gust_ok = fixed = every = 0.0
    run, good_days, day = 0, set(), None
    for h in light:
        v = speed_at(h, hub)
        today = h["time"][:10]
        if today != day:
            run, day = 0, today
        calm = v <= drone.max_wind
        ok = calm and h["wind_gusts_10m"] <= drone.max_gust
        mean_ok += calm
        gust_ok += ok
        run = run + 1 if ok else 0
        if run >= WORK_WINDOW_H:
            good_days.add(today)
        if ok:
            # Direction is where wind comes FROM; the cockpit drone always stays south of a tower.
            north = -v * math.cos(math.radians(h["wind_direction_100m"]))
            fixed += north <= drone.max_wind_to_tower
            every += worst_side_share(drone.max_wind_to_tower, v)
    n, days = len(light), len({h["time"][:10] for h in light})
    return {"average_within_limit": round(mean_ok / n, 3),
            "average_and_gusts_within_limit": round(gust_ok / n, 3),
            "and_rule_ok_on_one_fixed_side": round(fixed / n, 3),
            "and_rule_ok_on_all_four_sides": round(every / n, 3),
            "days_with_3_good_hours_in_a_row": round(len(good_days) / days, 3)}


def report():
    out = {"assumptions": {
        "close_look_s": CLOSE_LOOK_S, "defects_per_turbine": round(DEFECTS_PER_TURBINE, 3),
        "sides": SIDES, "drones": {k: asdict(d) for k, d in DRONES.items()},
        "wind": "ERA5-based reanalysis, hourly, 2023-2025, grid cells of roughly 10-30 km; "
                "average moved to hub height from 10 m and 100 m; gusts are at 10 m only. "
                "Rain, fog, waves, icing and permits are ignored."}, "farms": {}}
    for key, farm in FARMS.items():
        points, hours = turbines_m(key), wind_hours(key)
        hub, rotor = farm["hub_height_m"], farm["rotor_diameter_m"]
        gaps = sorted(spacing_m(points))
        out["farms"][key] = {
            "name": farm["name"], "turbines": len(points), "hub_height_m": hub,
            "rotor_diameter_m": rotor, "typical_gap_m": round(gaps[len(gaps) // 2]),
            "drones": {k: {"coverage": coverage(d, points, hub, rotor),
                           "share_of_daylight": flyable(d, hours, hub)}
                       for k, d in DRONES.items()}}
    return out


if __name__ == "__main__":
    result = report()
    path = ROOT / "recorded_results" / "real_farms.json"
    path.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(result["farms"], indent=1))
