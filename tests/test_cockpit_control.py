"""Cockpit flight control: safety limits, dead-man stop, takeover and full autopilot runs.

A kinematic stand-in for Gazebo is enough because the simulated drone is itself
velocity-controlled.
"""
import math
import random

import pytest

from decision_engine.budget_planner import BudgetPlannerEngine
from decision_engine.interface import DecisionEngine
from decision_engine.rule_based import RuleBasedEngine
from simulation.cockpit import control as c
from simulation.cockpit.geometry import clearance
from simulation.cockpit.ideal_sensors import gap_to_turbine, look, sense
from simulation.cockpit.layout import PAD, Site, blade_site, default_site, farm_site, photo_site

DT = 0.05


class World:
    def __init__(self, engine=None, pos=PAD, site=None):
        where = site or Site(default_site())
        self.site = where.turbines
        self.events = []
        self.pilot = c.Pilot(engine or BudgetPlannerEngine(), where,
                             lambda kind, text: self.events.append((kind, text)))
        self.pos, self.yaw, self.t = list(pos), 0.0, 0.0
        self.frame = 0
        self.min_gap = self.true_gap = 1e9
        self.slowed = 1.0             # wind: how much of the wanted speed it achieves
        self.rng = random.Random(0)

    def see(self):
        return look(self.site, self.pos, self.yaw)

    def tick(self):
        self.t += DT
        self.frame += 1
        if self.pilot.auto and self.frame % 4 == 0:
            sense(self.pilot.auto, self.site, self.pos, self.yaw, self.rng)
        vx, vy, vz, w = self.pilot.step(DT, self.t, self.pos, self.yaw, self.see(), self.frame)
        cs, sn = math.cos(self.yaw), math.sin(self.yaw)
        step = DT * self.slowed
        self.pos[0] += (vx * cs - vy * sn) * step
        self.pos[1] += (vx * sn + vy * cs) * step
        self.pos[2] += vz * step
        self.yaw += w * DT
        for t in self.site:
            self.min_gap = min(self.min_gap, clearance(*self.pos[:2], t, self.pos[2])[0])
            self.true_gap = min(self.true_gap, gap_to_turbine(t, self.pos))


def test_drone_stops_when_input_goes_silent():
    w = World(pos=(0, 0, 5))
    w.pilot.mode = "MANUAL"
    w.pilot.set_input(1, 0, 0, 0, w.t)
    for _ in range(60):
        w.tick()                      # one key press, then nothing (lost connection)
    x = w.pos[0]
    for _ in range(40):
        w.tick()
    assert w.pos[0] == x and 0.5 < x < 5


def test_random_flying_never_hits_a_turbine_or_leaves_the_area():
    rng = random.Random(3)
    for _ in range(15):
        w = World(pos=(5, rng.uniform(-30, 30), rng.uniform(1, 25)))
        w.pilot.mode = "MANUAL"
        for k in range(1600):
            if k % 40 == 0:
                keys = [rng.choice((-1, 0, 1, 1)) for _ in range(4)]
            w.pilot.set_input(*keys, w.t)
            w.tick()
            w.pilot.energy_wh = c.BATTERY_WH
            assert c.FENCE_X[0] - .2 <= w.pos[0] <= c.FENCE_X[1] + .2
            assert c.FENCE_Y[0] - .2 <= w.pos[1] <= c.FENCE_Y[1] + .2
            assert c.FLOOR_Z - .1 <= w.pos[2] <= c.CEILING_Z + .1
        assert w.min_gap > -0.3


def test_home_works_from_anywhere():
    rng = random.Random(5)
    for _ in range(40):
        while True:
            start = (rng.uniform(-14, 44), rng.uniform(-44, 44), rng.uniform(1, 29))
            if all(clearance(*start[:2], t, start[2])[0] > 0
                   for t in default_site()):
                break
        w = World(pos=start)
        w.pilot.mode = "HOME"
        for _ in range(int(90 / DT)):
            w.tick()
            if w.pilot.mode == "LANDED":
                break
        assert w.pilot.mode == "LANDED", start
        assert math.dist(w.pos, PAD) < 0.6


def test_autopilot_finds_every_defect_and_lands():
    w = World()
    w.pilot.command("auto", w.t)
    auto = w.pilot.auto
    for _ in range(int(240 / DT)):
        w.tick()
        if w.pilot.mode == "LANDED":
            break
    assert w.pilot.mode == "LANDED"
    assert [f["target_id"] for f in auto.findings] == ["T2", "T4"]
    assert w.min_gap > 0


def test_touching_the_controls_takes_over_from_autopilot():
    w = World()
    w.pilot.command("auto", w.t)
    for _ in range(100):
        w.tick()
    w.pilot.set_input(0, 1, 0, 0, w.t)
    assert w.pilot.mode == "MANUAL" and w.pilot.auto is None


def test_critical_battery_forces_return_that_cannot_be_cancelled():
    w = World(pos=(5, 0, 5))
    w.pilot.mode = "MANUAL"
    w.pilot.energy_wh = 0.14 * c.BATTERY_WH
    w.tick()
    w.pilot.set_input(1, 0, 0, 0, w.t)
    assert w.pilot.mode == "HOME"


def test_a_failing_engine_sends_the_drone_home():
    class Broken(DecisionEngine):
        def decide(self, state, obs):
            raise RuntimeError("model down")
    w = World(Broken())
    w.pilot.command("auto", w.t)
    for _ in range(int(200 / DT)):
        w.tick()
        if w.pilot.mode == "LANDED":
            break
    assert w.pilot.mode == "LANDED"
    assert any("SAFETY FALLBACK" in text for _, text in w.events)


def test_world_names_are_unique():
    """A sensor sharing a visual's name crashes Gazebo's renderer."""
    import xml.etree.ElementTree as ET
    from simulation.cockpit.world import build_world
    for link in ET.fromstring(build_world(default_site())).iter("link"):
        visuals = [e.get("name") for e in link.findall("visual")]
        sensors = [e.get("name") for e in link.findall("sensor")]
        assert len(visuals + sensors) == len(set(visuals + sensors))


def test_refuses_to_take_off_in_strong_wind():
    w = World()
    w.pilot.wind = c.MAX_WIND + 1
    for name in ("takeoff", "auto"):
        w.pilot.command(name, 0)
        assert w.pilot.mode == "LANDED"
    w.pilot.set_input(0, 0, 1, 0, 0)
    assert w.pilot.mode == "LANDED"
    assert "wind" in w.events[0][1]


def test_rising_wind_sends_it_home_then_down():
    w = World()
    w.pilot.command("auto", w.t)
    for _ in range(200):
        w.tick()
    w.pilot.wind_now = (0, 12)
    for _ in range(6):                    # a short gust
        w.tick()
    assert w.pilot.mode == "AUTO"
    w.pilot.wind_now = (0, 8)
    for _ in range(120):
        w.tick()
    assert w.pilot.mode == "HOME"
    w.pilot.wind_now = (0, 11)
    for _ in range(120):
        w.tick()
    assert w.pilot.mode in ("LANDING", "LANDED")
    assert [k for k, _ in w.events].count("warning") >= 2


def test_lands_at_once_when_blown_out_of_the_area():
    w = World(pos=(-18, 0, 8))
    w.pilot.mode = "HOME"
    w.tick()
    assert w.pilot.mode == "LANDING"
    w.pilot.set_input(1, 0, 0, 0, w.t)
    w.pilot.command("stop", w.t)
    assert w.pilot.mode == "LANDING"
    for _ in range(400):
        w.tick()
    assert w.pilot.mode == "LANDED"


def test_flies_slower_into_the_wind():
    p = World().pilot
    p.wind_now = (-5, 0)
    assert p._ground_speed_limit(5.0, (10, 0, 0), 10) <= 2.5      # upwind
    assert p._ground_speed_limit(5.0, (-10, 0, 0), 10) == 5.0     # downwind


def test_autopilot_climbs_before_moving_sideways():
    w = World()
    w.pilot.command("auto", w.t)
    while w.pos[2] < 2:
        w.tick()
    assert math.hypot(w.pos[0], w.pos[1]) < 0.1


def test_does_not_inspect_when_wind_blows_towards_the_turbines():
    w = World()
    w.pilot.wind_to_towers = 3.0
    w.pilot.command("auto", 0)
    assert w.pilot.mode == "LANDED" and "towards" in w.events[-1][1]
    w.pilot.command("takeoff", 0)             # flying by hand is still allowed
    assert w.pilot.mode == "TAKEOFF"


def test_goes_home_when_wind_turns_towards_the_turbines():
    w = World()
    w.pilot.command("auto", w.t)
    for _ in range(200):
        w.tick()
    w.pilot.wind_now = (5, 0)
    for _ in range(100):
        w.tick()
    assert w.pilot.mode == "HOME"


def fly_farm(engine, seed=None, slowed=1.0):
    w = World(engine, site=farm_site(seed))
    w.slowed = slowed
    w.pilot.command("auto", 0)
    auto, lowest = w.pilot.auto, 100.0
    while w.t < 1500 and w.pilot.mode != "LANDED":
        w.tick()
        if w.pilot.mode != "LANDED":      # landing recharges
            lowest = min(lowest, w.pilot.battery)
    return w, [f["target_id"] for f in auto.findings], lowest


def test_farm_battery_cannot_cover_every_defect_so_the_planner_saves_it_for_the_serious_ones():
    w, found, lowest = fly_farm(BudgetPlannerEngine())
    assert w.pilot.mode == "LANDED" and lowest > 5
    assert {"T9", "T11", "T12"} <= set(found)
    assert len(found) < sum(m.is_defect for t in w.site for m in t.marks)
    assert w.min_gap > -0.3


def test_farm_flight_looking_at_everything_still_gets_home():
    w, found, lowest = fly_farm(RuleBasedEngine())
    assert w.pilot.mode == "LANDED" and lowest > 5
    assert math.hypot(w.pos[0], w.pos[1]) < 2


def test_battery_reserve_is_enough_from_the_far_corner_against_the_wind():
    site = farm_site()
    far = max(math.hypot(t.x, t.y) for t in site.turbines)
    slowest = c.MAX_AIRSPEED - c.MAX_WIND
    needed = far / slowest * c.HOVER_WH_S + far * c.CRUISE_WH_M
    assert needed < 0.15 * c.BATTERY_WH


def fly_blades(seed):
    w = World(site=blade_site(seed))
    w.pilot.command("auto", 0)
    auto = w.pilot.auto
    while w.t < 900 and w.pilot.mode != "LANDED":
        w.tick()
    return w, auto


def test_blades_are_inspected_on_both_sides_despite_a_wrong_map_and_unknown_angle():
    wanted = got = 0
    for seed in range(12):
        w, auto = fly_blades(seed)
        assert w.pilot.mode == "LANDED", seed
        assert w.true_gap > 1.2, (seed, w.true_gap)
        assert not auto.not_inspected
        real = {(t.id, "ABC"[m.blade] if m.blade >= 0 else None, m.side if m.blade >= 0 else None)
                for t in w.site for m in t.marks if m.is_defect}
        found = {(f["target_id"], f.get("blade"), f.get("side")) for f in auto.findings}
        assert found <= real, (seed, found - real)
        wanted, got = wanted + len(real), got + len(real & found)
    assert got / wanted > 0.9, (got, wanted)


def fly_photos(slow=1, recharge=True, seed=5):
    """The site with six turbines. `slow`: seconds the detector needs for one photo."""
    w = World(site=photo_site(seed))
    w.pilot.site.recharge = recharge
    w.pilot.command("auto", 0)
    auto, real_step, seen = w.pilot.auto, w.pilot.step, {"n": 0, "at": -9.0, "what": ()}

    def step(dt, now, pos, yaw, detections=(), frame_id=0):
        if now - seen["at"] >= slow:
            seen.update(n=seen["n"] + 1, at=now, what=detections)
        return real_step(dt, now, pos, yaw, seen["what"], seen["n"])
    w.pilot.step = step
    lowest = 100.0
    while w.t < 5000 and (w.pilot.mode != "LANDED" or w.pilot.waiting):
        w.tick()
        lowest = min(lowest, w.pilot.battery)
    return w, auto, lowest


@pytest.mark.parametrize("slow", [1.0, 2.5])
def test_lands_for_a_fresh_battery_and_finishes_every_turbine(slow):
    w, auto, lowest = fly_photos(slow)
    changes = sum("changing the battery" in text for _, text in w.events)
    assert changes == (slow > 2) and lowest > 15
    assert auto.i == 6 and not auto.not_inspected
    assert len(auto.sides_done) == 36                # both sides of three blades, six times
    places = [(f["target_id"], f["blade"], f["side"]) for f in auto.findings]
    assert len(places) == len(set(places))
    assert w.true_gap > 1.2


def test_empty_battery_in_the_middle_of_a_turbine_goes_on_where_it_stopped():
    w = World(site=photo_site(5))
    w.pilot.command("auto", 0)
    auto, drained = w.pilot.auto, False
    while w.t < 3000 and (w.pilot.mode != "LANDED" or w.pilot.waiting):
        w.tick()
        if not drained and len(auto.sides_done) == 9:        # halfway through the second one
            w.pilot.energy_wh, drained = 0.149 * c.BATTERY_WH, True
    assert any("going on at T2" in text for _, text in w.events)
    assert auto.i == 6 and len(auto.sides_done) == 36 and not auto.not_inspected


def test_strong_wind_does_not_start_it_again():
    w = World(site=photo_site(5))
    w.pilot.command("auto", 0)
    for _ in range(600):
        w.tick()
    for _ in range(4000):
        w.pilot.wind_now = (-8.5, 0.0)
        w.tick()
    assert w.pilot.mode == "LANDED" and not w.pilot.waiting


def test_without_a_fresh_battery_it_says_what_is_missing():
    w, auto, _ = fly_photos(2.5, recharge=False)
    assert w.pilot.mode == "LANDED" and auto.not_inspected
    assert any("Not fully inspected" in text for _, text in w.events)


def test_taking_over_cancels_the_next_takeoff():
    w = World(site=photo_site(5))
    w.pilot.command("auto", 0)
    w.pilot.waiting, w.pilot.mode = w.pilot.auto, "LANDED"
    w.pilot.command("stop", 1)
    assert w.pilot.waiting is None


def test_map_is_corrected_by_the_lidar():
    w, auto = fly_blades(3)
    for true, believed in zip(w.site, auto.turbines):
        assert math.hypot(true.x - believed.x, true.y - believed.y) < 0.2
        assert abs(math.remainder(true.rotor_deg - believed.rotor_deg, 120)) < 4


def test_turbine_is_skipped_when_the_lidar_cannot_find_it():
    w = World(site=blade_site(1))
    w.pilot.command("auto", 0)
    auto = w.pilot.auto
    auto.tower_seen = lambda *a: None
    while w.t < 900 and w.pilot.mode != "LANDED":
        w.tick()
    assert w.pilot.mode == "LANDED" and len(auto.not_inspected) == 4 and not auto.findings
    assert w.true_gap > 1.2


def test_autopilot_is_never_given_the_answers():
    w = World(site=blade_site(2))
    assert all(not t.marks and t.rotor_deg is None for t in w.pilot.turbines)
    assert any(t.marks for t in w.site)


def test_a_corrupt_reading_stops_the_drone_instead_of_speeding_it_up():
    nan, site = float("nan"), default_site()
    for pos, vel in [((0, 0, 5), (nan, 0, 0)), ((nan, 0, 5), (1, 0, 0)),
                     ((0, 0, 5), (0, float("inf"), 0))]:
        assert c.limit_velocity(pos, vel, site)[0] == (0.0, 0.0, 0.0)


def test_drone_recovers_after_one_corrupt_reading():
    w = World()
    w.pilot.command("auto", 0)
    for _ in range(100):
        w.tick()
    w.pilot.step(DT, w.t, (float("nan"), 0.0, 5.0), 0.0, [], 0)
    assert all(map(math.isfinite, w.pilot.vel))
    while w.t < 400 and w.pilot.mode != "LANDED":
        w.tick()
    assert w.pilot.mode == "LANDED" and math.isfinite(w.pilot.battery)


def test_back_of_the_blades_is_left_alone_when_wind_would_push_the_drone_into_them():
    w = World(site=blade_site(1))
    w.pilot.command("auto", 0)
    auto, behind = w.pilot.auto, 0
    while w.t < 900 and w.pilot.mode != "LANDED":
        w.pilot.wind_now = (-3.0, 0.0)
        w.tick()
        behind += any(0 < w.pos[0] - t.x < 12 and abs(w.pos[1] - t.y) < 6 for t in w.site)
    assert w.pilot.mode == "LANDED" and behind == 0
    assert [n[:2] for n in auto.not_inspected] == [
        (f"T{k}", "back of the blades") for k in (1, 2, 3, 4)]
    assert all(f.get("side", "front") == "front" for f in auto.findings)


@pytest.mark.parametrize("slowed", [1.0, 0.7, 0.6])
def test_serious_defects_are_still_reached_when_wind_makes_travel_slower(slowed):
    """Found on PX4: one early minor look left too little battery for T12."""
    w, found, lowest = fly_farm(BudgetPlannerEngine(), slowed=slowed)
    assert w.pilot.mode == "LANDED" and lowest > 10
    assert {"T9", "T11", "T12"} <= set(found), found


def test_gets_home_when_travel_is_so_slow_that_not_everything_fits():
    w, found, lowest = fly_farm(BudgetPlannerEngine(), slowed=0.5)
    assert w.pilot.mode == "LANDED" and lowest > 5 and len({"T9", "T11", "T12"} & set(found)) == 2
