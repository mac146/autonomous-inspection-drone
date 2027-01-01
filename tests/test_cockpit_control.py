"""Cockpit flight control: safety limits, dead-man stop, takeover and full autopilot runs.

A kinematic stand-in for Gazebo is enough because the simulated drone is itself
velocity-controlled.
"""
import math
import random

from decision_engine.budget_planner import BudgetPlannerEngine
from decision_engine.interface import DecisionEngine
from simulation.cockpit import control as c
from simulation.cockpit.layout import CAM_FORWARD, PAD, TOWER_RADIUS, default_site

DT = 0.05


class FakeDetection:
    def __init__(self, height, left, confidence):
        self.height, self.left, self.confidence = height, left, confidence

    def locate(self, camera_z, distance):
        return self.height, self.left


class World:
    def __init__(self, engine=None, pos=PAD):
        self.site = default_site()
        self.events = []
        self.pilot = c.Pilot(engine or BudgetPlannerEngine(), self.site,
                             lambda kind, text: self.events.append((kind, text)))
        self.pos, self.yaw, self.t = list(pos), 0.0, 0.0
        self.frame = 0
        self.min_gap = 1e9

    def see(self):
        out = []
        for t in self.site:
            gap = t.x - TOWER_RADIUS - (self.pos[0] + CAM_FORWARD)
            for m in t.marks:
                if (m.is_defect and 0 < gap < 8 and abs(self.pos[1] - t.y) < 2
                        and abs(m.z - self.pos[2]) < gap * 0.45):
                    out.append(FakeDetection(m.z, t.y - self.pos[1], 0.8))
        return out

    def tick(self):
        self.t += DT
        self.frame += 1
        vx, vy, vz, w = self.pilot.step(DT, self.t, self.pos, self.yaw, self.see(), self.frame)
        cs, sn = math.cos(self.yaw), math.sin(self.yaw)
        self.pos[0] += (vx * cs - vy * sn) * DT
        self.pos[1] += (vx * sn + vy * cs) * DT
        self.pos[2] += vz * DT
        self.yaw += w * DT
        for t in self.site:
            r = math.hypot(self.pos[0] - t.x, self.pos[1] - t.y)
            self.min_gap = min(self.min_gap, r - c.keepout_radius(self.pos[2]))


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
            if all(math.hypot(start[0] - t.x, start[1] - t.y) > c.keepout_radius(start[2])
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
