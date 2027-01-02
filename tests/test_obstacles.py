"""Avoiding what is not on the map: the map from scans, the last-resort limiter, the way round."""
import math
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from decision_engine.budget_planner import BudgetPlannerEngine
from simulation.cockpit import control as c
from simulation.cockpit import obstacles as o
from simulation.cockpit.evaluate_obstacles import fly_ideal
from simulation.cockpit.ideal_sensors import scan_around
from simulation.cockpit.layout import PAD, SITES, Site, blade_site, default_site
from simulation.cockpit.site_obstacles import (
    KINDS, Obstacle, gap, gap_to_obstacles, make, obstacle_site, scan_solids)
from simulation.cockpit.world import build_world

FENCE = (-15.0, 45.0), (-45.0, 45.0)


def mast(x, y, radius=0.3, height=30.0):
    return Obstacle("mast", [("cylinder", (x, y, height / 2), (radius, height), 0, 0)])


def wall(x, y, width=8.0, height=30.0):
    return Obstacle("crane", [("box", (x, y, height / 2), (0.5, width, height), 0, 0)])


class Rig:
    """An avoider with fake scans, for a drone that can believe it is somewhere else."""

    def __init__(self, obstacles=(), turbines=(), off=(0, 0, 0)):
        self.site = Site(list(turbines), *FENCE, obstacles=list(obstacles))
        self.turbines = self.site.surveyed()
        self.avoider = o.Avoider(*FENCE)
        self.off, self.t, self.noise = np.array(off, float), 0.0, np.random.default_rng(0)

    def scan(self, pos, times=1, yaw=0.0):
        """Scan from a true position; returns where the drone thinks it was."""
        for _ in range(times):
            self.t += 0.2
            believed = tuple(np.add(pos, self.off))
            self.avoider.tick(self.t, believed, yaw, self.turbines)
            self.avoider.add_scan(scan_around(self.site, pos, yaw, self.noise), self.t)
        return believed


# --- the map ---------------------------------------------------------------------------

def test_an_unknown_mast_is_put_on_the_map_where_it_is_at_any_heading():
    for yaw in (0.0, 2.0, -3.0):
        rig = Rig([mast(8, 3)])
        rig.scan((0, 0, 5), 2, yaw)
        found = rig.avoider.points
        assert len(found) > 5
        assert np.hypot(found[:, 0] - 8, found[:, 1] - 3).max() < 1.0


def test_known_turbines_and_the_ground_do_not_become_obstacles():
    """Also with the map 1.5 m wrong and the drone believing it is a metre away."""
    for seed in range(4):
        site = blade_site(seed)
        for off in ((0, 0, 0), (0.6, -0.5, 0.5), (-0.6, 0.5, -0.5)):
            rig = Rig(turbines=site.turbines, off=off)
            rig.turbines = site.surveyed()
            t, seen = rig.turbines[1], rig.turbines[1]
            seen.x, seen.y = site.turbines[1].x, site.turbines[1].y       # measured already
            for pos in ((t.x - 5.8, t.y, 3), (t.x - 5.8, t.y, 14), (t.x - 6.2, t.y + 3, 24)):
                believed = rig.scan(pos, 3)
                near = rig.avoider.points
                assert not len(near) or np.linalg.norm(near - believed, axis=1).min() > 8


def test_the_ground_is_no_obstacle_when_the_height_is_wrong():
    """On PX4 the believed height has been 1.6 m too high."""
    for off in (-1.0, 0.5, 1.6):
        for height in (1.5, 3.0, 6.0):
            rig = Rig(off=(0, 0, off))
            rig.scan((8, -13, height), 4)
            assert not len(rig.avoider.points), (off, height)
    box = Obstacle("container", [("box", (8, -13, 1.25), (6, 2.5, 2.5), 0, 0)])
    for off in (0, 1.6):                     # but what stands on it still is one
        rig = Rig([box], off=(0, 0, off))
        rig.scan((8, -13, 5), 4)
        assert len(rig.avoider.points) > 10


def test_what_has_gone_is_forgotten_but_not_what_is_out_of_view():
    rig = Rig([mast(8, 0, height=9.0)])
    rig.scan((0, 0, 5), 5)
    assert len(rig.avoider.points)
    rig.scan((8, 0, 20), 10)                 # hidden in the blind cone below
    assert len(rig.avoider.points)
    rig.site.obstacles = []
    rig.scan((0, 0, 5), 10)                  # looked through
    assert not len(rig.avoider.points)


def test_old_cells_expire():
    rig = Rig([mast(8, 0, height=9.0)])
    rig.scan((0, 0, 5), 5)
    rig.t += o.STALE_S + 1
    rig.site.obstacles = []
    rig.scan((8, 0, 20), 1)
    assert not len(rig.avoider.points)


def test_one_stray_return_is_not_an_obstacle():
    rig = Rig()
    rig.scan((0, 0, 5))
    scan = scan_around(rig.site, (0, 0, 5), 0.0, rig.noise)
    scan[12 * o.AROUND_RAYS + 200] = 6.0
    rig.avoider.tick(0.4, (0, 0, 5), 0.0, [])
    rig.avoider.add_scan(scan, 0.4)
    assert rig.avoider.scan_at == 0.4 and not len(rig.avoider.points)


def test_false_returns_where_gazebo_joins_its_pictures_are_dropped():
    rig = Rig()
    clear = scan_around(rig.site, (0, 0, 20), 0.0, rig.noise)
    ghost = clear.copy()
    ghost[np.arange(11, 17) * o.AROUND_RAYS + 60] = 3.1      # as recorded in flight
    for scan, seen in ((ghost, True), (o.without_seams(ghost), False)):
        rig = Rig()
        for t in (0.2, 0.4, 0.6):
            rig.avoider.tick(t, (0, 0, 20), 0.0, [])
            rig.avoider.add_scan(scan, t)
        assert bool(len(rig.avoider.points)) == seen
    for x, y in ((-3, -3), (-12, -12), (12, -12)):           # a real mast in that direction stays
        rig = Rig([mast(x, y)])
        scan = scan_around(rig.site, (0, 0, 5), 0.0, rig.noise)
        kept = np.isfinite(o.without_seams(scan)) | ~np.isfinite(scan)
        assert kept.mean() > 0.999 and np.isfinite(scan).any()


def test_the_drones_own_rotors_are_not_obstacles():
    """Found with Gazebo's LiDAR: the drone saw its rotor tips and would not go home."""
    rig = Rig()
    pos = rig.scan((0, 0, 5))
    for n in range(5):
        scan = scan_around(rig.site, pos, 0.0, rig.noise)
        scan[12 * o.AROUND_RAYS + 60:12 * o.AROUND_RAYS + 64] = 0.84
        rig.t += 0.2
        rig.avoider.tick(rig.t, pos, 0.0, [])
        rig.avoider.add_scan(scan, rig.t)
    assert not len(rig.avoider.points)
    assert rig.avoider.limit(pos, (-5, -5, 0))[0] == (-5, -5, 0)


def test_broken_scans_are_ignored():
    rig = Rig()
    rig.scan((0, 0, 5))
    for bad in (np.full(len(o.RAYS), np.nan), np.full(len(o.RAYS), -np.inf), np.zeros(7), []):
        rig.avoider.tick(5.0, (0, 0, 5), 0.0, [])
        rig.avoider.add_scan(bad, 5.0)
        assert rig.avoider.scan_at == pytest.approx(0.2)


# --- last resort -----------------------------------------------------------------------

def rush(obstacle, direction, start, speed=5.0, seconds=12.0, lag=0.3, off=(0, 0, 0), turbines=()):
    """Full speed at something, by a pilot who never lets go. Returns the smallest gap."""
    rig = Rig([obstacle] if obstacle else [], turbines, off)
    pos, vel, want = np.array(start, float), np.zeros(3), np.array(direction) * speed
    nearest = 1e9
    for n in range(int(seconds / 0.05)):
        if n % 4 == 0:
            taken, late = rig.t, scan_around(rig.site, pos, 0.0, rig.noise)
        rig.avoider.tick(rig.t, tuple(pos + rig.off), 0.0, rig.turbines)
        if n % 4 == 2:
            rig.avoider.add_scan(late, taken)
        safe, _ = rig.avoider.limit(pos + rig.off, tuple(want))
        vel += (np.array(safe) - vel) * 0.05 / lag
        pos += vel * 0.05
        rig.t += 0.05
        nearest = min(nearest, gap_to_obstacles(rig.site.obstacles, pos))
    return nearest, pos


@pytest.mark.parametrize("direction", [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0.7, -0.7, 0),
                                       (0.8, 0, 0.6), (0.8, 0, -0.6)])
def test_it_always_stops_in_time(direction):
    d = np.array(direction)
    for thing in (mast, lambda x, y: wall(x, y, 1.0)):
        for reach in (2.5, 5.0, 12.0):
            at = np.array([10.0, 0, 15]) + d * reach
            nearest, _ = rush(thing(at[0], at[1]), direction, (10, 0, 15), off=(0.7, 0.7, 0.3),
                              seconds=reach / 5 + 5)
            assert nearest > 0.9, (thing, reach, nearest)


def test_open_air_and_passing_by_cost_no_speed():
    _, pos = rush(None, (1, 0, 0), (-10, 0, 10), seconds=5)
    assert pos[0] > 13
    nearest, pos = rush(mast(5, 4), (1, 0, 0), (-10, 0, 10), seconds=5)
    assert pos[0] > 11 and nearest > 3


def test_it_works_near_known_turbines_without_any_map():
    turbine = default_site()[1]
    _, pos = rush(None, (1, 0, 0), (turbine.x - 12, turbine.y, 8), turbines=[turbine])
    assert turbine.x - pos[0] - 0.8 > 0.9


def test_the_limiter_only_ever_slows():
    rig, rng = Rig([mast(6, 0), wall(0, 5)]), random.Random(1)
    pos = rig.scan((3, 0, 8), 3)
    for _ in range(300):
        vel = tuple(rng.uniform(-5, 5) for _ in range(3))
        out, _ = rig.avoider.limit(pos, vel)
        assert np.linalg.norm(np.cross(out, vel)) < 1e-6
        assert np.dot(out, vel) >= 0 and np.linalg.norm(out) <= np.linalg.norm(vel) + 1e-9
    assert rig.avoider.limit(pos, (float("nan"), 0, 0))[0] == (0, 0, 0)


def test_without_scans_it_holds_then_creeps():
    a = o.Avoider(*FENCE)
    a.tick(0.0, PAD, 0.0, [])
    assert a.limit(PAD, (0, 0, 3))[0] == (0, 0, 0)           # never had a scan
    a.tick(100.0, PAD, 0.0, [])
    assert a.limit(PAD, (0, 0, 3))[0] == (0, 0, 0)
    rig = Rig([mast(8, 0)])
    pos = rig.scan((0, 0, 5), 3)
    for later, top in ((0.9, 5.0), (1.5, 0.0), (5.5, o.CRAWL)):
        rig.avoider.tick(0.6 + later, pos, 0.0, [])
        out, _ = rig.avoider.limit(pos, (-5, 0, 0))
        assert math.hypot(*out) == pytest.approx(top)
    assert rig.avoider.limit((6.4, 0, 5), (5, 0, 0))[0][0] < 0.2    # still knows the mast


def test_backs_away_when_pushed_too_near():
    site = Site(default_site(), *FENCE, obstacles=[mast(6, 0)])
    p = c.Pilot(BudgetPlannerEngine(), site)
    p.obstacles, pos, noise = o.Avoider(*FENCE), [0.0, 0.0, 6.0], np.random.default_rng(0)
    p.mode = "MANUAL"
    for n in range(600):                     # nobody at the controls, and a steady 0.3 m/s push
        if n % 4 == 0:
            p.obstacles.add_scan(scan_around(site, pos, 0.0, noise), n * 0.05)
        p.step(0.05, n * 0.05, pos, 0.0)
        pos = [a + (v + push) * 0.05 for a, v, push in zip(pos, p.vel, (0.3, 0, 0))]
    assert 1.0 < gap_to_obstacles(site.obstacles, pos) < 1.6


# --- the way round ---------------------------------------------------------------------

def fly_to(rig, start, target, seconds=40):
    """Follow the planner exactly; returns (arrived, nearest gap, stuck)."""
    pos, nearest = np.array(start, float), 1e9
    for n in range(int(seconds / 0.05)):
        if n % 4 == 0:
            rig.avoider.tick(rig.t, tuple(pos), 0.0, rig.turbines)
            rig.avoider.add_scan(scan_around(rig.site, pos, 0.0, rig.noise), rig.t)
        rig.t += 0.05
        rig.avoider.tick(rig.t, tuple(pos), 0.0, rig.turbines)
        d = np.subtract(rig.avoider.route(pos, target, rig.turbines), pos)
        want = d * min(4.0 / max(np.linalg.norm(d), 1e-9), 2.0)
        pos += np.array(rig.avoider.limit(pos, rig.avoider.slide(pos, want))[0]) * 0.05
        nearest = min(nearest, gap_to_obstacles(rig.site.obstacles, pos))
        if math.dist(pos, target) < 0.5:
            return True, nearest, False
        if rig.avoider.stuck:
            return False, nearest, True
    return False, nearest, False


def test_open_air_flies_straight():
    rig = Rig()
    pos = rig.scan((0, 0, 5), 2)
    assert rig.avoider.route(pos, (20, 5, 8), []) == (20, 5, 8)


@pytest.mark.parametrize("things", [
    [mast(10, 0)], [wall(10, 0)], [wall(10, 0, 40, 12.0)],                   # the last: over it
    [wall(10, 0), Obstacle("crane", [("box", (6, 4, 15), (8, 0.5, 30), 0, 0)]),
     Obstacle("crane", [("box", (6, -4, 15), (8, 0.5, 30), 0, 0)])]])        # a dead end
def test_goes_round_to_the_target(things):
    arrived, nearest, _ = fly_to(Rig(things), (0, 0, 6), (20, 0, 6))
    assert arrived and nearest > 1.3


def test_goes_round_an_obstacle_and_a_known_turbine_together():
    t = default_site()[1]
    rig = Rig([wall(t.x, t.y + 6, 5)], [t])
    arrived, nearest, _ = fly_to(rig, (t.x - 8, t.y + 4, 6), (t.x + 8, t.y + 4, 6))
    assert arrived and nearest > 1.3


def test_gives_up_when_there_is_no_way():
    box = [wall(6, 0, 90), ]                 # fence to fence, and up to the ceiling
    arrived, nearest, stuck = fly_to(Rig(box), (0, 0, 6), (20, 0, 6))
    assert stuck and not arrived and nearest > 1.3
    arrived, _, stuck = fly_to(Rig([mast(20, 0.5)]), (0, 0, 6), (20, 0, 6))
    assert stuck and not arrived


def test_manual_flying_in_between_does_not_count_as_stuck():
    rig = Rig([mast(20, 0.5)])
    pos = rig.scan((0, 0, 6), 3)
    rig.avoider.route(pos, (20, 0, 6), [])
    rig.scan((0, 0, 6), 100)                 # 20 s later
    assert not rig.avoider.stuck


def test_flying_slowly_by_choice_does_not_count_as_stuck():
    """It photographs a blade at 0.15 m/s or less when the computer is slow."""
    for speed, stuck in ((0.15, False), (4.0, True)):
        rig = Rig()
        for _ in range(100):                 # 20 s
            pos = rig.scan((0, 0, 20))
            rig.avoider.route(pos, (3, 0, 20), [])
            rig.avoider.unhurried(speed)
            rig.avoider.held_back = True     # the blade was near once
        assert rig.avoider.stuck == stuck


# --- whole missions --------------------------------------------------------------------

def test_missions_are_safe_where_the_old_code_crashes():
    old = [fly_ideal(s, False, False) for s in (1, 2, 9)]
    new = [fly_ideal(s, False, True) for s in (1, 2, 9)]
    assert all(r["contact"] == "obstacle" for r in old)
    for r in new:
        assert r["contact"] is None and r["landed"] and r["from_pad"] < 2, r
        assert r["turbines_done"] + len(r["not_inspected"]) == 4 and r["turbines_done"] >= 3


def test_blades_mission_with_unknown_obstacles():
    r = fly_ideal(6, True, True)
    assert r["contact"] is None and r["landed"] and r["turbines_done"] == 4 and r["findings"] >= 3


def test_goes_home_when_the_lidar_dies_in_flight():
    r = fly_ideal(3, False, True, stop_scans_at=25.0)
    assert "No LiDAR: returning slowly" in r["warnings"]
    assert r["landed"] and r["from_pad"] < 2 and r["contact"] is None


def test_lands_where_it_is_when_it_cannot_get_home():
    events, site = [], Site(default_site(), *FENCE, obstacles=[wall(4, 0, 89)])
    p = c.Pilot(BudgetPlannerEngine(), site, lambda k, text: events.append(text))
    p.obstacles, pos, noise = o.Avoider(*FENCE), [10.0, 0.0, 6.0], np.random.default_rng(0)
    p.mode = "HOME"
    for n in range(4000):
        if n % 4 == 0:
            p.obstacles.add_scan(scan_around(site, pos, 0.0, noise), n * 0.05)
        p.step(0.05, n * 0.05, pos, 0.0)
        pos = [a + v * 0.05 for a, v in zip(pos, p.vel)]
        if p.mode == "LANDED":
            break
    assert p.mode == "LANDED" and pos[0] > 5 and any("landing here" in e for e in events)


def test_manual_flying_cannot_hit_an_unknown_obstacle_either():
    site, rng, noise = obstacle_site(4), random.Random(3), np.random.default_rng(3)
    p = c.Pilot(BudgetPlannerEngine(), site)
    p.obstacles, pos, yaw = o.Avoider(site.fence_x, site.fence_y), [0.0, 0.0, 6.0], 0.0
    p.mode, nearest = "MANUAL", 1e9
    for n in range(4000):
        now = n * 0.05
        if n % 40 == 0:
            keys = [rng.choice((-1, 0, 1, 1)) for _ in range(4)]
        if n % 4 == 0:
            p.obstacles.add_scan(scan_around(site, pos, yaw, noise), now)
        p.set_input(*keys, now)
        turn = p.step(0.05, now, pos, yaw)[3]
        p.energy_wh = c.BATTERY_WH
        pos, yaw = [a + v * 0.05 for a, v in zip(pos, p.vel)], yaw + turn * 0.05
        nearest = min(nearest, gap_to_obstacles(site.obstacles, pos))
    assert nearest > 1.0


# --- the site and its fake LiDAR -------------------------------------------------------

def test_sites_are_random_repeatable_and_leave_the_pad_and_turbines_free():
    for blades in (False, True):
        a, b = obstacle_site(5, blades), obstacle_site(5, blades)
        assert a.obstacles == b.obstacles != obstacle_site(6, blades).obstacles
        assert gap_to_obstacles(a.obstacles, (0, 0, 10)) > 4
    assert not SITES["small"]().obstacles and len(SITES["obstacles"](3).obstacles) == 6
    assert SITES["obstacles_blades"]().blades
    film = SITES["obstacles_photos"](1)
    assert film.zoom and len(film.obstacles) == 6


def test_flight_code_never_reads_the_true_obstacles():
    folder = Path(c.__file__).parent
    for name in ("control.py", "obstacles.py", "geometry.py"):
        text = (folder / name).read_text()
        assert "site_obstacles import" not in text and "site.obstacles" not in text


def test_fake_scan_agrees_with_the_shapes():
    """Every return lies on a surface, and no surface lies in front of it."""
    rng, noise = random.Random(2), np.random.default_rng(2)
    for kind in KINDS:
        solids = make(kind, 9.0, 2.0, rng).solids
        pos = np.array([1.0, 0.0, 6.0])
        r = scan_solids(solids, pos, 0.5, noise)
        turn = np.array([[math.cos(.5), math.sin(.5), 0], [-math.sin(.5), math.cos(.5), 0],
                         [0, 0, 1]])
        ok = np.isfinite(r)
        points = pos + (o.RAYS[ok] @ turn) * r[ok, None]
        above = points[:, 2] > 0.3
        assert above.sum() > 5, kind
        assert np.min([gap(s, points[above]) for s in solids], axis=0).__abs__().max() < 0.2
        halfway = pos + (points - pos) * 0.97 - (points - pos) * 0.2 / r[ok, None]
        assert np.min([gap(s, halfway) for s in solids]) > -0.01


def test_world_draws_the_obstacles_and_the_lidar():
    site = obstacle_site(1)
    world = ET.fromstring(build_world(site.turbines, obstacles=site.obstacles))
    assert sum(m.get("name").startswith("obstacle") for m in world.iter("model")) == 6
    sensor = next(s for s in world.iter("sensor") if s.get("name") == "around")
    across, up = (int(sensor.find(f".//{k}/samples").text) for k in ("horizontal", "vertical"))
    assert across * up == len(o.RAYS)
    assert "obstacle0" not in build_world(default_site())


def test_fast_enough():
    site = obstacle_site(2)
    rig = Rig(site.obstacles, site.turbines)
    took = []
    for n in range(60):
        pos = (12.0, 25.0 - n * 0.8, 6.0)
        scan = scan_around(rig.site, pos, 0.0, rig.noise)
        rig.t += 0.2
        began = time.thread_time()
        rig.avoider.tick(rig.t, pos, 0.0, rig.turbines)
        rig.avoider.add_scan(scan, rig.t)
        rig.avoider.planned_at = -1e9
        rig.avoider._plan(pos, (0, 0, 14), rig.turbines)
        rig.avoider.limit(pos, rig.avoider.slide(pos, (0, -5, 0)))
        took.append(time.thread_time() - began)
    assert sorted(took)[30] < 0.030          # a scan and a new route in the same step
