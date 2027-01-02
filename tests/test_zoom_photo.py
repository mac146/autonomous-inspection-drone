"""Where a zoom photo says the damage is, and that a close look can reject it."""
import math
import unittest

import cv2
import numpy as np

from perception.camera_detector import Detection
from decision_engine.budget_planner import BudgetPlannerEngine
from perception.zoom_photo import RotorDrift, ZoomDetection, aim, blade_end, blade_offset, from_boxes, judge, on_blade
from simulation.cockpit.control import Autopilot
from simulation.cockpit.layout import HUB_Z, ROTOR_X, Turbine


class Geometry(unittest.TestCase):
    def test_middle_of_the_photo_is_the_point_aimed_at(self):
        for heading, ahead in ((0.0, 4.0), (math.pi, -6.0)):
            sign = 1 if ahead > 0 else -1
            yaw, pitch = aim((0, 0, 20), (ahead, 0.7, 21.2), heading)
            height, left = ZoomDetection(1, 0, 0, yaw, pitch, (0, 0, 20)).locate(20, abs(ahead))
            self.assertAlmostEqual(height, 21.2)
            self.assertAlmostEqual(sign * left, 0.7)

    def test_right_and_up_in_the_photo(self):
        height, left = ZoomDetection(1, 0.1, 0.2, 0, 0, (0, 0, 20)).locate(20, 5)
        self.assertAlmostEqual(height, 21.0)
        self.assertAlmostEqual(left, -0.5)


def close_look(shows):
    """Fly a close look at blade A's front; `shows(n)` says if photo n shows the damage."""
    events = []
    t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
    auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: events.append((k, x)), 2.0,
                     blades=True, zoom=True)
    auto.phase, auto.stops = "DWELL", [("front", 0, 5.6, True)]
    auto.focus = {"id": "T1", "blade": 0, "side": "front", "at": 3.0, "y": 0.0,
                  "z": HUB_Z + 3, "conf": 0.97}
    pos = auto._close_up(t, None)
    target = auto.zoom_target(pos)[0]
    yaw, pitch = aim((pos[0] + 0.6, pos[1], pos[2]), target, 0.0)
    for n in range(60):
        if auto.phase != "DWELL":
            break
        seen = [ZoomDetection(0.97, 0, 0, yaw, pitch, pos)] if shows(n // 5) else []
        auto.step(0.1, pos, 90.0, seen, n // 5)
    return auto, events


class Centring(unittest.TestCase):
    def test_finds_how_far_the_blade_is_off_centre(self):
        hfov, distance = 0.4, 5.0
        per_m = 800 / math.tan(hfov / 2) / distance
        for mirrored in (False, True):
            for angle in (0.0, 0.7, 1.9, 2.8):
                photo = np.full((1600, 1600, 3), (140, 184, 230), np.uint8)
                # A blade whose axis passes 0.3 m left and 0.2 m up of the middle.
                sign = -1 if mirrored else 1
                way = np.array([-sign * math.sin(angle), math.cos(angle)])
                ends = [np.array([0.3, 0.2]) + k * 3 * way for k in (-1, 1)]
                ends = [(int(800 - p[0] * per_m), int(800 - p[1] * per_m)) for p in ends]
                cv2.line(photo, *ends, (200, 204, 205), int(0.6 * per_m))
                left, up = blade_offset(photo, hfov, distance, angle, 0.6, mirrored)
                across = np.array([sign * math.cos(angle), math.sin(angle)])
                self.assertAlmostEqual(float(np.dot([left, up], across)),
                                       float(np.dot([0.3, 0.2], across)), delta=0.08)

    def test_says_so_when_there_is_no_blade(self):
        sky = np.full((1600, 1600, 3), (140, 184, 230), np.uint8)
        self.assertIsNone(blade_offset(sky, 0.4, 5.0, 0.3, 0.6, False))


class OnBlade(unittest.TestCase):
    def test_a_tree_beside_the_blade_does_not_count(self):
        def check(x):
            return on_blade((x, 700, 100, 100), 1500, 1600, 0.4, 4.0, 0.0, 0.5, False, (0.0, 0.0))
        self.assertTrue(check(700))
        self.assertFalse(check(1300))


class SecondOpinion(unittest.TestCase):
    """An upright grey blade in front of green hills."""

    def look(self, answers):
        photo = np.full((1600, 1600, 3), (60, 140, 60), np.uint8)
        photo[:, 640:960] = (200, 204, 205)
        photo[760:800, 780:820] = (120, 60, 30)
        pictures = []

        def detector(view):
            pictures.append(view)
            return [Detection(b, 0.97, view.shape[:2], 0.4)
                    for b in answers[len(pictures) - 1]]
        return judge(detector, photo, 0.4, 4.0, 0.0, 0.8, False, lambda v: v)[1], pictures

    def test_damage_found_twice_counts_and_the_hills_are_gone_the_second_time(self):
        found, (first, second) = self.look([[(700, 650, 90, 90)], [(720, 660, 90, 90)]])
        self.assertEqual(len(found), 1)
        self.assertEqual(tuple(first[700, 50]), (60, 140, 60))
        self.assertEqual(tuple(second[700, 50]), (200, 204, 205))
        self.assertTrue((first[650:750, 650:750] == second[650:750, 650:750]).all())

    def test_found_once_or_somewhere_else_does_not_count(self):
        self.assertEqual(self.look([[(700, 650, 90, 90)], []])[0], [])
        self.assertEqual(self.look([[(700, 650, 90, 90)], [(700, 100, 90, 90)]])[0], [])

    def test_no_second_look_without_a_sighting(self):
        self.assertEqual(len(self.look([[]])[1]), 1)


class FirstSighting(unittest.TestCase):
    def fly(self, shows):
        """Scan blade A upwards past damage 3 m out; `shows(k)`: does photo k show it?"""
        t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
        auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, 1.0, blades=True, zoom=True)
        auto.phase, auto.stops = "BLADES", [("front", 0, 5.6, True)]
        auto.first_back = None
        pos, photo, in_view = list(auto._blade_point(t, ("front", 0, 1.3, False))), 0, 0
        for n in range(900):
            seen = []
            if n % 15 == 0:              # a photo every 1.5 s, slower than the drone needs
                photo += 1
                if abs(pos[2] - HUB_Z - 3.0) < 0.5:
                    in_view += 1
                    if shows(in_view):
                        yaw, pitch = aim((pos[0] + 0.6, 0, pos[2]),
                                         (18.0 + ROTOR_X - 0.06, 0, HUB_Z + 3.0), 0.0)
                        seen = [ZoomDetection(0.97, 0, 0, yaw, pitch, tuple(pos))]
            if not auto.stops or auto.findings:
                break
            goal, speed = auto.step(0.1, pos, 90.0, seen, photo)
            gap = math.dist(goal, pos)
            if gap > 1e-6:
                step = min(speed * 0.1, gap) / gap
                pos = [p + (g - p) * step for p, g in zip(pos, goal)]
        return auto, n

    def test_stops_for_one_good_photo_until_it_is_sure(self):
        auto, _ = self.fly(lambda k: True)
        self.assertEqual(len(auto.findings), 1)

    def test_scans_right_to_the_end_of_the_blade(self):
        t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
        auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, 1.0, blades=True, zoom=True)
        auto.phase, auto.stops, auto.first_back = "BLADES", [("front", 0, 5.6, True)], None
        x = auto._blade_point(t, auto.stops[0])[0]
        auto.step(0.1, (x, 0.0, HUB_Z + 5.0), 90.0, [], 1)
        self.assertEqual(len(auto.stops), 1)
        for photo in (2, 3):
            self.assertEqual(len(auto.stops), 1)
            auto.step(0.1, (x, 0.0, HUB_Z + 5.5), 90.0, [], photo)
        self.assertEqual(len(auto.stops), 0)

    def test_waits_for_the_last_photo_of_a_blade(self):
        """The answer came when the drone had already left, twice in two flights."""
        t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
        auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, 1.0, blades=True, zoom=True)
        auto.phase, auto.stops, auto.first_back = "BLADES", [("front", 0, 5.6, True)], None
        x = auto._blade_point(t, auto.stops[0])[0]
        end, before = (x, 0.0, HUB_Z + 5.5), (x, 0.0, HUB_Z + 4.6)
        for _ in range(10):              # at the end, the photo taken on the way not judged yet
            auto.step(0.1, end, 90.0, [], 1)
        yaw, pitch = aim((x + 0.6, 0, HUB_Z + 4.6), (18.0 + ROTOR_X - 0.06, 0, HUB_Z + 4.4), 0.0)
        late = ZoomDetection(0.97, 0, 0, yaw, pitch, before)
        goal, _ = auto.step(0.1, end, 90.0, [late], 2)
        goal, _ = auto.step(0.1, end, 90.0, [late], 2)
        self.assertEqual(len(auto.stops), 1)
        self.assertAlmostEqual(goal[2], HUB_Z + 4.4, delta=0.1)

    def test_does_not_wait_for_ever_for_photos(self):
        t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
        auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, 1.0, blades=True, zoom=True)
        auto.phase, auto.stops, auto.first_back = "BLADES", [("front", 0, 5.6, True)], None
        x = auto._blade_point(t, auto.stops[0])[0]
        for _ in range(60):
            if auto.stops:
                auto.step(0.1, (x, 0.0, HUB_Z + 5.5), 90.0, [], 1)
        self.assertEqual(len(auto.stops), 0)

    def test_slows_down_when_photos_are_judged_slowly(self):
        def metres_between_photos(seconds):
            t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
            auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, 1.0, blades=True,
                             zoom=True)
            auto.phase, auto.stops, auto.first_back = "BLADES", [("front", 0, 5.6, True)], None
            x = auto._blade_point(t, auto.stops[0])[0]
            every = round(seconds / 0.1)
            speeds = [auto.step(0.1, (x, 0.0, HUB_Z + 2), 90.0, [], n // every)[1]
                      for n in range(40 * every)][-10 * every:]
            return sum(speeds) / len(speeds) * seconds
        self.assertAlmostEqual(metres_between_photos(0.5), 0.5, delta=0.05)
        self.assertLess(metres_between_photos(3.0), 0.55)

    def test_one_odd_photo_neither_reports_nor_traps_the_drone(self):
        auto, n = self.fly(lambda k: k == 1)
        self.assertEqual(auto.findings, [])
        self.assertLess(n, 300)


class BatteryPlan(unittest.TestCase):
    def test_what_is_left_shrinks_as_the_blades_get_done(self):
        """It used to grow: a flight on schedule looked slower and slower until each turbine's
        end, and the drone refused close looks with 90% battery."""
        t = [Turbine(f"T{n}", 18.0, 25.0 * n, "high", [], 0.0) for n in range(4)]
        auto = Autopilot(BudgetPlannerEngine(), t, lambda k, x: None, 5.0, blades=True, zoom=True)
        auto.phase, stops = "BLADES", auto._plan_blades()
        pos, left = auto._blade_point(t[0], stops[0]), []
        for done in range(12):
            auto.stops = stops[done:]
            auto.moving_s = 1.1 * (auto._leg_s() + auto._scan_s() - auto._scan_left_s())
            left.append(auto._energy_plan(pos, 90.0)["route_wh"])
        self.assertEqual(left, sorted(left, reverse=True))
        self.assertAlmostEqual(auto.pace, 1.1)

    def test_a_slow_detector_makes_the_plan_longer(self):
        t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
        auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, blades=True, zoom=True)
        fast, auto.photo_s = auto._scan_s(), 2.0
        self.assertGreater(auto._scan_s(), fast + 30)


class WanderingPosition(unittest.TestCase):
    """The drone's own position is up to a metre wrong; the photos show by how much."""

    def autopilot(self):
        t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
        auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, 1.0, blades=True, zoom=True)
        auto.phase, auto.stops, auto.first_back = "BLADES", [("front", 0, 5.6, True)], None
        return t, auto

    def test_three_blades_give_both_directions(self):
        drift, true = RotorDrift(), np.array([0.7, -0.5])
        for degrees in (20, 140, 260):
            way = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
            for _ in range(5):
                drift.seen(way, float(np.dot(way, true)))
        self.assertLess(float(np.abs(drift.at - true).max()), 0.1)

    def test_an_impossible_jump_is_not_believed(self):
        drift = RotorDrift()
        self.assertFalse(drift.seen((1.0, 0.0), 2.4))
        self.assertEqual(float(drift.at[0]), 0.0)

    def test_doubt_grows_again_but_not_for_ever(self):
        drift = RotorDrift()
        drift.seen((1.0, 0.0), 0.3)
        sure = drift.doubt((1.0, 0.0))
        drift.later(10)
        self.assertGreater(drift.doubt((1.0, 0.0)), sure + 0.1)
        drift.later(1000)
        self.assertLessEqual(drift.doubt((1.0, 0.0)), RotorDrift.MOST_M + 1e-6)

    def test_camera_and_drone_follow_the_blade(self):
        t, auto = self.autopilot()
        for _ in range(5):               # blade A is upright: y is what it shows
            auto.blade_seen("T1", 0.0, (0.8, HUB_Z + 3))
        point, _, _ = auto.zoom_target((11.8, 0.8, HUB_Z + 3.0))
        self.assertAlmostEqual(point[1], 0.8, delta=0.06)
        self.assertAlmostEqual(auto._blade_point(t, auto.stops[0])[1], 0.8, delta=0.06)

    def test_damage_counts_although_the_map_says_it_is_beside_the_blade(self):
        t, auto = self.autopilot()
        seen = auto._sighting(t, 1.1, HUB_Z + 3.0, 0.97)
        self.assertEqual(seen["blade"], 0)
        self.assertAlmostEqual(seen["at"], 3.0)

    def test_the_surest_sightings_decide_where_it_is(self):
        t, auto = self.autopilot()
        auto.focus = auto._sighting(t, 0.0, HUB_Z + 2.0, 0.97)
        auto.places = [(3.0, 0.1), (2.0, 0.8)]
        auto._report(0.97)
        self.assertAlmostEqual(auto.findings[0]["radius_m"], 3.0, delta=0.1)

    def test_searches_on_both_sides_when_the_blade_is_lost(self):
        _, auto = self.autopilot()
        auto.blade_seen("T1", 0.0, (0.0, HUB_Z + 3))
        sides = set()
        for _ in range(8):
            auto.blade_missed("T1")
            sides.add(round(auto.zoom_target((11.8, 0.0, HUB_Z + 3.0))[0][1], 1))
        self.assertTrue({0.6, -0.6} <= sides)

    def test_the_search_ends_when_the_tower_hides_the_blade(self):
        t, auto = self.autopilot()
        auto.blade_seen("T1", 0.0, (0.0, HUB_Z + 3))
        pos, waited = (auto._blade_point(t, auto.stops[0])[0], 0.0, HUB_Z + 3.0), 0
        for n in range(200):
            auto.blade_missed("T1")
            waited += auto.step(0.1, pos, 90.0, [], n)[0] == pos
        self.assertGreater(waited, 10)
        self.assertLess(waited, 60)

    def test_finds_the_tip_in_a_photo(self):
        for mirrored in (False, True):
            photo = np.full((1600, 1600, 3), (140, 184, 230), np.uint8)
            per_m = 800 / math.tan(0.2) / 5.0
            photo[int(800 - 0.4 * per_m):, int(800 - 0.25 * per_m):int(800 + 0.25 * per_m)] = 200
            end = blade_end(photo, 0.4, 5.0, 0.0, 0.5, mirrored, (0.0, 0.0))
            self.assertAlmostEqual(end, 0.4, delta=0.06)
        whole = np.full((1600, 1600, 3), 200, np.uint8)
        self.assertIsNone(blade_end(whole, 0.4, 5.0, 0.0, 0.5, False, (0.0, 0.0)))


class FlyingBack(unittest.TestCase):
    def test_camera_keeps_looking_at_what_was_spotted(self):
        """It looked straight ahead, at the tip, and gave up damage it had seen twice."""
        t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
        auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, 1.0, blades=True, zoom=True)
        auto.phase, auto.stops, auto.first_back = "BLADES", [("front", 0, 5.6, True)], None
        x = auto._blade_point(t, auto.stops[0])[0]
        past, before = (x, 0.0, HUB_Z + 5.9), (x, 0.0, HUB_Z + 4.5)
        yaw, pitch = aim((x + 0.6, 0, HUB_Z + 4.5), (18.0 + ROTOR_X - 0.06, 0, HUB_Z + 4.4), 0.0)
        auto.step(0.1, past, 90.0, [ZoomDetection(0.95, 0, 0, yaw, pitch, before)], 1)
        self.assertAlmostEqual(auto.zoom_target(past)[0][2], HUB_Z + 4.4, delta=0.1)
        auto.step(0.1, past, 90.0, [], 2)        # this one was taken before the camera turned
        self.assertIsNotNone(auto.spotted)
        auto.step(0.1, past, 90.0, [], 3)
        self.assertIsNone(auto.spotted)
        self.assertGreater(auto.zoom_target(past)[0][2], HUB_Z + 5.5)


class WhatItLooksLike(unittest.TestCase):
    def test_size_and_kind_come_from_all_photos(self):
        t = Turbine("T1", 18.0, 0.0, "high", [], 0.0)
        auto = Autopilot(BudgetPlannerEngine(), [t], lambda k, x: None, 1.0, blades=True, zoom=True)
        auto.phase, auto.stops = "BLADES", [("front", 0, 5.6, True)]
        pos = auto._blade_point(t, ("front", 0, 3.0, False))
        found = [Detection((700, 700, w, 80), 0.97, (1500, 1500), 0.4, kind=k)
                 for w, k in ((200, "crack"), (210, "crack"), (900, None))]
        yaw, pitch = aim((pos[0] + 0.6, *pos[1:]), (18.0 + ROTOR_X - 0.06, 0, HUB_Z + 3), 0.0)
        for d in found:
            auto._remember(auto._candidate(pos, from_boxes([d], 1600, 1600, 0.4, yaw, pitch, pos)))
        expected = 100 * 210 / (800 / math.tan(0.2)) * (4.5 - 0.6 - 0.06)
        looks = auto._looks_like()
        self.assertAlmostEqual(looks["size_cm"], expected, delta=2)
        self.assertEqual(looks["damage_type"], "crack")


class GoingHome(unittest.TestCase):
    def test_says_which_turbines_it_never_finished(self):
        said, t = [], [Turbine(f"T{n}", 18.0, 25.0 * n, "high", [], 0.0) for n in range(3)]
        auto = Autopilot(BudgetPlannerEngine(), t, lambda k, x: said.append(x), blades=True,
                         zoom=True)
        auto.i, auto.phase = 1, "SCAN"
        auto.step(0.1, (10.0, 25.0, 9.0), 14.0, [], 1)
        self.assertEqual(auto.phase, "HOME")
        self.assertIn("Not fully inspected: T1, T2", said)

    def focused(self):
        auto, _ = close_look(lambda n: True)
        auto.findings.clear()
        auto.phase, auto.looks, auto.hits = "BLADES", 0, 0
        auto.focus = {"id": "T1", "blade": 1, "side": "back", "at": 2.4, "y": 0.0, "z": HUB_Z,
                      "conf": 0.99}
        return auto

    def test_damage_is_reported_before_flying_home(self):
        auto = self.focused()
        auto._apply("RETURN_TO_BASE")
        self.assertEqual(auto.phase, "HOME")
        self.assertEqual([f["blade"] for f in auto.findings], ["B"])
        auto.stop_early()                # and only once
        self.assertEqual(len(auto.findings), 1)

    def test_what_a_close_look_did_not_show_again_stays_unreported(self):
        auto = self.focused()
        auto.looks, auto.hits = 6, 1
        auto.stop_early()
        self.assertEqual(auto.findings, [])

    def test_low_battery_means_no_close_look_but_the_scan_goes_on(self):
        auto = self.focused()
        decision = auto._decide((10.0, 0.0, HUB_Z), 24.0)
        self.assertEqual(decision, "SKIP_LOW_PRIORITY_TARGET")


class CloseLook(unittest.TestCase):
    def test_skipped_sightings_are_still_reported(self):
        auto, events = close_look(lambda n: True)
        auto.findings.clear()
        auto.focus = {"id": "T1", "blade": 1, "side": "front", "at": 3.0, "y": 0.0, "z": HUB_Z,
                      "conf": 0.97}
        auto._apply("SKIP_LOW_PRIORITY_TARGET")
        self.assertFalse(auto.findings[0]["seen_up_close"])
        self.assertIn("not examined up close", events[-1][1])

    def test_damage_seen_again_is_reported_where_it_is(self):
        auto, _ = close_look(lambda n: True)
        self.assertEqual(len(auto.findings), 1)
        self.assertEqual(auto.findings[0]["blade"], "A")
        self.assertAlmostEqual(auto.findings[0]["radius_m"], 3.0, delta=0.1)

    def test_damage_not_seen_again_is_dropped_and_said_so(self):
        auto, events = close_look(lambda n: n == 0)
        self.assertEqual(auto.findings, [])
        self.assertTrue(any("not confirmed" in text for _, text in events))


if __name__ == "__main__":
    unittest.main()
