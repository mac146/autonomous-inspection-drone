"""Measure the camera detector on images rendered by the simulator.

Builds turbines with random defects and look-alike markings, moves the drone's camera
to random viewpoints, and compares detections with the known truth. Decoys and defects
are separate marks, so both misses and false alarms can happen.

    source /opt/ros/jazzy/setup.bash
    python3 simulation/cockpit/evaluate_perception.py --seed 101 --save

Results describe SIMULATED images only; real blades and lighting are much harder.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["GZ_PARTITION"] = f"perception_{os.getpid()}"

import cv2
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_pb2 import Pose
from gz.transport13 import Node

from perception.camera_detector import detect_corrosion
from simulation.cockpit.layout import (
    CAM_FORWARD, CAM_H, CAM_HFOV, CAM_W, SPACING, TOWER_RADIUS, Mark, Turbine)
from simulation.cockpit.server import start_gazebo, stop_gazebo, to_jpeg, to_rgb
from simulation.cockpit.world import build_world

KINDS = ["rust", "faint_rust", "red_band", "mud", "label"]
MATCH_M = 0.9


def random_site(rng, count=14):
    site = []
    for i in range(count):
        marks = [Mark(rng.choice(KINDS), z, rng.uniform(0.35, 1.1))
                 for z in (4.0, 8.0, 12.0) if rng.random() < 0.8]
        site.append(Turbine(f"T{i}", 18.0, i * SPACING, "normal", marks))
    return site


def wilson(k, n):
    """95% interval for a proportion."""
    if not n:
        return None
    p, z = k / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [round((mid - half) / (1 + z * z / n), 3), round((mid + half) / (1 + z * z / n), 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--views", type=int, default=120)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--detector", choices=["rust", "blade"], default="rust")
    ap.add_argument("--save", action="store_true", help="write config/perception_measured.json")
    ap.add_argument("--images", help="folder for the images it got wrong")
    args = ap.parse_args()
    detect = detect_corrosion
    if args.detector == "blade":
        from perception.blade_detector import BladeDetector
        detect = BladeDetector()
    rng = random.Random(args.seed)
    site = random_site(rng)

    cond, frame = threading.Condition(), {"n": 0, "msg": None, "t": 0.0}

    def on_image(m):
        with cond:
            frame.update(n=frame["n"] + 1, msg=m,
                         t=m.header.stamp.sec + m.header.stamp.nsec / 1e9)
            cond.notify_all()

    pose = {}

    def on_pose(m):
        stamp = m.header.stamp
        pose["p"] = (m.position.x, m.position.y, m.position.z)
        pose["t"] = stamp.sec + stamp.nsec / 1e9

    node = Node()
    node.subscribe(Image, "/cockpit/nose", on_image)
    node.subscribe(Pose, "/model/drone/pose", on_pose)
    proc = start_gazebo(build_world(site, chase=False, seed=args.seed), "perception_eval")
    tally = {k: [0, 0] for k in KINDS}          # kind -> [detected, shown]
    clean_views = clean_alarms = stray = true_hits = used = 0
    try:
        with cond:
            if not cond.wait_for(lambda: frame["n"] > 2, 40):
                sys.exit("No camera images; see ~/sim/perception_eval.log")
        for v in range(args.views):
            t = rng.choice(site)
            dist = rng.uniform(3.0, 7.0)          # camera to tower surface
            req = Pose()
            req.name = "drone"
            want = (t.x - TOWER_RADIUS - dist - CAM_FORWARD,
                    t.y + rng.uniform(-0.6, 0.6), rng.uniform(3.0, 13.0))
            req.position.x, req.position.y, req.position.z = want
            req.orientation.w = 1.0
            node.request("/world/cockpit/set_pose", req, Pose, Boolean, 2000)
            deadline = time.time() + 2
            while time.time() < deadline and math.dist(pose.get("p", (0, 0, 0)), want) > 0.05:
                time.sleep(0.01)
            if math.dist(pose.get("p", (0, 0, 0)), want) > 0.05:
                continue
            # Only accept an image taken after the move, by the simulator's own clock.
            # Counting frames is not enough: a busy computer delivers old ones late.
            arrived = pose["t"]
            with cond:
                if not cond.wait_for(lambda: frame["t"] > arrived + 0.15, 5):
                    continue
                rgb = to_rgb(frame["msg"])
            used += 1
            dets = [d for d in detect(rgb, CAM_HFOV) if d.confidence >= args.threshold]
            heights = [d.locate(want[2], dist)[0] for d in dets]
            half = dist * math.tan(CAM_HFOV / 2) * CAM_H / CAM_W
            visible = [m for m in t.marks if abs(m.z - want[2]) < half - 0.6 * m.size]
            partial = [m for m in t.marks if m not in visible and abs(m.z - want[2]) < half + m.size]
            wrong = False
            for m in visible:
                hit = any(abs(h - m.z) < MATCH_M for h in heights)
                tally[m.kind][0] += hit
                tally[m.kind][1] += 1
                wrong |= hit != m.is_defect
            for h in heights:
                near = [m for m in visible + partial if abs(h - m.z) < MATCH_M + 0.3]
                true_hits += any(m.is_defect for m in near)
                stray += not any(m.is_defect for m in near)
            if not any(m.is_defect for m in visible + partial):
                clean_views += 1
                clean_alarms += bool(heights)
            if wrong and args.images:
                Path(args.images).mkdir(parents=True, exist_ok=True)
                (Path(args.images) / f"wrong_{v:03d}.jpg").write_bytes(to_jpeg(rgb))
    finally:
        stop_gazebo(proc)

    hits = tally["rust"][0] + tally["faint_rust"][0]
    shown = tally["rust"][1] + tally["faint_rust"][1]
    result = {
        "source": "simulated images", "detector": args.detector, "seed": args.seed, "views": used,
        "threshold": args.threshold,
        "recall": round(hits / shown, 3), "recall_95ci": wilson(hits, shown),
        "defects_shown": shown,
        "false_alarm_rate": round(clean_alarms / clean_views, 3),
        "false_alarm_95ci": wilson(clean_alarms, clean_views), "clean_views": clean_views,
        "precision": round(true_hits / max(1, true_hits + stray), 3),
        "flagged_by_kind": {k: f"{a}/{b}" for k, (a, b) in tally.items()},
    }
    print(json.dumps(result, indent=2))
    if args.save:
        path = ROOT / "config" / "perception_measured.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        print("saved", path)


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    os._exit(0)                 # Gazebo's Python bindings can hang at interpreter exit
