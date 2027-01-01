"""How well the real-damage detector does through the drone's zoom camera, without flying.

    source /opt/ros/jazzy/setup.bash
    python3 perception/evaluate_zoom_photos.py --seeds 0 7        (about half a minute each)

Renders the photos site in Gazebo and takes one picture of every photo on the blades, and of
plain blade and blade tips, at inspection distance and up to 0.2 m off centre.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.image_pb2 import Image
from gz.msgs10.pose_v_pb2 import Pose_V

from perception.blade_detector import BladeDetector
from perception.zoom_photo import judge
from simulation.cockpit.layout import HUB_Z, ROTOR_X, photo_site
from simulation.cockpit.scenery import ZOOM_HFOV, chord, expose
from simulation.cockpit.world import build_world

FRONT_M, BACK_M = 3.9, 6.4       # camera to blade while scanning


def evaluate(seed, detector):
    os.environ["GZ_PARTITION"] = f"zoomtest{os.getpid()}_{seed}"
    from gz.transport13 import Node
    from simulation.cockpit.server import start_gazebo, stop_gazebo, to_rgb
    site, rng = photo_site(seed or None), random.Random(1)
    gazebo, node, got = start_gazebo(build_world(site.turbines, False, 1, True, True),
                                     "zoomtest"), Node(), {"n": 0}

    def on_image(m):
        got["image"], got["n"] = to_rgb(m), got["n"] + 1
    node.subscribe(Image, "/cockpit/zoom", on_image)

    def photo(x, y, z, yaw):
        poses = Pose_V()
        p = poses.pose.add()
        p.name, p.position.x, p.position.y, p.position.z = "zoom", x, y, z
        p.orientation.w, p.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
        node.request("/world/cockpit/set_pose_vector", poses, Pose_V, Boolean, 500)
        seen, end = got["n"], time.monotonic() + 10
        while got["n"] < seen + 2:
            if time.monotonic() > end:
                raise RuntimeError("no pictures from Gazebo")
            time.sleep(0.02)
        return got["image"]
    rows = []
    try:
        end = time.monotonic() + 60
        while not got["n"]:
            if time.monotonic() > end or gazebo.poll() is not None:
                raise RuntimeError("Gazebo did not start, see ~/sim/zoomtest.log")
            time.sleep(0.2)
        for t in site.turbines:
            spots = [(m.photo, m.blade, m.along, m.side) for m in t.marks]
            used = {(blade, side) for _, blade, _, side in spots}
            spots += [("plain", b, rng.uniform(1.6, 5), s) for b in range(3)
                      for s in ("front", "back") if (b, s) not in used][:2]
            spots += [("tip", b, rng.uniform(5.2, 5.7), s) for b in range(3)
                      for s in ("front", "back") if not any(
                          m.blade == b and m.side == s and m.along > 4.3 for m in t.marks)]
            for name, blade, along, side in spots:
                a = math.radians(t.rotor_deg + 120 * blade)
                distance, sign = (FRONT_M, -1) if side == "front" else (BACK_M, 1)
                image = photo(t.x + ROTOR_X + sign * distance,
                              t.y - math.sin(a) * along + rng.uniform(-0.2, 0.2),
                              HUB_Z + math.cos(a) * along + rng.uniform(-0.2, 0.2),
                              0.0 if side == "front" else math.pi)
                found = judge(detector, image, ZOOM_HFOV, distance, a, chord(along),
                              side == "back", expose)[1]
                rows.append({"seed": seed, "turbine": t.id, "photo": name, "side": side,
                             "alarm": bool(found)})
    finally:
        stop_gazebo(gazebo)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 7])
    ap.add_argument("--out", type=Path, default=Path("results/zoom_photos.json"))
    args = ap.parse_args()
    detector, rows = BladeDetector(), []
    for seed in args.seeds:
        rows += evaluate(seed, detector)
    out = {}
    for side in ("front", "back"):
        damage = [r["alarm"] for r in rows if r["side"] == side and r["photo"].startswith("damage")]
        fine = [r["alarm"] for r in rows if r["side"] == side and not r["photo"].startswith("damage")]
        out[side] = {"damage": len(damage), "found": sum(damage), "healthy": len(fine),
                     "false_alarms": sum(fine)}
    print(json.dumps(out, indent=1))
    args.out.parent.mkdir(exist_ok=True)
    args.out.write_text(json.dumps({"summary": out, "views": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
