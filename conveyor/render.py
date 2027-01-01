"""Photograph a simulated conveyor with Gazebo's thermal camera and measure what it reads.

Replaces the assumed blur and noise in conveyor/site.py: rollers with known temperatures are
rendered from the heights the drone would use, and a detector that is only told where each
roller should be reads them back.

    source /opt/ros/jazzy/setup.bash
    python3 conveyor/render.py --save

Gazebo renders true surface temperatures. It knows nothing about emissivity, reflections,
motion blur or haze, so those still have to be measured on a real camera.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("GZ_PARTITION", f"thermal_{os.getpid()}")

import numpy as np

AMBIENT_K, BELT_K, RESOLUTION = 293.0, 298.0, 0.01
WIDTH, HEIGHT, HFOV = 320, 256, 0.8          # a common small thermal camera
ROLLER_LENGTH, ROLLER_RADIUS, BELT_WIDTH = 0.38, 0.07, 1.2
SPACING = 1.5
VIEWS = {"fly past": 8.0, "closer": 2.5}     # metres from the rollers


def world(temperatures):
    """A belt along x; the hot part of a roller is its end bearing, facing the camera (-y)."""
    def body(name, shape, pose, kelvin):
        return (f'<visual name="{name}"><pose>{pose}</pose><geometry>{shape}</geometry>'
                '<plugin filename="gz-sim-thermal-system" name="gz::sim::systems::Thermal">'
                f"<temperature>{kelvin:.2f}</temperature></plugin></visual>")
    parts = [body("belt", f"<box><size>{len(temperatures) * SPACING + 4} {BELT_WIDTH} 0.02</size></box>",
                  f"{(len(temperatures) - 1) * SPACING / 2} 0 1.2 0 0 0", BELT_K)]
    for i, hot in enumerate(temperatures):
        x, y = i * SPACING, -BELT_WIDTH / 2 + 0.1
        parts.append(body(f"frame{i}", "<box><size>0.08 1.5 0.08</size></box>", f"{x} 0 0.95 0 0 0",
                          BELT_K - 2))
        parts.append(body(f"roller{i}", f"<cylinder><radius>{ROLLER_RADIUS}</radius>"
                          f"<length>{ROLLER_LENGTH}</length></cylinder>",
                          f"{x} {y} 1.1 1.5708 0 0", BELT_K + 0.3 * hot))
        parts.append(body(f"bearing{i}", f"<cylinder><radius>{ROLLER_RADIUS + 0.01}</radius>"
                          "<length>0.1</length></cylinder>",
                          f"{x} {y - ROLLER_LENGTH / 2} 1.1 1.5708 0 0", BELT_K + hot))
    cameras = f"""<model name="camera"><static>true</static><pose>0 -5 3 0 0 1.5708</pose>
<link name="link"><sensor name="thermal" type="thermal"><camera><horizontal_fov>{HFOV}</horizontal_fov>
<image><width>{WIDTH}</width><height>{HEIGHT}</height><format>L16</format></image>
<clip><near>0.1</near><far>100</far></clip></camera><always_on>1</always_on>
<update_rate>10</update_rate><topic>/thermal</topic></sensor></link></model>"""
    plugins = "".join(
        f'<plugin filename="gz-sim-{f}-system" name="gz::sim::systems::{n}">{extra}</plugin>'
        for f, n, extra in [("physics", "Physics", ""), ("user-commands", "UserCommands", ""),
                            ("scene-broadcaster", "SceneBroadcaster", ""),
                            ("sensors", "Sensors", "<render_engine>ogre2</render_engine>")])
    return f"""<?xml version="1.0"?><sdf version="1.9"><world name="belt">{plugins}
<atmosphere type="adiabatic"><temperature>{AMBIENT_K}</temperature></atmosphere>
<light type="directional" name="sun"><direction>0.3 0.3 -0.9</direction></light>
<model name="ground"><static>true</static><link name="link">{body("ground",
    "<plane><normal>0 0 1</normal><size>200 200</size></plane>", "0 0 0 0 0 0", AMBIENT_K + 3)}</link></model>
<model name="conveyor"><static>true</static><link name="link">{"".join(parts)}</link></model>
{cameras}</world></sdf>"""


def camera_pose(x, distance, down=0.45):
    """(x, y, z, pitch) looking across the belt and down at the bearing at x."""
    y = -BELT_WIDTH / 2 - 0.1
    return x, y - distance * math.cos(down), 1.1 + distance * math.sin(down), down


def through_the_lens(kelvin, distance, speed, rng, netd, lag=0.010):
    """What Gazebo leaves out: lens softness, smear while moving, pixel noise.

    A small uncooled thermal camera takes about `lag` = 10 ms to respond, so a moving picture
    trails off exponentially along the direction of flight (the picture's rows).
    """
    k = np.exp(-0.5 * (np.arange(-3, 4) / 0.8) ** 2)
    k /= k.sum()
    for axis in (0, 1):
        kelvin = np.apply_along_axis(lambda row: np.convolve(np.pad(row, 3, "edge"), k, "valid"),
                                     axis, kelvin)
    length = speed * lag / distance * WIDTH / 2 / math.tan(HFOV / 2)      # pixels
    if length > 0.05:
        n = int(5 * length) + 2
        edges = np.exp(-np.arange(n + 1) / length)
        tail = (edges[:-1] - edges[1:]) / (1 - edges[-1])
        kelvin = np.apply_along_axis(
            lambda row: np.convolve(np.pad(row, (n - 1, 0), "edge"), tail, "valid"), 1, kelvin)
    return kelvin + rng.normal(0, netd, kelvin.shape)


def read_bearing(kelvin, distance):
    """Hottest small spot within reach of where the roller should be, above the belt.

    Sideways the window stops halfway to the next roller; taking the next one's heat would
    blame the wrong roller.
    """
    focal = WIDTH / 2 / math.tan(HFOV / 2)
    wide, high = int(0.48 * SPACING / distance * focal), int(1.0 / distance * focal)
    cy, cx = HEIGHT // 2, WIDTH // 2
    patch = kelvin[max(0, cy - high):cy + high + 1, max(0, cx - wide):cx + wide + 1]
    spot = (patch[:-1, :-1] + patch[1:, :-1] + patch[:-1, 1:] + patch[1:, 1:]) / 4
    return float(spot.max() - BELT_K)


def main():
    from gz.msgs10.boolean_pb2 import Boolean
    from gz.msgs10.image_pb2 import Image
    from gz.msgs10.pose_pb2 import Pose
    from gz.transport13 import Node
    from simulation.cockpit.server import start_gazebo, stop_gazebo

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--distances", type=float, nargs="+", default=[2.5, 4.0, 6.0, 8.0])
    ap.add_argument("--rollers", type=int, default=40)
    ap.add_argument("--aim-error", type=float, default=0.3, help="metres, one standard deviation")
    ap.add_argument("--sensor-noise", type=float, default=0.05, help="degrees per pixel")
    ap.add_argument("--speeds", type=float, nargs="+", default=[0.0, 6.0], help="m/s")
    ap.add_argument("--save", action="store_true", help="write conveyor/measured_views.json")
    ap.add_argument("--picture", help="save one picture per distance in this folder")
    args = ap.parse_args()
    rng = np.random.default_rng(5)
    true = np.round(np.concatenate([rng.uniform(0, 10, args.rollers // 2),
                                    rng.uniform(10, 60, args.rollers - args.rollers // 2)]), 1)
    rng.shuffle(true)
    cond, frame = threading.Condition(), {}

    def on_image(m):
        with cond:
            frame.update(t=m.header.stamp.sec + m.header.stamp.nsec / 1e9, m=m)
            cond.notify_all()
    gazebo, node = start_gazebo(world(true), f"thermal_{os.getpid()}"), Node()
    node.subscribe(Image, "/thermal", on_image)
    rows = []
    try:
        with cond:
            if not cond.wait_for(lambda: frame, 60):
                sys.exit("No thermal pictures arrived. Details: ~/sim/")
        for distance in args.distances:
            for i, hot in enumerate(true):
                aim = rng.normal(0, args.aim_error, 2)          # the drone is never quite there
                x, y, z, down = camera_pose(i * SPACING + aim[0], distance)
                m = Pose()
                m.name = "camera"
                m.position.x, m.position.y, m.position.z = x, y, z + aim[1]
                a, b = math.pi / 4, down / 2                    # yaw 90 degrees, then pitch down
                m.orientation.w, m.orientation.x = math.cos(a) * math.cos(b), -math.sin(a) * math.sin(b)
                m.orientation.y, m.orientation.z = math.cos(a) * math.sin(b), math.sin(a) * math.cos(b)
                node.request("/world/belt/set_pose", m, Pose, Boolean, 1000)
                with cond:
                    moved = frame["t"]
                    cond.wait_for(lambda: frame["t"] >= moved + 0.25, 10)
                    msg = frame["m"]
                kelvin = (np.frombuffer(msg.data, np.uint16).reshape(msg.height, msg.width)
                          * RESOLUTION)
                for speed in args.speeds:
                    seen = through_the_lens(kelvin, distance, speed, rng, args.sensor_noise)
                    rows.append(((distance, speed), float(hot), read_bearing(seen, distance)))
                if args.picture and i == int(true.argmax()):
                    import cv2
                    grey = np.clip((kelvin - 290) / 60 * 255, 0, 255).astype(np.uint8)
                    cv2.imwrite(str(Path(args.picture) / f"thermal_{distance:g}m.png"),
                                cv2.applyColorMap(grey, cv2.COLORMAP_INFERNO))
    finally:
        stop_gazebo(gazebo)
    result = {}
    for distance, speed in itertools.product(args.distances, args.speeds):
        t, r = np.array([v[1:] for v in rows if v[0] == (distance, speed)]).T
        slope, offset = np.polyfit(t, r, 1)
        left = np.abs(r - slope * t - offset)
        result[f"{distance:g} m at {speed:g} m/s"] = row = {
            "blur": round(float(slope), 3), "offset": round(float(offset), 2),
            "noise": round(float(1.48 * np.median(left)), 2),
            "wrong_roller_or_missed": round(float((left > 5).mean()), 3)}
        print(f"{distance:g} m at {speed:g} m/s", row, flush=True)
    if args.save:
        (Path(__file__).parent / "measured_views.json").write_text(json.dumps({
            "camera": f"{WIDTH}x{HEIGHT}, {HFOV} rad, Gazebo thermal", "aim_error_m": args.aim_error,
            "sensor_noise": args.sensor_noise, "rollers": args.rollers, "views": result}, indent=1) + "\n")


if __name__ == "__main__":
    main()
