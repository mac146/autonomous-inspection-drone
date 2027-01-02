"""Fly the photos site on PX4 by itself and record every camera for the demo film.

    python3 simulation/demo/record_flight.py --out ~/demo        (about 15 minutes)

Writes chase.mp4, zoom.mp4, status.jsonl (what the cockpit said, with times) and score.json
(findings compared with the photos that really were on the blades; the drone never sees that).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from simulation.cockpit.ideal_sensors import gap_to_turbine
from simulation.cockpit.layout import SITES
from simulation.cockpit.site_obstacles import gap_to_obstacles

FPS = 15
URL = "http://127.0.0.1:{}"       # the port is filled in by main()


class Camera:
    """Keeps the newest picture of one video stream."""

    def __init__(self, name):
        self.jpeg = None
        threading.Thread(target=self._read, args=(name,), daemon=True).start()

    def _read(self, name):
        with urllib.request.urlopen(f"{URL}/video/{name}", timeout=30) as stream:
            while True:
                size = None
                while size is None:
                    line = stream.readline()
                    if not line:
                        return
                    if line.lower().startswith(b"content-length"):
                        size = int(line.split(b":")[1])
                stream.readline()
                self.jpeg = stream.read(size)


def film(path):
    return subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "image2pipe", "-c:v", "mjpeg", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "19", "-pix_fmt", "yuv420p",
         str(path)], stdin=subprocess.PIPE)


def status():
    return json.load(urllib.request.urlopen(f"{URL}/status", timeout=5))


def score(flight, site):
    """Compare the flight's findings with the photos that were on the blades."""
    marks = [(t.id, "ABC"[m.blade], m.side, m) for t in site.turbines for m in t.marks]
    hits, wrong = [], []
    for f in flight["findings"]:
        near = [m for tid, blade, side, m in marks
                if (tid, blade, side) == (f["target_id"], f.get("blade"), f.get("side"))
                and abs(m.along - f["radius_m"]) < 1.0]
        (hits if near and near[0].is_defect else wrong).append(
            {**{k: f.get(k) for k in ("target_id", "blade", "side", "radius_m")},
             "photo": near[0].photo if near else None})
    found = {h["photo"] for h in hits}
    damage = [(tid, b, s, m) for tid, b, s, m in marks if m.is_defect]
    return {"damage_on_site": len(damage), "found": len(found), "false_findings": wrong,
            "healthy_photos_on_site": len(marks) - len(damage), "hits": hits,
            "missed": [{"target_id": tid, "blade": b, "side": s, "radius_m": m.along,
                        "photo": m.photo} for tid, b, s, m in damage if m.photo not in found]}


def nearest_things(track, site):
    """How close it truly came to anything, from the true positions in the flight's track.csv."""
    rows = list(csv.DictReader(track.open(encoding="utf-8")))
    points = [[float(r[k]) for k in ("true_x", "true_y", "true_z")] for r in rows if r["true_x"]]
    path = [[a + (b - a) * k / 4 for a, b in zip(p, q)] for p, q in zip(points, points[1:])
            for k in range(4)]                   # recorded five times a second: fill the gaps
    return {"nearest_obstacle_m": round(min(gap_to_obstacles(site.obstacles, p) for p in path), 2),
            "nearest_turbine_m": round(min(gap_to_turbine(t, p) for p in path for t in site.turbines), 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path.home() / "demo")
    ap.add_argument("--wind", default="4")
    ap.add_argument("--site", choices=["photos", "obstacles_photos"], default="photos")
    ap.add_argument("--seed", type=int, default=0, help="another layout of damage; 0: the usual")
    ap.add_argument("--limit", type=float, default=2100, help="seconds")
    ap.add_argument("--port", type=int, default=8772, help="two flights need two ports")
    ap.add_argument("--cockpit", default="", help="more options for the cockpit, in one string")
    ap.add_argument("--no-film", action="store_true", help="only score the flight")
    args = ap.parse_args()
    global URL
    URL = URL.format(args.port)
    args.out.mkdir(parents=True, exist_ok=True)
    log = open(args.out / "cockpit.log", "w")
    cockpit = subprocess.Popen(
        ["bash", str(ROOT / "simulation/cockpit.sh"), "--site", args.site, "--flight", "px4",
         "--wind", args.wind, "--port", str(args.port), "--no-browser",
         "--seed", str(args.seed), *shlex.split(args.cockpit)],
        stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    films = {}
    try:
        for _ in range(180):
            time.sleep(0.5)
            try:
                if status()["ready"]:
                    break
            except OSError:
                if cockpit.poll() is not None:
                    sys.exit((args.out / "cockpit.log").read_text()[-2000:])
        else:
            sys.exit("The cockpit did not start in 90 s")
        cameras = {n: Camera(n) for n in ("chase", "zoom")}
        while not all(c.jpeg for c in cameras.values()):
            time.sleep(0.1)
        films = {n: film(args.out / f"{n}.mp4") for n in cameras if not args.no_film}
        request = urllib.request.Request(f"{URL}/command", b'{"name":"auto"}', {"X-Cockpit": "1"})
        start, frame, flown, landed_at = time.monotonic(), 0, False, None
        with open(args.out / "status.jsonl", "w") as out:
            while time.monotonic() - start < args.limit:
                if frame == 2 * FPS:
                    urllib.request.urlopen(request, timeout=5)
                for name, pipe in films.items():
                    pipe.stdin.write(cameras[name].jpeg)
                if frame % 3 == 0:
                    s = status()
                    s["t"] = frame / FPS
                    out.write(json.dumps(s) + "\n")
                    flown |= s["pos"][2] > 3
                    if flown and s["mode"] == "LANDED" and not s.get("changing_battery"):
                        landed_at = landed_at or frame
                        if frame - landed_at > 3 * FPS:
                            break
                frame += 1
                time.sleep(max(0.0, start + frame / FPS - time.monotonic()))
        print("recorded", round(frame / FPS), "s; real time", round(time.monotonic() - start), "s")
    finally:
        for pipe in films.values():
            pipe.stdin.close()
            pipe.wait(30)
        os.killpg(cockpit.pid, signal.SIGINT)
        try:
            cockpit.wait(25)
        except subprocess.TimeoutExpired:
            os.killpg(cockpit.pid, signal.SIGKILL)
    saved = (args.out / "cockpit.log").read_text().rsplit("Flight saved: ", 1)[1].splitlines()[0]
    flight = json.loads(Path(saved).with_name("flight.json").read_text(encoding="utf-8"))
    site = SITES[args.site](args.seed or None)
    result = {"landed": landed_at is not None, **score(flight, site)}
    if site.obstacles:
        result.update(nearest_things(Path(saved).with_name("track.csv"), site))
    (args.out / "score.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
