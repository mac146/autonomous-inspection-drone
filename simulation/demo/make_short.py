"""Cut recorded flights into one short upright film (4:5) that shows the whole project.

    python3 simulation/demo/make_short.py --crane ~/demo/crane --blades ~/demo/c --walk ~/demo/walk \\
        --out docs/media/short.mp4

Every picture comes from a recording, the playing speed is on screen, and results are read from the
recordings' score files. `--crane`: record_flight.py --site obstacles_photos. `--walk`: phone.simulate
followed by phone.track. Which seconds to show is chosen by hand, in SHOTS.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw

from phone.track import read_truth
from simulation.cockpit.layout import SITES
from simulation.demo.make_film import BAD, DIM, GO, INK, LINE, OK, OUT_FPS, PANEL, Film, font, wrap

W, H = 1080, 1350
VIEW = (0, 250, 1080, 858)                   # the outside view, 16:9
LOW = (40, 890, 1040, 1270)                  # the panel under it
HEAD, TEXT, SMALL, TINY = font(56, True), font(31), font(25), font(21)
BLIND = (120, 190, 255)
# Layout 205 on the ideal drone, without avoidance: it hit this crane in 4 of 4 tries, 5 to 6 s after the start.
BLIND_PATH = json.loads((ROOT / "recorded_results/crane_without_avoidance.json").read_text())["path"]
CREDIT = "Blade photos adapted from doi 10.6084/m9.figshare.30210175, CC BY 4.0"

# (recording, first second, last second, speed, headline, panel)
SHOTS = [
    ("crane", 225.0, 231.0, 1.5, "This crane is not on its map.", "map"),
    ("crane", 6.5, 18.5, 1.5, "It sees cranes and flies around them.", "dodge"),
    ("blades", 52.0, 65.0, 2.0, "It finds damage by itself.", "zoom"),
    ("blades", 434.0, 448.0, 2.0, "It decides what is worth the battery.", "decision"),
]


def page(headline, speed=None, note="", foot="Simulation: PX4 flight software, Gazebo"):
    image = Image.new("RGB", (W, H), PANEL)
    draw = ImageDraw.Draw(image)
    lines = wrap(draw, headline, HEAD, W - 100)
    for k, line in enumerate(lines):
        draw.text((50, 125 + (k - (len(lines) - 1) / 2) * 68), line, font=HEAD, fill=INK, anchor="lm")
    draw.text((50, 1312), foot + (f"  ·  {speed:g}x speed" if speed else ""), font=TINY, fill=DIM,
              anchor="lm")
    if note:
        draw.text((50, 225), note, font=TINY, fill=DIM, anchor="lm")
    return image, draw


def draw_map(image, box, states, now, site, blind=None):
    """From above, turned so that the flight goes up the page. Obstacles are the truth.

    blind: the path of the same drone with avoidance switched off, which ends at a crane; zooms in on it.
    """
    page_image, image = image, image.copy()               # cranes may reach past the panel: cut them off
    draw = ImageDraw.Draw(image)
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, 14, fill=(12, 17, 22), outline=LINE)
    near = [t for t in site.turbines if t.x < 30]
    low, high = min(t.y for t in near) - 8, max(t.y for t in near) + 8
    deep = 32
    if blind:
        low, high, deep = -3, 30, 17
    k = min((x1 - x0 - 330) / (high - low), (y1 - y0 - 40) / deep)

    def px(x, y):
        return x0 + 20 + (high - y) * k, y1 - 28 - x * k
    for o in site.obstacles:
        for shape, (x, y, _), size, yaw, _ in o.solids:
            if shape == "box":
                c, s = math.cos(yaw), math.sin(yaw)
                draw.polygon([px(x + a * c - b * s, y + a * s + b * c) for a, b in (
                    (size[0] / 2, size[1] / 2), (-size[0] / 2, size[1] / 2),
                    (-size[0] / 2, -size[1] / 2), (size[0] / 2, -size[1] / 2))], fill=BAD)
            else:
                a, b = px(x, y)
                r = max(4, size[0] * k)
                draw.ellipse((a - r, b - r, a + r, b + r), fill=BAD)
    for t in near:
        a, b = px(t.x, t.y)
        draw.ellipse((a - 9, b - 9, a + 9, b + 9), fill=INK)
    rows = [(GO, "its path"), (INK, "wind turbine"), (BAD, "not on its map")]
    if blind:
        draw.line([px(*p[:2]) for p in blind], fill=BLIND, width=4, joint="curve")
        a, b = px(*blind[-1][:2])
        for way in (-1, 1):
            draw.line((a - 13, b - 13 * way, a + 13, b + 13 * way), fill=BLIND, width=6)
        rows.append((BLIND, "without avoidance:"))
    trail = [px(*s["pos"][:2]) for s in states if now - 25 < s["t"] <= now]
    if len(trail) > 1:
        draw.line(trail, fill=GO, width=5, joint="curve")
    if trail:
        a, b = trail[-1]
        draw.ellipse((a - 10, b - 10, a + 10, b + 10), fill=GO, outline=(0, 0, 0), width=2)
    draw.rectangle((x1 - 312, y0 + 2, x1 - 2, y1 - 2), fill=(12, 17, 22))
    for i, (colour, text) in enumerate(rows):
        y = y0 + 60 + 50 * i
        draw.ellipse((x1 - 290, y - 9, x1 - 272, y + 9), fill=colour)
        draw.text((x1 - 255, y), text, font=SMALL, fill=INK, anchor="lm")
    if blind:
        draw.text((x1 - 255, y + 36), "hits the crane", font=SMALL, fill=INK, anchor="lm")
    page_image.paste(image.crop(box), box[:2])


def draw_zoom(image, draw, photo, s, decision, old):
    """old: ids of the log lines from before this shot, which are about something else."""
    x0, y0, x1, y1 = LOW
    side = y1 - y0
    image.paste(Image.fromarray(cv2.resize(photo, (side, side), interpolation=cv2.INTER_AREA)), (x0, y0))
    x, y = x0 + side + 40, y0 + 30
    draw.text((x, y), "Its zoom camera", font=SMALL, fill=DIM, anchor="lm")
    event = next((e for e in reversed(s["events"]) if e["kind"] == "decision" and e["id"] not in old), None)
    lines = ["Photos of real blade damage,", "never seen in training"]
    if decision and not event:
        lines = ["Looking for damage ..."]
    elif decision:
        close = "investigate" in event["text"]
        lines = (["Likely defect, and there is", "battery to spare:", "take a closer look"] if close
                 else ["Report it and move on:", "save battery for the", "important turbines"])
    for k, line in enumerate(lines):
        draw.text((x, y + 55 + 46 * k), line, font=TEXT, fill=INK, anchor="lm")
    draw.text((x, y1 - 78), f"Battery {s['battery']:.0f}%", font=TEXT, fill=INK, anchor="lm")
    draw.rounded_rectangle((x, y1 - 45, x1, y1 - 25), 6, fill=(12, 17, 22))
    draw.rounded_rectangle((x, y1 - 45, x + (x1 - x) * s["battery"] / 100, y1 - 25), 6,
                           fill=OK if s["battery"] > 30 else BAD)


class Flight:
    def __init__(self, folder):
        self.states = [json.loads(x) for x in (folder / "status.jsonl").read_text().splitlines()]
        self.times = [s["t"] for s in self.states]
        self.score = json.loads((folder / "score.json").read_text())
        self.folder = folder

    def open_films(self):
        folder = self.folder
        self.chase, self.zoom = Film(folder / "chase.mp4"), Film(folder / "zoom.mp4")

    def at(self, t):
        return self.states[max(0, int(np.searchsorted(self.times, t + 1e-6)) - 1)]


def flight_shot(flight, site, first, last, speed, headline, panel):
    old = {e["id"] for e in flight.at(first)["events"]}
    flight.open_films()                                    # a film only plays forwards
    for k in range(int((last - first) / speed * OUT_FPS)):
        t = first + k * speed / OUT_FPS
        s = flight.at(t)
        foot = "Simulation: PX4 flight software, Gazebo"
        image, draw = page(headline, speed, foot=foot + "; blue path: a simpler drone model" * (panel == "dodge"))
        image.paste(Image.fromarray(cv2.resize(flight.chase.get(t), (1080, 608),
                                               interpolation=cv2.INTER_AREA)), VIEW[:2])
        if panel in ("map", "dodge"):
            draw_map(image, LOW, flight.states, t, site, BLIND_PATH if panel == "dodge" else None)
        else:
            draw_zoom(image, draw, flight.zoom.get(t), s, panel == "decision", old)
        yield image


def walk_shot(folder, seconds):
    """The pretend phone's pictures, and the path worked out from them over the true one."""
    track = np.loadtxt(folder / "track.csv", delimiter=",", skiprows=1)
    solid = read_truth(folder, track, 0.0)                # at the same moments, turned to match
    truth = solid[:, :2]
    taken = np.loadtxt(folder / "frames.csv", delimiter=",", skiprows=1)[:, 1]
    low, high = truth.min(0) - 0.6, truth.max(0) + 0.6
    box = (480, 290, 1040, 1230)
    k = min((box[2] - box[0]) / (high - low)[0], (box[3] - box[1]) / (high - low)[1])
    middle = (low + high) / 2

    def px(p):
        return [((box[0] + box[2]) / 2 + (x - middle[0]) * k, (box[1] + box[3]) / 2 - (y - middle[1]) * k)
                for x, y in p]
    length = np.linalg.norm(np.diff(truth[::15], axis=0), axis=1).sum()
    frames = int(seconds * OUT_FPS)
    for n in range(frames):
        t = track[0, 0] + (track[-1, 0] - track[0, 0]) * min(1.0, n / (frames - 1.5 * OUT_FPS))
        image, draw = page("Where am I, without GPS?",
                           note="A standalone module, tested on simulated walks",
                           foot="Simulated phone walking round a room")
        picture = cv2.imread(str(folder / "frames" / f"{max(0, np.searchsorted(taken, t) - 1):06d}.jpg"))
        picture = cv2.cvtColor(picture, cv2.COLOR_BGR2RGB)
        high_px = int(400 * picture.shape[0] / picture.shape[1])
        image.paste(Image.fromarray(cv2.resize(picture, (400, high_px), interpolation=cv2.INTER_AREA)),
                    (50, 290))
        draw.text((50, 290 + high_px + 34), "All it gets: camera and", font=SMALL, fill=DIM, anchor="lm")
        draw.text((50, 290 + high_px + 68), "motion sensors", font=SMALL, fill=DIM, anchor="lm")
        draw.rounded_rectangle(box, 14, fill=(12, 17, 22), outline=LINE)
        draw.line(px(truth), fill=(92, 120, 145), width=9, joint="curve")
        done = track[track[:, 0] <= t]
        if len(done) > 1:
            draw.line(px(done[:, 1:3]), fill=GO, width=4, joint="curve")
            a, b = px(done[-1:, 1:3])[0]
            draw.ellipse((a - 10, b - 10, a + 10, b + 10), fill=GO)
        draw.text((box[0] + 24, box[1] + 30), "true path", font=SMALL, fill=(130, 160, 188), anchor="lm")
        draw.text((box[2] - 24, box[1] + 30), "worked out", font=SMALL, fill=GO, anchor="rm")
        if t >= track[-1, 0] - 1e-6:
            miss = np.linalg.norm(track[-1, 1:4] - solid[-1])      # height included
            draw.text(((box[0] + box[2]) / 2, box[3] - 40), f"{100 * miss:.0f} cm off after {length:.0f} m",
                      font=TEXT, fill=INK, anchor="mm")
        yield image


def end_card(rows, seconds):
    image, draw = page("Built and tested in simulation. Code on GitHub.")
    y = 320
    for number, text in rows:
        draw.text((50, y), number, font=HEAD, fill=GO, anchor="lm")
        for k, line in enumerate(wrap(draw, text, TEXT, W - 100)):
            draw.text((50, y + 62 + 42 * k), line, font=TEXT, fill=INK, anchor="lm")
        y += 225
    draw.text((50, 1235), "github.com/mac146/autonomous-inspection-drone", font=SMALL, fill=INK, anchor="lm")
    draw.text((50, 1272), CREDIT, font=TINY, fill=DIM, anchor="lm")
    for _ in range(int(seconds * OUT_FPS)):
        yield image


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name in ("crane", "blades", "walk"):
        ap.add_argument(f"--{name}", type=Path, help="leave out to skip its part (for drafts)")
    ap.add_argument("--seed", type=int, default=205, help="layout of the crane flight")
    ap.add_argument("--results", type=Path, default=ROOT / "recorded_results/short_film.json",
                    help="[[number, text], ...] for the last card")
    ap.add_argument("--out", type=Path, default=ROOT / "docs/media/short.mp4")
    ap.add_argument("--still", type=float, nargs="+", help="only write single frames, at these seconds")
    args = ap.parse_args()
    flights = {n: Flight(getattr(args, n)) for n in ("crane", "blades") if getattr(args, n)}
    sites = {"crane": SITES["obstacles_photos"](args.seed), "blades": None}

    def film():
        for source, *shot in SHOTS:
            if source in flights:
                yield from flight_shot(flights[source], sites[source], *shot)
        if args.walk:
            yield from walk_shot(args.walk, 9.0)
        yield from end_card(json.loads(args.results.read_text(encoding="utf-8")), 7.0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.still:
        wanted = {round(s * OUT_FPS) for s in args.still}
        for k, image in enumerate(film()):
            if k in wanted:
                image.save(args.out.with_name(f"still_{k}.jpg"))
        return print("film would last", round((k + 1) / OUT_FPS, 1), "s")
    pipe = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{W}x{H}", "-r", str(OUT_FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "22",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
    for k, image in enumerate(film()):
        pipe.stdin.write(np.asarray(image).tobytes())
    pipe.stdin.close()
    if pipe.wait():
        sys.exit("ffmpeg failed")
    print("film:", round((k + 1) / OUT_FPS, 1), "s")


if __name__ == "__main__":
    main()
