"""Cut two recorded flights into a short film: long takes, in order, with few words.

    python3 simulation/demo/make_short.py --turbines ~/demo/crane --belt ~/sim/conveyor_film \
        --out docs/media/short.mp4

Turbines: record_flight.py --site obstacles_photos --seed 205. Belt: conveyor/fly.py --scored 2 --film. Which seconds to show is chosen by hand,
in TAKES. The clock on screen is the flight's own, so a cut can be seen as a jump in time.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw

from simulation.demo.make_film import Film, font

W, H, FPS, SPEED = 1600, 900, 30, 2.0        # recorded at 15 a second: at 2x every picture is a new one
FADE = 21                                    # frames from one take to the next
CAPTION, SMALL, TITLE = font(40, True), font(23), font(54, True)
# The drone's own camera: file, where to show it (x, y, wide, high), part of its picture (rows), label
ZOOM = ("zoom.mp4", (1262, 562, 300, 300), slice(None), "what it sees")
HEAT = ("thermal.mp4", (992, 644, 560, 210), slice(250, 610), "what it sees: heat")

# flight, first second, last second, its own camera, [(from second, words)]
TAKES = [
    ("turbines", 4.0, 23.0, None, [(4.0, "Take-off. Nobody is flying it."),
                        (9.5, "These cranes are not on its map. It flies around them.")]),
    ("turbines", 57.0, 73.0, ZOOM, [(57.0, "It scans the blades with its zoom camera."), (67.8, "Damage found.")]),
    ("turbines", 137.4, 151.0, None, [(137.4, "On to the next turbine, between the cranes.")]),
    ("turbines", 224.0, 235.5, None, [(224.0, "Over the top of this one.")]),
    ("turbines", 506.0, 524.0, ZOOM, [(506.0, "It checks the backs of the blades too."),
                          (517.4, "Damage, and battery to spare: a closer look.")]),
    ("turbines", 784.0, 797.0, None, [(790.4, "Battery is getting low. It decides to go home.")]),
    # Ends at touchdown: after it, the simulator's picture shows the drone sinking into the pad.
    ("turbines", 820.0, 835.8, None, [(828.0, "Home again, and landing by itself.")]),
    ("belt", 24.0, 43.0, HEAT, [(24.0, "Next job: a conveyor belt with 60 rollers."),
                               (33.0, "A roller that runs hot is about to fail.")]),
    ("belt", 111.0, 124.0, HEAT, [(111.8, "Not sure about this one, so it goes closer.")]),
    ("belt", 196.0, 206.0, None, [(199.2, "It reports two failing rollers. Both are right.")]),
]


def shade():
    """Darkens the bottom a little so that words can be read over any picture."""
    up = np.clip((np.arange(H) - H * 0.72) / (H * 0.28), 0, 1)
    return (1 - 0.6 * up)[:, None, None].astype(np.float32)


def words(draw, xy, text, fnt, strength=1.0, anchor="ls"):
    v = int(255 * strength)
    draw.text(xy, text, font=fnt, fill=(255, 255, 255, v), anchor=anchor)


def rounded(size, radius=18):
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius, fill=255)
    return mask


def takes(folders):
    """One list per take, of pictures and what to write on them."""
    dark, current = shade(), None
    for flight, first, last, inset, said in TAKES:
        if flight != current:
            current, folder = flight, folders[flight]
            states = [json.loads(x) for x in (folder / "status.jsonl").read_text().splitlines()]
            times = [s["t"] for s in states]
            chase = Film(folder / "chase.mp4")
        own = Film(folder / inset[0]) if inset else None
        out = []
        for k in range(int((last - first) / SPEED * FPS)):
            t = first + k * SPEED / FPS
            s = states[max(0, int(np.searchsorted(times, t + 1e-6)) - 1)]
            image = Image.fromarray((chase.get(t) * dark).astype(np.uint8))
            if inset:
                _, (x, y, wide, high), rows, _ = inset
                small = cv2.resize(own.get(t)[rows], (wide, high), interpolation=cv2.INTER_AREA)
                image.paste(Image.fromarray(small), (x, y), rounded((wide, high)))
            now = [c for c in said if c[0] <= t + 1e-6]
            left = (last - t) / SPEED - FADE / FPS        # seconds before the next take fades in
            strength = min(1.0, (t - now[-1][0]) / SPEED / 0.4, max(0.0, left / 0.3)) if now else 0.0
            out.append((np.asarray(image), dict(
                caption=now[-1][1] if now else "", strength=strength, inset=inset,
                line=f"{int(t) // 60:02d}:{int(t) % 60:02d}   battery {s['battery']:.0f}%"
                     f"   simulation, {SPEED:g}x speed")))
        yield out


def write(picture, caption, strength, inset, line):
    image = Image.fromarray(picture)
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    if inset:
        words(draw, (inset[1][0] + 4, inset[1][1] - 14), inset[3], SMALL, 0.9)
    words(draw, (48, H - 76), caption, CAPTION, strength)
    words(draw, (48, H - 36), line, SMALL, 0.85)
    image.paste(layer, (0, 0), layer)
    return np.asarray(image)


def film(folders, end_s=4.5):
    tail = []
    for shot in takes(folders):
        for k in range(FADE if tail else 0):
            a = (k + 1) / (FADE + 1)
            shot[k] = cv2.addWeighted(tail[k][0], 1 - a, shot[k][0], a, 0), shot[k][1]
        yield from (write(p, **text) for p, text in shot[:-FADE])
        tail = shot[-FADE:]
    tail = [write(p, **{**text, "strength": 1.0}) for p, text in tail]
    last = tail[-1]                                       # the landed drone, slowly covered by the name
    card = Image.fromarray((cv2.GaussianBlur(last, (0, 0), 14) * 0.38).astype(np.uint8))
    draw = ImageDraw.Draw(card)
    words(draw, (W / 2, 390), "A drone that inspects by itself", TITLE, anchor="mm")
    words(draw, (W / 2, 470), "github.com/mac146/autonomous-inspection-drone", font(30), anchor="mm")
    words(draw, (W / 2, H - 76), "Built in simulation with PX4 and Gazebo", SMALL, anchor="mm")
    words(draw, (W / 2, H - 42), "Blade photos adapted from doi 10.6084/m9.figshare.30210175, CC BY 4.0",
          SMALL, anchor="mm")
    card = np.asarray(card)
    yield from tail
    for k in range(int(end_s * FPS)):
        a = min(1.0, k / FADE)
        yield cv2.addWeighted(last, 1 - a, card, a, 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--turbines", type=Path, required=True)
    ap.add_argument("--belt", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/media/short.mp4")
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pipe = subprocess.Popen(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "21",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out)], stdin=subprocess.PIPE)
    n = 0
    for n, image in enumerate(film({"turbines": args.turbines.expanduser(), "belt": args.belt.expanduser()}), 1):
        pipe.stdin.write(image.tobytes())
    pipe.stdin.close()
    if pipe.wait():
        sys.exit("ffmpeg failed")
    print("film:", round(n / FPS, 1), "s")


if __name__ == "__main__":
    main()
