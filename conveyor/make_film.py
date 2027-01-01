"""Edit a flight recorded with `fly.py --film` into docs/media/conveyor.mp4 and .gif.

    python3 conveyor/make_film.py ~/belt --out docs/media

Every picture and number comes from the recording; the playing speed is always on screen and the
closing numbers are read from score.json.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image, ImageDraw

from conveyor.policies import REPORT_AT
from simulation.demo.make_film import (
    BAD, DIM, GO, H, INK, LINE, OK, OUT_FPS, PANEL, W, F, Film, card, wrap)

TRAVEL, FIRST_LOOKS, LOOKS, TAKEOFF = 14.0, 4.0, 7.0, 5.0       # playing speeds
STRIP = (40, 872, 1880, 966)                                    # one bar per roller


def schedule(states):
    """(time in the recording, speed) for each frame: travel fast, decisions slower."""
    times = np.array([s["t"] for s in states])
    t, speed, out = 0.0, TAKEOFF, []
    while t < times[-1]:
        s = states[int(np.searchsorted(times, t + 1e-6)) - 1]
        busy = s["phase"] in ("RETURN", "LOOK")
        want = ((FIRST_LOOKS if len(s["looked"]) < 2 else LOOKS) if busy
                else TAKEOFF if t < 8 or s["phase"] == "LAND" else TRAVEL)
        speed += (want - speed) * (0.4 if want < speed else 0.08)
        out.append((t, speed))
        t += speed / OUT_FPS
    return out


def draw_strip(draw, s):
    """How likely each roller is to be failing, in the order they stand."""
    x0, y0, x1, y1 = STRIP
    n = len(s["belief"])
    step = (x1 - x0) / n
    draw.text((x0, y0 - 40), "How likely is each roller to be failing?", font=F["t"], fill=INK, anchor="lm")
    draw.rectangle((x0, y0 - 14, x1, y1), fill=(12, 17, 22))
    bar = y1 - (y1 - y0) * REPORT_AT
    for i, p in enumerate(s["belief"]):
        a, known = x0 + i * step, i in s["read"]
        colour = (52, 64, 76) if not known else BAD if p > REPORT_AT else GO if p > 0.08 else OK
        height = max(4, (y1 - y0) * p) if known else 4
        draw.rectangle((a + 3, y1 - height, a + step - 3, y1), fill=colour)
        if i == s["focus"]:
            draw.rectangle((a - 1, y0 - 14, a + step, y1 + 2), outline=INK, width=3)
        if i % 5 == 4:
            draw.text((a + step / 2, y1 + 15), str(i + 1), font=F["xs"], fill=DIM, anchor="mm")
    draw.line((x0, bar, x1, bar), fill=DIM, width=1)
    draw.text((x1, y0 - 40), "above the line: reported as failing", font=F["xs"], fill=DIM, anchor="rm")
    place = x0 + min(max((s["pos"][0] - 8.0) / 1.5 + 0.5, -0.5), n + 0.5) * step
    draw.polygon([(place, y0 - 10), (place - 9, y0 - 25), (place + 9, y0 - 25)], fill=INK)


PHASES = {"CLIMB": "Taking off", "START": "Matching the map with what it sees",
          "OUT": "First pass, near side", "CROSS": "Crossing the belt", "BACK": "Second pass, far side",
          "RETURN": "Returning to a doubtful roller", "LOOK": "Closer look", "HOME": "Flying home",
          "LAND": "Landing"}


def frame_at(chase, thermal, s, speed):
    """Outside view on the left, thermal view and numbers on the right, beliefs below."""
    image = Image.new("RGB", (W, H), PANEL)
    image.paste(Image.fromarray(cv2.resize(chase, (1280, 720), interpolation=cv2.INTER_AREA)), (0, 72))
    image.paste(Image.fromarray(cv2.resize(thermal, (640, 512), interpolation=cv2.INTER_AREA)), (1280, 72))
    draw = ImageDraw.Draw(image)
    draw.text((28, 36), "Autonomous conveyor inspection", font=F["h"], fill=INK, anchor="lm")
    draw.text((1892, 36), "PX4 flight software  ·  Gazebo simulator", font=F["s"], fill=DIM, anchor="rm")
    draw.rounded_rectangle((24, 92, 138, 134), 8, fill=(0, 0, 0))
    draw.text((81, 113), f"{speed:.0f}x speed", font=F["xs"], fill=INK, anchor="mm")
    draw.rectangle((1280, 548, 1920, 584), fill=(0, 0, 0))
    draw.text((1296, 566), "Thermal camera (simulated). Boxes: rollers being read", font=F["xs"], fill=INK, anchor="lm")
    draw.text((1300, 616), PHASES.get(s["phase"], s["phase"]), font=F["h"], fill=GO, anchor="lm")
    for k, (name, value) in enumerate([
            ("Battery", f"{s['battery']:.0f}%"), ("Speed", f"{s['speed']:.1f} m/s"), ("Wind", "3 m/s, gusts"),
            ("Closer looks", f"{len(s['looked'])}"), ("Time for looks", f"{min(s['used'], s['slot']):.0f}/{s['slot']:.0f} s"),
            ("Normal warmth", f"+{s['normal'][0]:.0f}°" if s["phase"] not in ("CLIMB", "START", "OUT") else "learning")]):
        x, y = 1300 + 208 * (k % 3), 660 + 66 * (k // 3)
        draw.text((x, y), name, font=F["xs"], fill=DIM, anchor="lm")
        draw.text((x, y + 27), value, font=F["t"], fill=INK, anchor="lm")
    draw_strip(draw, s)
    if s["events"]:
        e = s["events"][-1]
        label = {"finding": "REPORT", "decision": "DECISION"}.get(e["kind"], "INFO")
        draw.text((40, 1030), label, font=F["xs"], fill=GO if label != "INFO" else DIM, anchor="lm")
        lines = wrap(draw, e["text"], F["t"], 1660)
        draw.text((160, 1030), lines[0] + (" …" if len(lines) > 1 else ""), font=F["t"], fill=INK, anchor="lm")
    draw.line((40, 1000, 1880, 1000), fill=LINE)
    return image


def result_card(background, score, rollers_wind):
    one, both = score["one_pass"], score["two_passes"]
    def alarms(k):
        return f"{k} false alarm" + ("" if k == 1 else "s")
    return card(background, "Result of this flight", [
        (f"{score['found']} of {score['failing']}", f"failing rollers found, {alarms(score['false_alarms'])}, "
         f"among {score['rollers']} rollers"),
        ("", f"One plain pass: {one['found']} of {score['failing']}, {alarms(one['false_alarms'])}.  "
         f"Both sides, no closer looks: {both['found']} of {score['failing']}, {alarms(both['false_alarms'])}"),
        (f"{score['clear_of_hull_m']:.1f} m", "closest it came to the conveyor"),
        (f"{score['seconds'] / 60:.0f} min", f"in the air in {score['wind']:.0f} m/s wind, no human input")],
        rollers_wind)


def encoder(path):
    return subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
         "-r", str(OUT_FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "28",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)


def make_gif(film, spans, out):
    cut = "".join(f"[0:v]trim={a}:{b},setpts=PTS-STARTPTS[p{i}];" for i, (a, b) in enumerate(spans))
    joined = "".join(f"[p{i}]" for i in range(len(spans)))
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(film), "-filter_complex",
         f"{cut}{joined}concat=n={len(spans)}:v=1,fps=8,scale=800:-1:flags=lanczos,split[a][b];"
         "[a]palettegen=max_colors=96:stats_mode=diff[c];[b][c]paletteuse=dither=bayer:bayer_scale=4",
         str(out)], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("flight", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/media"))
    ap.add_argument("--still", type=float, nargs="+", help="only write single frames, at these film seconds")
    args = ap.parse_args()
    states = [json.loads(x) for x in (args.flight / "status.jsonl").read_text().splitlines()]
    score = json.loads((args.flight / "score.json").read_text())
    chase, thermal = Film(args.flight / "chase.mp4"), Film(args.flight / "thermal.mp4")
    times, plan = np.array([s["t"] for s in states]), schedule(states)
    first = [(t, v) for t, v in plan if t >= 0]
    title = card(chase.get(3.0), "A drone that looks where it is unsure", [
        ("", "Worn rollers in a conveyor run hot. But sunlight on a shiny roller also looks hot,"),
        ("", "and how warm a healthy roller runs differs from site to site."),
        ("", "The drone learns what is normal here, keeps a belief about every roller,"),
        ("", "and goes back only where another look could change its report.")],
        "Simulated flight on real autopilot software. Temperatures and glare are simulated too.")
    foot = "github.com/mac146/autonomous-inspection-drone"
    wanted = None if args.still is None else {round(s * OUT_FPS) for s in args.still}
    args.out.mkdir(parents=True, exist_ok=True)
    pipe = encoder(args.out / "conveyor.mp4") if wanted is None else None
    if pipe:
        pipe.stdin.write(np.asarray(title).tobytes() * 1)
        for _ in range(5 * OUT_FPS - 1):
            pipe.stdin.write(np.asarray(title).tobytes())
    else:
        title.save(args.out / "still_title.jpg")
    image, looks = title, []
    for k, (t, speed) in enumerate(first):
        if wanted is not None and k not in wanted and k != len(first) - 1:
            continue
        s = states[max(0, int(np.searchsorted(times, t + 1e-6)) - 1)]
        image = frame_at(chase.get(t), thermal.get(t), s, speed)
        if s["phase"] in ("RETURN", "LOOK"):
            looks.append(5 + k / OUT_FPS)
        if pipe:
            pipe.stdin.write(np.asarray(image).tobytes())
        else:
            image.save(args.out / f"still_{k}.jpg")
    end = result_card(np.asarray(image), score, foot)
    if pipe is None:
        end.save(args.out / "still_end.jpg")
        return print("film would last", 11 + len(first) // OUT_FPS, "s")
    for _ in range(6 * OUT_FPS):
        pipe.stdin.write(np.asarray(end).tobytes())
    pipe.stdin.close()
    pipe.wait()
    length = 11 + len(first) / OUT_FPS
    spans = [(6, 9)] + ([(looks[0] - 1, looks[0] + 7)] if looks else []) + [(length - 4, length - 1)]
    make_gif(args.out / "conveyor.mp4", spans, args.out / "conveyor.gif")
    print("film:", round(length), "s")


if __name__ == "__main__":
    main()
