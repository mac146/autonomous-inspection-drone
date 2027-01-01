"""Edit a recorded flight into the demo film and the README clip.

    python3 simulation/demo/make_film.py ~/demo --out docs/media

Every picture comes from the recording. Travel is sped up, findings are shown slower, and the
speed is always printed on screen. The closing numbers are read from score.json.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, OUT_FPS, IN_FPS = 1920, 1080, 30, 15
FAST, SLOW = 16.0, 2.0
HOLD_S = 6.0                     # seconds of flight that a finding stays on screen
INK, DIM, LINE, PANEL = (238, 243, 247), (159, 176, 191), (46, 59, 71), (20, 28, 36)
GO, BAD, OK = (255, 178, 36), (255, 107, 94), (86, 208, 138)
FONTS = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"


def font(size, bold=False):
    return ImageFont.truetype(FONTS.format("-Bold" if bold else ""), size)


F = {k: font(*v) for k, v in {"title": (62, True), "big": (40, True), "h": (27, True), "t": (23,),
                              "s": (19,), "xs": (16,)}.items()}


def wrap(draw, text, face, width):
    lines, line = [], ""
    for word in text.split():
        longer = f"{line} {word}".strip()
        if draw.textlength(longer, font=face) > width and line:
            lines.append(line)
            line = word
        else:
            line = longer
    return lines + [line]


class Film:
    """Sequential reader of an mp4 that can only move forward."""

    def __init__(self, path):
        self.cap, self.at, self.frame = cv2.VideoCapture(str(path)), -1, None

    def get(self, t):
        want = int(t * IN_FPS)
        while self.at < want:
            ok = self.cap.grab()
            if not ok:
                break
            self.at += 1
            if self.at >= want:
                self.frame = cv2.cvtColor(self.cap.retrieve()[1], cv2.COLOR_BGR2RGB)
        return self.frame


def schedule(states):
    """Times of the recording to show, one per film frame, and the speed at each."""
    moments = []
    seen = set()
    for s in states:
        for e in s["events"]:
            if e["id"] not in seen:
                seen.add(e["id"])
                if e["kind"] in ("finding", "decision") or "not confirmed" in e["text"]:
                    moments.append(s["t"])
    end, t, out = states[-1]["t"], 0.0, []
    speed = FAST
    shown = 0                    # the first close looks are shown in full, later ones faster
    while t < end:
        near = any(-1.0 < t - m < 5.0 for m in moments)
        shown = sum(m < t for m in moments)
        want = (SLOW if shown < 5 else 5.0) if near else (4.0 if t < 12 else FAST)
        speed += (want - speed) * (0.5 if want < speed else 0.08)
        out.append((t, speed))
        t += speed / OUT_FPS
    return out


def draw_map(draw, s, trail, box):
    x0, y0, x1, y1 = box
    draw.rounded_rectangle(box, 12, fill=(12, 17, 22), outline=LINE)
    far = max(t["x"] for t in s["turbines"]) + 14
    wide = max(abs(t["y"]) for t in s["turbines"]) + 12
    k = min((x1 - x0) / (2 * wide), (y1 - y0 - 20) / (far + 12))

    def px(x, y):
        return (x0 + x1) / 2 - y * k, y1 - 22 - x * k
    if len(trail) > 1:
        draw.line([px(*p) for p in trail], fill=(92, 120, 145), width=2)
    a, b = px(0, 0)
    draw.rectangle((a - 7, b - 7, a + 7, b + 7), fill=DIM)
    for t in s["turbines"]:
        a, b = px(t["x"], t["y"])
        colour = GO if t["id"] == s["target"] else BAD if t["found"] else INK
        draw.ellipse((a - 8, b - 8, a + 8, b + 8), fill=colour)
        draw.text((a, b - 24), t["id"] + ("!" if t["priority"] == "high" else ""), font=F["s"],
                  fill=INK, anchor="mm")
    a, b = px(*s["pos"][:2])
    c, d = math.cos(-s["yaw"] - math.pi / 2), math.sin(-s["yaw"] - math.pi / 2)
    draw.polygon([(a + 15 * c, b + 15 * d), (a - 9 * c - 8 * d, b - 9 * d + 8 * c),
                  (a - 9 * c + 8 * d, b - 9 * d - 8 * c)], fill=GO, outline=(0, 0, 0))


def simple(text):
    """A log line in fewer words."""
    return (text.replace("investigate anomaly", "take a close look")
            .replace("continue inspection", "move on")
            .replace("skip low priority target (Saving energy for higher-priority targets.)",
                     "report it, save battery for priority turbines")
            .replace("skip low priority target (Not enough energy for a close look.)",
                     "report it, too little battery for a close look")
            .replace("(Likely defect and the energy budget allows it.)", "(battery allows it)"))


def frame_at(chase, zoom, s, speed, trail, found):
    """1480 px of outside view; a 440 px column with zoom photo, map and log."""
    image = Image.new("RGB", (W, H), PANEL)
    view = cv2.resize(chase, (1480, 832), interpolation=cv2.INTER_AREA)
    image.paste(Image.fromarray(view), (0, 84))
    draw = ImageDraw.Draw(image)
    draw.text((28, 42), "Autonomous wind-turbine inspection", font=F["h"], fill=INK, anchor="lm")
    draw.text((1452, 42), "PX4 flight software  ·  Gazebo simulator", font=F["s"], fill=DIM,
              anchor="rm")
    draw.rounded_rectangle((24, 104, 138, 146), 8, fill=(0, 0, 0))
    draw.text((81, 125), f"{speed:.0f}x speed", font=F["xs"], fill=INK, anchor="mm")

    image.paste(Image.fromarray(cv2.resize(zoom, (440, 440), interpolation=cv2.INTER_AREA)),
                (1480, 0))
    draw.rectangle((1480, 408, 1920, 440), fill=(0, 0, 0))
    draw.text((1494, 424), "Zoom camera: real damage photos on the blades", font=F["xs"], fill=INK,
              anchor="lm")
    draw_map(draw, s, trail, (1496, 456, 1904, 800))
    draw.text((1496, 826), f"Damage reported: {found}", font=F["h"], fill=GO, anchor="lm")
    wind = s["flight"].get("wind") or 0
    for k, (name, value) in enumerate([("Battery", f"{s['battery']:.0f}%"),
                                       ("Height", f"{s['pos'][2]:.0f} m"),
                                       ("Speed", f"{s['speed']:.1f} m/s"), ("Wind", f"{wind:.0f} m/s")]):
        x, y = 1496 + 208 * (k % 2), 874 + 62 * (k // 2)
        draw.text((x, y), name, font=F["xs"], fill=DIM, anchor="lm")
        draw.text((x, y + 27), value, font=F["h"], fill=INK, anchor="lm")
    draw.rectangle((1496, 1010, 1904, 1022), fill=(12, 17, 22))
    draw.rectangle((1496, 1010, 1496 + 408 * s["battery"] / 100, 1022),
                   fill=OK if s["battery"] > 30 else BAD)
    draw.text((1496, 1050), "No human input after takeoff", font=F["xs"], fill=DIM, anchor="lm")

    y = 936
    for e in reversed(s["events"][-3:]):
        colour = {"finding": GO, "warning": BAD, "decision": INK}.get(e["kind"], DIM)
        label = {"finding": "FOUND", "warning": "WARNING", "decision": "DECISION"}.get(e["kind"], "INFO")
        draw.text((28, y), label, font=F["xs"], fill=colour, anchor="lt")
        lines = wrap(draw, simple(e["text"]), F["t"], 1280)
        draw.text((150, y - 4), lines[0] + (" …" if len(lines) > 1 else ""), font=F["t"],
                  fill=INK if e is s["events"][-1] else DIM, anchor="lt")
        y += 46
    return image


def card(background, title, lines, foot=""):
    image = Image.fromarray(cv2.GaussianBlur(cv2.resize(background, (W, H)), (0, 0), 14))
    image = Image.blend(image, Image.new("RGB", (W, H), (10, 15, 20)), 0.72)
    draw = ImageDraw.Draw(image)
    draw.text((140, 250), title, font=F["title"], fill=INK, anchor="lm")
    y = 370
    for head, text in lines:
        if head:
            draw.text((140, y), head, font=F["big"], fill=GO, anchor="lm")
        draw.text((140 + (360 if head else 0), y), text, font=font(31), fill=INK, anchor="lm")
        y += 78
    draw.text((140, 1000), foot, font=F["s"], fill=DIM, anchor="lm")
    return image


def make_clip(folder, parts):
    """A GIF for the README from parts of the finished film: start-end in seconds."""
    spans = [tuple(map(float, p.split("-"))) for p in parts]
    cut = "".join(f"[0:v]trim={a}:{b},setpts=PTS-STARTPTS[p{i}];" for i, (a, b) in enumerate(spans))
    joined = "".join(f"[p{i}]" for i in range(len(spans)))
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-i", str(folder / "demo.mp4"), "-filter_complex",
         f"{cut}{joined}concat=n={len(spans)}:v=1,fps=10,scale=800:-1:flags=lanczos,split[a][b];"
         "[a]palettegen=max_colors=128:stats_mode=diff[c];[b][c]paletteuse=dither=bayer:bayer_scale=4",
         str(folder / "demo.gif")], check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("flight", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/media"))
    ap.add_argument("--clip", nargs="+", help="also make demo.gif from these parts, like 6-9 13-16")
    ap.add_argument("--clip-only", action="store_true", help="keep demo.mp4, only make the GIF")
    ap.add_argument("--still", type=float, help="only write one frame, at this second")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.clip_only:
        return make_clip(args.out, args.clip)
    states = [json.loads(x) for x in (args.flight / "status.jsonl").read_text().splitlines()]
    chase, zoom = Film(args.flight / "chase.mp4"), Film(args.flight / "zoom.mp4")
    times = [s["t"] for s in states]

    def state(t):
        return states[max(0, int(np.searchsorted(times, t + 1e-6)) - 1)]

    found_at, seen = [], set()
    for p in states:
        for e in p["events"]:
            if e["kind"] == "finding" and e["id"] not in seen:
                seen.add(e["id"])
                found_at.append(p["t"])
    # The photo that led to each finding: the last one before it with damage outlined.
    proof, again = {}, Film(args.flight / "zoom.mp4")
    for f in found_at:
        seen_at = [p["t"] for p in states if f - 15 < p["t"] <= f and p["sees"]]
        proof[f] = again.get(seen_at[-1] if seen_at else f)

    def zoom_view(t):
        """The live photo; for a few seconds after a finding, the photo that led to it."""
        live = zoom.get(t)
        at = max((f for f in found_at if f <= t < f + HOLD_S), default=None)
        return live if at is None else proof[at]

    def compose(t, speed):
        s = state(t)
        trail = [tuple(p["pos"][:2]) for p in states[:max(1, states.index(s) + 1)][::4]]
        found = len({e["id"] for p in (s,) for e in p["events"] if e["kind"] == "finding"})
        return frame_at(chase.get(t), zoom_view(t), s, speed, trail, found)
    if args.still is not None:
        compose(args.still, 4).save(args.out / "still.png")
        return
    result = json.loads((args.flight / "score.json").read_text())
    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
         f"{W}x{H}", "-r", str(OUT_FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "27",
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.out / "demo.mp4")],
        stdin=subprocess.PIPE)

    def hold(image, seconds):
        for _ in range(int(seconds * OUT_FPS)):
            ffmpeg.stdin.write(np.asarray(image).tobytes())
    first = chase.get(0)
    hold(card(first, "A drone that decides for itself", [
        ("", "It finds each turbine by LiDAR, scans both sides of every blade,"),
        ("", "and decides what deserves a closer look before the battery runs out."),
        ("", "The damage is real: photos of cracked and burnt turbine blades,"),
        ("", "which the detector never saw in training.")],
        "Simulated flight. Damage photos: CC BY 4.0, doi 10.6084/m9.figshare.30210175"), 6)
    plan = schedule(states)
    last = None
    for t, speed in plan:
        last = compose(t, speed)
        ffmpeg.stdin.write(np.asarray(last).tobytes())
    minutes = states[-1]["t"] / 60
    hold(card(np.asarray(last), "Result of this flight", [
        (f"{result['found']} of {result['damage_on_site']}", "real damages found"),
        (str(len(result["false_findings"])), "false reports, with "
         f"{result['healthy_photos_on_site']} photos of healthy surface on the blades"),
        (f"{minutes:.0f} min", "in the air, one battery, no human input"),
        (f"{states[-1]['flight'].get('wind') or 0:.0f} m/s", "wind")],
        "github.com/mac146/autonomous-inspection-drone"), 7)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    if args.clip:
        make_clip(args.out, args.clip)
    print("film:", round(13 + len(plan) / OUT_FPS), "s")


if __name__ == "__main__":
    main()
