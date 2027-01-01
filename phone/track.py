"""Where did the phone go? Works it out from a recording, without GPS.

    python -m phone.track recordings/2027-01-02_10-30-00

Writes track.csv and report.html into the recording's folder. Runs in WSL, after building
cpp/odometry (see its README). x is the way the camera first looked, y is left, z is up.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import sys
from pathlib import Path

import numpy as np

from cpp.odometry.bindings import (ESTIMATOR, LOST, MOUNTS, STANDING, TRACKER, Odometry, Tracker,
                                   phone_config)

COLUMNS = ["seconds", "x", "y", "z", "heading_deg", "sd_x", "sd_y", "sd_z", "points", "standing"]
FEW_POINTS, DARK = 30, 35


def read_numbers(file, columns):
    """Rows of finite numbers, in time order. Anything unreadable is left out."""
    rows = []
    if file.exists():
        with open(file, newline="", errors="replace") as source:
            for row in csv.reader(source):
                try:
                    values = [float(v) for v in row]
                except ValueError:
                    continue
                if len(values) == columns and all(map(math.isfinite, values)):
                    rows.append(values)
    return np.array(rows).reshape(-1, columns)


def how_held(motion):
    """Which side of the phone was up, from where the accelerometer felt gravity at the start."""
    ax, ay = np.median(motion[motion[:, 0] < motion[0, 0] + 2, 1:3], axis=0)
    return "upright" if abs(ay) >= abs(ax) else "left" if ax > 0 else "right"


def track(folder, hold=None, focal=None):
    """Returns the track (rows of COLUMNS), the States behind them and a list of warnings."""
    folder, warnings = Path(folder), []
    motion = read_numbers(folder / "motion.csv", 7)
    pictures = read_numbers(folder / "frames.csv", 2)
    if len(motion) < 60 or len(pictures) < 10:
        raise ValueError(f"only {len(motion)} motion readings and {len(pictures)} pictures: "
                         "not a usable recording")
    # Batches travel separately and may be written in the wrong order, so sort by time.
    motion = motion[np.unique(motion[:, 0], return_index=True)[1]]
    pictures = pictures[np.unique(pictures[:, 1], return_index=True)[1]]
    hold = hold or how_held(motion)

    tracker, odometry = Tracker(), None
    rows, states, status = [], [], None
    counts, light, unreadable = [], [], 0
    for n, seconds in pictures:
        found = tracker.add(folder / "frames" / f"{int(n):06d}.jpg")
        if found is None:
            unreadable += 1
            continue
        if odometry is None:
            odometry = Odometry(phone_config(*tracker.size, hold, focal=focal))
            odometry.add_motion(motion)
        counts.append(len(found[0]))
        light.append(tracker.brightness)
        status, now = odometry.add_picture(seconds, *found)
        if status == LOST:
            break
        if now:
            states.append(now)
            r, sd = now.array("rotation").reshape(3, 3), np.sqrt(now.array("covariance")[[21, 28, 35]])
            look = -r[:, 2]                  # the back camera looks out of the back of the phone
            rows.append([seconds, *now.position, math.degrees(math.atan2(look[1], look[0])), *sd,
                         counts[-1], int(status == STANDING)])

    warnings += recording_warnings(motion, pictures, counts, light, unreadable)
    if odometry and (tracker.size[0] > tracker.size[1]) != (hold != "upright"):
        warnings.append(f"The pictures are {tracker.size[0]}x{tracker.size[1]}, which does not fit a phone "
                        f"held {hold}. Turn on automatic screen rotation, or set --hold.")
    if status == LOST:
        warnings.append("The estimate broke down and stops early.")
    if not states:
        warnings.append("No movement was found, so there is no track.")
    else:
        warnings += track_warnings(np.array(rows), states[-1])
    return np.array(rows).reshape(-1, len(COLUMNS)), states, warnings


def recording_warnings(motion, pictures, counts, light, unreadable):
    out = []
    gaps = np.diff(motion[:, 0])
    if np.median(gaps) > 1 / 40:
        out.append(f"Only {1 / np.median(gaps):.0f} motion readings a second; about 60 are needed.")
    if (gaps > 0.1).any():
        out.append(f"Motion readings are missing in {(gaps > 0.1).sum()} places, "
                   f"up to {gaps.max():.1f} s long.")
    holes = np.diff(pictures[:, 1])
    if (holes > 0.5).any():
        out.append(f"Pictures are missing in {(holes > 0.5).sum()} places, up to {holes.max():.1f} s long.")
    if unreadable:
        out.append(f"{unreadable} pictures could not be read.")
    if light and np.median(light) < DARK:
        out.append("Too dark: the pictures are nearly black. Turn on the lights.")
    few = np.mean(np.array(counts) < FEW_POINTS) if counts else 1
    if few > 0.05:
        out.append(f"Too few features: {100 * few:.0f}% of the pictures show almost nothing to hold on "
                   "to, such as a blank wall. Point the camera at things with corners and texture.")
    return out


def track_warnings(rows, state):
    out = []
    if not state.started_still:
        out.append("The phone was not held still at the start, so which way is down is only a guess. "
                   "Hold it still for 5 seconds first.")
    if not rows[-1, 9]:
        out.append("The phone was not held still at the end.")
    if state.rejected > 0.3 * (state.used + state.rejected):
        out.append("Many followed points did not fit: people walking past, or wrong camera settings.")
    if np.linalg.norm(rows[:, 5:8], axis=1).max() > 1:
        out.append("For part of the walk the estimate itself is unsure by more than 1 m.")
    return out


def measure(rows):
    """The numbers people ask for. The path is measured in half-second steps, without the bobbing."""
    at = np.arange(rows[0, 0], rows[-1, 0], 0.5)
    flat = np.column_stack([np.interp(at, rows[:, 0], rows[:, k]) for k in (1, 2)])
    distance = float(np.linalg.norm(np.diff(np.vstack([flat, rows[-1, 1:3]]), axis=0), axis=1).sum())
    gap = float(np.linalg.norm(rows[-1, 1:4] - rows[0, 1:4]))
    return dict(distance=distance, gap=gap, drift=100 * gap / max(distance, 0.1),
                sd=float(np.linalg.norm(rows[-1, 5:8])), seconds=rows[-1, 0] - rows[0, 0])


def read_truth(folder, rows, time_offset):
    """The true path, if this is a simulated recording, turned to start like the estimate."""
    truth = read_numbers(Path(folder) / "truth.csv", 13)
    if not len(truth):
        return None
    times = rows[:, 0] + time_offset
    path = np.column_stack([np.interp(times, truth[:, 0], truth[:, k]) for k in (1, 2, 3)])
    first = truth[np.searchsorted(truth[:, 0], times[0]).clip(0, len(truth) - 1), 4:].reshape(3, 3)
    look = -first[:, 2]                      # turn the truth until both first look the same way
    a = math.radians(rows[0, 4]) - math.atan2(look[1], look[0])
    spin = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    return (path - path[0]) @ spin.T + rows[0, 1:4]


# ---------------------------------------------------------------- the report

PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Track without GPS</title><style>
:root{--page:#f9f9f9;--card:#fff;--ink:#191919;--soft:#666;--grid:#e7e7e7;--est:#257de0;--true:#f47230}
@media(prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--soft:#9c9c9c;
--grid:#303030;--est:#338ced;--true:#e76624}}
body{margin:0;background:var(--page);color:var(--ink);font:16px/1.5 system-ui,sans-serif}
main{max-width:820px;margin:0 auto;padding:24px 16px;display:grid;gap:16px}h1{font-size:22px;margin:0}
p{margin:0}.soft{color:var(--soft)}.card{background:var(--card);border-radius:10px;padding:16px}
.row{display:flex;flex-wrap:wrap;gap:28px}.row b{display:block;font-size:28px;line-height:1.2}
ul{margin:8px 0 0;padding-left:20px}svg{width:100%;max-height:70vh;display:block}
text{fill:var(--soft);font-size:12px}table{border-collapse:collapse;width:100%;font-size:14px;
font-variant-numeric:tabular-nums}td,th{text-align:right;padding:4px 8px;border-bottom:1px solid var(--grid)}
.key{display:inline-block;width:18px;height:0;border-top:2px solid;vertical-align:middle;margin:0 6px 0 14px}
</style></head><body><main><h1>Track without GPS</h1>
<p class="soft">__NAME__, __SECONDS__ s, from the camera and motion sensors only.</p>
<div class="card row">__TILES__</div>__WARNINGS__
<div class="card"><p>Path from above<span class="key" style="color:var(--est)"></span>estimate__LEGEND__</p>
__MAP__<p id="tip" class="soft" aria-live="polite">Move over the path to read it.</p></div>
<details class="card"><summary>Every 5 seconds as a table</summary><table><tr><th>seconds</th><th>forward m</th>
<th>left m</th><th>up m</th><th>heading</th><th>own uncertainty m</th></tr>__TABLE__</table></details>
<p class="soft">Start to end only measures the error if the walk ended exactly where it began. The
uncertainty is the filter's own opinion of its position (one standard deviation). __NOTE__</p></main>
<script>
const pts=__POINTS__,svg=document.querySelector("svg"),dot=document.getElementById("dot");
svg.addEventListener("pointermove",e=>{const p=new DOMPoint(e.clientX,e.clientY)
.matrixTransform(svg.getScreenCTM().inverse());let best=pts[0],d=1/0;
for(const q of pts){const s=(q[0]-p.x)**2+(q[1]-p.y)**2;if(s<d){d=s;best=q}}
dot.setAttribute("cx",best[0]);dot.setAttribute("cy",best[1]);dot.style.display="";
document.getElementById("tip").textContent=best[2];});
</script></body></html>"""


def draw_map(rows, truth):
    """The path as SVG: forward is up, left is left. Returns it with the points for hovering."""
    paths = [rows[:, 1:3]] + ([truth[:, :2]] if truth is not None else [])
    everything = np.vstack(paths)
    low, high = everything.min(axis=0) - 0.7, everything.max(axis=0) + 0.7
    scale = 700 / max(high - low)
    place = lambda p: ((high[1] - p[1]) * scale, (high[0] - p[0]) * scale)      # noqa: E731
    line = lambda ps: " ".join("%.1f,%.1f" % place(p) for p in ps)              # noqa: E731
    width, height = (high[1] - low[1]) * scale, (high[0] - low[0]) * scale
    step = 1 if max(high - low) < 15 else 5 if max(high - low) < 80 else 20
    out = [f'<svg viewBox="0 0 {width:.0f} {height:.0f}" role="img" aria-label="Path from above">']
    for axis, end in ((0, width), (1, height)):
        for v in np.arange(math.ceil(low[axis] / step), high[axis] / step) * step:
            x, y = place((v, high[1]) if axis == 0 else (low[0], v))
            a, b = ((0, y), (end, y)) if axis == 0 else ((x, 0), (x, end))
            out.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="var(--grid)"/>' % (*a, *b))
    for path, colour in reversed(list(zip(paths, ("--est", "--true")))):
        out.append(f'<polyline points="{line(path)}" fill="none" stroke="var({colour})" stroke-width="2" '
                   'stroke-linejoin="round"/>')
    for name, p, dy in (("start", rows[0, 1:3], -10), ("end", rows[-1, 1:3], 20)):
        x, y = place(p)
        fill = "var(--card)" if name == "start" else "var(--est)"
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{fill}" stroke="var(--est)" '
                   f'stroke-width="2"/><text x="{x + 8:.1f}" y="{y + dy:.1f}">{name}</text>')
    out.append(f'<text x="6" y="{height - 6:.0f}">one square is {step} m</text>'
               '<circle id="dot" r="5" fill="var(--ink)" style="display:none"/></svg>')
    points = [[round(v, 1) for v in place(r[1:3])]
              + [f"{r[0] - rows[0, 0]:.1f} s: {r[1]:.2f} m forward, {r[2]:.2f} m left, {r[3]:.2f} m up"]
              for r in rows[::3]]
    return "".join(out), points


def write_report(folder, rows, warnings, truth=None):
    folder, numbers = Path(folder), measure(rows)
    tiles = [("walked", f"{numbers['distance']:.1f} m"), ("start to end", f"{numbers['gap']:.2f} m"),
             ("of the distance", f"{numbers['drift']:.1f} %"), ("own uncertainty", f"{numbers['sd']:.2f} m")]
    note = ""
    if truth is not None:
        off = np.linalg.norm(rows[:, 1:4] - truth, axis=1)
        tiles.append(("true error at the end", f"{off[-1]:.2f} m"))
        note = "This is a simulated recording, which is why the true path is known."
    map_svg, points = draw_map(rows, truth)
    table = rows[np.searchsorted(rows[:, 0], np.arange(rows[0, 0], rows[-1, 0], 5))]
    cells = "".join("<tr>" + "".join(f"<td>{v}</td>" for v in (
        f"{r[0] - rows[0, 0]:.0f}", f"{r[1]:.2f}", f"{r[2]:.2f}", f"{r[3]:.2f}", f"{r[4]:.0f}&deg;",
        f"{np.linalg.norm(r[5:8]):.2f}")) + "</tr>" for r in table)
    parts = dict(
        NAME=html.escape(folder.resolve().name), SECONDS=f"{numbers['seconds']:.0f}",
        TILES="".join(f"<div><b>{value}</b><span class='soft'>{name}</span></div>" for name, value in tiles),
        WARNINGS="" if not warnings else "<div class='card'><b>&#9888; Warnings</b><ul>"
                 + "".join(f"<li>{html.escape(w)}</li>" for w in warnings) + "</ul></div>",
        LEGEND="" if truth is None else '<span class="key" style="color:var(--true)"></span>truth',
        MAP=map_svg, TABLE=cells, NOTE=note, POINTS=json.dumps(points))
    page = PAGE
    for key, value in parts.items():
        page = page.replace(f"__{key}__", value)
    (folder / "report.html").write_text(page, encoding="utf-8")
    return numbers


def write_track(folder, rows):
    with open(Path(folder) / "track.csv", "w", newline="") as file:
        csv.writer(file).writerows([COLUMNS] + [[round(float(v), 4) for v in r] for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("recording", help="a folder in recordings/")
    ap.add_argument("--focal", type=float, help="focal length in pixels, if you know it")
    ap.add_argument("--hold", choices=MOUNTS, help="how the phone was held; normally worked out")
    args = ap.parse_args()
    if not ESTIMATOR.exists() or not TRACKER.exists():
        sys.exit("The C++ part is not built. In WSL, see cpp/odometry/README.md.")
    try:
        rows, states, warnings = track(args.recording, args.hold, args.focal)
    except ValueError as problem:
        sys.exit(str(problem))
    for warning in warnings:
        print("Warning:", warning)
    if not states:
        sys.exit(1)
    state = states[-1]
    write_track(args.recording, rows)
    truth = read_truth(args.recording, rows, state.time_offset)
    numbers = write_report(args.recording, rows, warnings, truth)
    print(f"Walked {numbers['distance']:.1f} m in {numbers['seconds']:.0f} s. Start to end: "
          f"{numbers['gap']:.2f} m, {numbers['drift']:.1f}% of the distance.")
    print(f"Focal length settled at {state.focal:.0f} pixels; clocks differ by "
          f"{1000 * state.time_offset:.0f} ms. Report: {Path(args.recording) / 'report.html'}")


if __name__ == "__main__":
    main()
