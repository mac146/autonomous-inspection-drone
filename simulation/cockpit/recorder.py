"""Saves every cockpit flight to flights/<date-time>/ and writes an inspection report.

    track.csv     where the drone was, five times a second
    flight.json   events, decisions, findings and which turbines were checked
    photos/       one photo per defect
    report.html   the same for a person; a single file that can be e-mailed

It runs in its own thread. The flight code only hands over copies and never waits for the
disk, so a slow or full disk costs the recording and not the flight. Files are written as
the flight goes on: closing the window loses at most the last few seconds.
"""
from __future__ import annotations

import base64
import csv
import json
import math
import queue
import re
import threading
import time
from datetime import datetime
from html import escape
from pathlib import Path

SAMPLE_S, REPORT_EVERY_S = 0.2, 10.0
SAME_PLACE_M = 1.5
SEVERITIES = ["Low", "Medium", "High"]
GROWN = 1.5                      # times longer: less than that can be the measurement
BIG_CM = 30
SERIOUS = {"crack", "lightning strike"}
COLUMNS = ["seconds", "mode", "x", "y", "z", "true_x", "true_y", "true_z",
           "battery_pct", "speed_mps", "wind_x", "wind_y"]


def same_place(a, b):
    """Whether two findings are the same defect, as far as their positions can tell."""
    if any(a.get(k) != b.get(k) for k in ("target_id", "blade", "side")):
        return False
    key = "radius_m" if None not in (a.get("radius_m"), b.get("radius_m")) else "height"
    return abs(float(a.get(key) or 0) - float(b.get(key) or 0)) < SAME_PLACE_M


def severity(finding, priority):
    """A provisional order for the expert, not a damage rating: it follows no official scale."""
    level = 1 + (priority == "high") - (priority == "low")
    if finding.get("confidence", 0) < 0.6:
        level -= 1
    if finding.get("damage_type") in SERIOUS or finding.get("size_cm", 0) >= BIG_CM:
        level += 1
    return SEVERITIES[min(2, max(0, level))]


def compare(now, before):
    """Mark each finding new or seen before; list earlier ones that did not show up."""
    old = before["findings"]
    marks = []
    for f in now["findings"]:
        same = next((o for o in old if same_place(f, o)), None)
        mark = "new" if same is None else "seen before"
        if same and f.get("size_cm") and same.get("size_cm"):
            if f["size_cm"] >= GROWN * same["size_cm"]:
                mark = f"GROWN from about {same['size_cm']} cm to {f['size_cm']} cm"
            else:
                mark = f"seen before, about the same size ({same['size_cm']} cm then)"
        marks.append(mark)
    gone = [dict(o, checked=o["target_id"] in now["checked"]) for o in old
            if not any(same_place(f, o) for f in now["findings"])]
    return marks, gone


def previous_flight(folder, site):
    """The latest earlier flight of the same site that inspected something."""
    for other in sorted((p for p in folder.parent.iterdir() if p.name < folder.name),
                        reverse=True):
        try:
            data = json.loads((other / "flight.json").read_text(encoding="utf-8"))
            if data["site"] == site and (data["checked"] or data["findings"]):
                return data
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


class Recorder:
    def __init__(self, folder, site, engine, snapshot):
        """`snapshot()` returns a plain dict, see Cockpit.snapshot in server.py."""
        self.root, self.site, self.engine, self.snapshot = Path(folder), site, engine, snapshot
        self.inbox = queue.Queue(maxsize=500)
        self.latest_report = None
        self.folder = self.data = self.before = self.track = None
        self.points, self.pending = [], []
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self._complained = False

    # --- called by the flight code: must return at once and never raise ---
    def event(self, kind, text, finding=None, jpeg=None):
        try:
            self.inbox.put_nowait((time.time(), kind, text, dict(finding) if finding else None,
                                   jpeg))
        except Exception:
            pass

    # --- the recorder's own thread ---
    def start(self):
        self.thread.start()
        return self

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(5)

    def _run(self):
        while not self.stop.wait(SAMPLE_S):
            self._safely(lambda: self.tick(self.snapshot(), time.time()))
        if self.data:
            self._safely(lambda: (self._drain(), self._finish(landed=False)))

    def _safely(self, action):
        try:
            action()
        except Exception as exc:
            if not self._complained:
                self._complained = True
                print(f"[warning] This flight is not fully recorded: {exc!r}", flush=True)

    def tick(self, snap, now):
        # The snapshot comes first: whatever it shows, its events are already in the inbox.
        # Landing for a fresh battery is part of the same inspection.
        flying = snap["mode"] != "LANDED" or bool(snap.get("changing_battery"))
        if flying and not self.data:
            self._begin(snap, now)
        self._drain()
        if not self.data:
            self.pending = [e for e in self.pending if now - e[0] < 1.0]
            return
        self._sample(snap, now, flying)
        if not flying:
            self._finish(landed=True)
        elif now - self.reported_at > REPORT_EVERY_S:
            self._save(now)

    def _begin(self, snap, now):
        name = datetime.fromtimestamp(now).strftime("%Y-%m-%d_%H-%M-%S")
        folder, n = self.root / name, 1
        while folder.exists():
            n += 1
            folder = self.root / f"{name}_{n}"
        (folder / "photos").mkdir(parents=True)
        self.folder, self.points, self.reported_at, self._complained = folder, [], now, False
        self.track = open(folder / "track.csv", "w", newline="", encoding="utf-8", buffering=1)
        csv.writer(self.track).writerow(COLUMNS)
        self.data = {"site": self.site, "engine": self.engine, "flown_by": snap["flown_by"],
                     "started": datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds"),
                     "start": now, "seconds": 0.0, "landed": False,
                     "turbines": snap["turbines"], "checked": [], "partly_checked": [],
                     "findings": [], "unconfirmed": [], "events": []}
        self.before = previous_flight(folder, self.site)

    def _drain(self):
        while True:
            try:
                self.pending.append(self.inbox.get_nowait())
            except queue.Empty:
                break
        if not self.data:
            return
        batch, self.pending = self.pending, []
        for at, kind, text, finding, jpeg in batch:
            self.data["events"].append(
                {"seconds": round(at - self.data["start"], 1), "kind": kind, "text": text})
            if kind == "finding" and finding:
                finding["seconds"] = round(at - self.data["start"], 1)
                self.data["findings"].append(finding)
                if jpeg:
                    name = f"photos/{len(self.data['findings'])}_{finding['target_id']}.jpg"
                    name = re.sub(r"[^\w./-]", "_", name)
                    (self.folder / name).write_bytes(jpeg)
                    finding["photo"] = name
        if batch:
            self._save(time.time(), report=any(e[1] == "finding" for e in batch))

    def _sample(self, snap, now, flying):
        d = self.data
        d["seconds"] = round(now - d["start"], 1)
        # Landing recharges the battery at once; keep the last value from the air.
        battery = snap["battery"] if flying or not self.points else self.points[-1][4]
        true = snap.get("true_pos") or ("", "", "")
        wind = snap.get("wind") or ("", "")
        csv.writer(self.track).writerow(
            [round(v, 2) if isinstance(v, float) else v for v in
             (d["seconds"], snap["mode"], *snap["pos"], *true, battery, snap["speed"], *wind)])
        self.points.append((d["seconds"], *snap["pos"], battery))
        auto = snap.get("auto")
        if auto:
            ids = [t["id"] for t in d["turbines"]]
            d["not_inspected"] = [list(n) for n in auto.get("not_inspected", ())]
            skipped = {n[0] for n in d["not_inspected"]}
            for name in ids[:auto["index"]]:
                if name not in d["checked"] and name not in skipped:
                    d["checked"].append(name)
            if auto["index"] < len(ids) and auto["looking"]:
                name = ids[auto["index"]]
                if name not in d["partly_checked"]:
                    d["partly_checked"].append(name)
            for spot in auto["judged"]:
                if not any(same_place(spot, u) for u in d["unconfirmed"]):
                    d["unconfirmed"].append(spot)
        # A spot the drone decided on is "unconfirmed" unless it became a finding there.
        d["unconfirmed"] = [u for u in d["unconfirmed"] if not any(
            same_place(u, f) for f in d["findings"])]

    def _save(self, now, report=True):
        _replace(self.folder / "flight.json", json.dumps(self.data, indent=1))
        if report:
            self.reported_at = now
            page = render(self.data, self.points, self.before, self.folder)
            _replace(self.folder / "report.html", page)
            self.latest_report = self.folder / "report.html"

    def _finish(self, landed):
        self.data["landed"] = landed
        try:
            self._save(time.time())
            print(f"[info] Flight saved: {self.folder / 'report.html'}", flush=True)
        finally:
            self.track.close()
            self.data = self.track = None


def _replace(path, text):
    """Write beside the file, then swap, so a crash never leaves half a file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# --- report ---

STYLE = """
body{font:16px/1.5 system-ui,Segoe UI,sans-serif;color:#1c2733;max-width:900px;margin:32px auto;
padding:0 20px;background:#fff} h1{font-size:27px;margin:0 0 4px} h2{font-size:19px;margin:34px 0 10px}
.dim{color:#566573} .note{background:#fff6df;border:1px solid #ecd28a;border-radius:8px;padding:10px 14px}
.defect{display:flex;gap:18px;border:1px solid #d5dce3;border-radius:10px;padding:14px;margin:12px 0;
break-inside:avoid} .defect img{width:330px;max-width:45%;border-radius:6px;align-self:flex-start}
.defect h3{margin:0 0 6px;font-size:17px} table{border-collapse:collapse;width:100%}
td,th{text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid #e3e8ed;vertical-align:top}
svg{width:100%;height:auto;border:1px solid #d5dce3;border-radius:10px} svg text{font-size:13px;fill:#566573}
@media(max-width:600px){.defect{flex-direction:column}.defect img{width:100%;max-width:100%}}
"""


def duration(seconds):
    m, s = divmod(int(round(seconds)), 60)
    return f"{m} min {s:02d} s" if m else f"{s} s"


def place(f):
    """Where the defect is, in words."""
    parts = [f"blade {f['blade']}" if f.get("blade") not in (None, "") else "",
             f"{f['side']} side" if f.get("side") else "",
             f"{f['radius_m']:g} m from the hub" if f.get("radius_m") is not None else "",
             f"{f['height']:g} m above the ground" if f.get("height") is not None else ""]
    return ", ".join(p for p in parts if p)


def _thin(points, limit=800):
    step = max(1, len(points) // limit)
    return points[::step] + ([points[-1]] if points else [])


def route_map(data, points):
    """Seen from above: start at the bottom, ahead is up."""
    spots = [(t["x"], t["y"]) for t in data["turbines"]] + [(0, 0)] + [(p[1], p[2]) for p in points]
    x0, x1 = min(s[0] for s in spots), max(s[0] for s in spots)
    y0, y1 = min(s[1] for s in spots), max(s[1] for s in spots)
    k = min(760 / max(1.0, y1 - y0), 420 / max(1.0, x1 - x0))
    width, height = 860, (x1 - x0) * k + 80
    left = (width - (y1 - y0) * k) / 2

    def px(x, y):
        return f"{left + (y1 - y) * k:.1f}", f"{height - 40 - (x - x0) * k:.1f}"
    found = {f["target_id"] for f in data["findings"]}
    out = [f'<svg viewBox="0 0 {width} {height:.0f}" role="img" aria-label="Map of the route">']
    if points:
        line = " ".join(",".join(px(p[1], p[2])) for p in _thin(points))
        out.append(f'<polyline points="{line}" fill="none" stroke="#2878b8" stroke-width="2"/>')
    a, b = px(0, 0)
    out.append(f'<rect x="{float(a) - 6}" y="{float(b) - 6}" width="12" height="12" fill="#566573"/>'
               f'<text x="{float(a) + 12}" y="{float(b) + 18}">Pad</text>')
    for t in data["turbines"]:
        a, b = px(t["x"], t["y"])
        seen = t["id"] in data["checked"] or t["id"] in data["partly_checked"]
        fill = "#c8372d" if t["id"] in found else "#3c8f5a" if seen else "#ffffff"
        out.append(f'<circle cx="{a}" cy="{b}" r="8" fill="{fill}" stroke="#33414e" stroke-width="1.5"/>'
                   f'<text x="{a}" y="{float(b) - 14:.1f}" text-anchor="middle">{escape(t["id"])}</text>')
    return "".join(out) + "</svg>"


def battery_chart(points):
    if len(points) < 2:
        return ""
    end = max(1.0, points[-1][0])

    def px(t, pct):
        return f"{50 + 790 * t / end:.1f},{20 + 160 * (1 - pct / 100):.1f}"
    line = " ".join(px(p[0], p[4]) for p in _thin(points))
    grid = "".join(f'<line x1="50" x2="840" y1="{y}" y2="{y}" stroke="#e3e8ed"/>'
                   f'<text x="42" y="{y + 4}" text-anchor="end">{pct}%</text>'
                   for pct, y in ((100, 20), (50, 100), (0, 180)))
    return (f'<svg viewBox="0 0 860 215" role="img" aria-label="Battery during the flight">{grid}'
            f'<polyline points="{line}" fill="none" stroke="#3c8f5a" stroke-width="2.5"/>'
            f'<text x="50" y="203">Takeoff</text>'
            f'<text x="840" y="203" text-anchor="end">{duration(end)}</text></svg>')


def _defect(f, mark, priority, folder):
    photo = ""
    if f.get("photo"):
        try:
            image = base64.b64encode((folder / f["photo"]).read_bytes()).decode()
            photo = f'<img src="data:image/jpeg;base64,{image}" alt="Photo of the defect">'
        except OSError:
            pass
    rows = [("Where", place(f)), ("Detector is", f"{f.get('confidence', 0):.0%} sure"),
            ("Provisional severity", f"{severity(f, priority)} (needs expert review)"),
            ("Turbine priority", priority)]
    if f.get("size_cm"):
        rows.insert(1, ("Size", f"about {f['size_cm']} cm across, measured in the photos"))
    if f.get("damage_type"):
        rows.insert(1, ("Looks like", f["damage_type"]))
    if f.get("seen_up_close") is False:
        rows.append(("Seen", "in passing only: no close look, to save battery"))
    if mark:
        rows.append(("Since last flight", mark))
    cells = "".join(f"<tr><th>{k}</th><td>{escape(str(v))}</td></tr>" for k, v in rows)
    title = f"{f['target_id']}: {str(f.get('anomaly_type') or 'defect').replace('_', ' ')}"
    return (f'<div class="defect">{photo or "<p class=dim>No photo</p>"}'
            f"<div><h3>{escape(title)}</h3><table>{cells}</table></div></div>")


def render(data, points, before, folder):
    priority = {t["id"]: t["priority"] for t in data["turbines"]}
    found = {f["target_id"] for f in data["findings"]}
    unsure = {u["target_id"] for u in data["unconfirmed"]}
    checked = set(data["checked"])
    part = [t for t in data["partly_checked"] if t not in checked]
    clear = [t for t in data["checked"] if t not in found | unsure]
    missed = [t for t in priority if t not in checked and t not in part]
    marks, gone = compare(data, before) if before else ([None] * len(data["findings"]), [])
    order = sorted(zip(data["findings"], marks), reverse=True, key=lambda p: (
        SEVERITIES.index(severity(p[0], priority.get(p[0]["target_id"]))), p[0].get("confidence", 0)))

    def names(ids):
        return escape(", ".join(ids)) or "none"
    when = datetime.fromisoformat(data["started"]).strftime("%d %B %Y, %H:%M %Z")
    low = min((p[4] for p in points), default=None)
    out = [f"<!DOCTYPE html><html lang=en><meta charset=utf-8>"
           f"<meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>Inspection report, {escape(data['site'])}, {when}</title><style>{STYLE}</style>",
           f"<h1>Inspection report: {escape(data['site'])} site</h1><p class=dim>{when}. "
           f"Simulated flight, not a real turbine. Flight time {duration(data['seconds'])}."]
    if low is not None:
        out.append(f" Lowest battery {low:.0f}%.")
    out.append("</p>")
    if not data["landed"]:
        out.append("<p class=note>This recording stops before the drone landed, "
                   "so it may be incomplete.</p>")
    n = len(data["findings"])
    out.append(f"<p><b>{n} defect{'' if n == 1 else 's'} found. {len(checked)} of {len(priority)} "
               f"turbines fully checked.</b></p><h2>Defects</h2>")
    if n:
        out.append("<p class=note><b>Severity here is only a suggestion for which photo to look at "
                   "first.</b> It uses the turbine's priority, how sure the detector is, and the kind "
                   "and size of the damage as the photos show it. It follows no official scale. A qualified inspector "
                   "must review every photo.</p>")
        out += [_defect(f, mark, priority.get(f["target_id"], "unknown"), folder)
                for f, mark in order]
    else:
        out.append("<p>No defects were confirmed on this flight.</p>")
    if data["unconfirmed"]:
        out.append("<h2>Possible defects, not confirmed</h2><p>The drone saw something here but did "
                   "not record it as a defect: it may have found nothing on a closer look, or saved "
                   "its battery for something more important. The flight log below says which.</p><ul>")
        out += [f"<li>{escape(u['target_id'])}, {escape(place(u))}</li>"
                for u in data["unconfirmed"]]
        out.append("</ul>")
    if data.get("not_inspected"):
        out.append("<h2>Could not be inspected</h2><ul>" + "".join(
            f"<li>{escape(t)}, {escape(what)}: {escape(why)}</li>"
            for t, what, why in data["not_inspected"]) + "</ul>")
    out.append("<h2>Turbines</h2><table>"
               f"<tr><th>Checked, nothing found</th><td>{names(clear)}</td></tr>"
               f"<tr><th>Started but not finished</th><td>{names(part)}</td></tr>"
               f"<tr><th>Not checked</th><td>{names(missed)}</td></tr></table>"
               "<p class=dim>“Nothing found” means the camera raised no alarm. The detector misses "
               "some damage, so it does not prove the turbine is healthy.</p>")
    if before:
        last = datetime.fromisoformat(before["started"]).strftime("%d %B %Y, %H:%M %Z")
        grown = sum(m.startswith("GROWN") for m in marks)
        grown = f", {grown} of them bigger than before" if grown else ""
        out.append(f"<h2>Compared with the last flight ({last})</h2><p>New: {marks.count('new')}. "
                   f"Seen before: {len(marks) - marks.count('new')}{grown}. Not seen this time: {len(gone)}.</p>")
        if gone:
            out.append("<ul>" + "".join(
                f"<li>{escape(g['target_id'])}, {escape(place(g))}: "
                + ("not seen, although the turbine was checked" if g["checked"]
                   else "the turbine was not fully checked this time") + "</li>" for g in gone) + "</ul>")
    out.append("<h2>Route, seen from above</h2>" + route_map(data, points)
               + "<p class=dim>Red: defect found. Green: checked. White: not checked.</p>"
               "<h2>Battery</h2>" + battery_chart(points))
    log = "".join(f"<tr><td>{duration(max(0, e['seconds']))}</td><td>{escape(e['text'])}</td></tr>"
                  for e in data["events"])
    out.append(f"<h2>Flight log</h2><table>{log}</table><p class=dim>Decisions by: "
               f"{escape(data['engine'])}. Flown by: {escape(data['flown_by'])}. Full data is in "
               "track.csv and flight.json next to this file.</p></html>")
    return "".join(out)
