"""Test the damage detector on photos a real drone took of a real turbine.

    python perception/evaluate_real_drone.py --out results/real_drone.json

Runs on GitHub's computers (.github/workflows/real-photos.yml), because the photos are large.
They are only used to TEST. Their licence (CC BY-NC 3.0) forbids commercial use, so nothing in
this project is trained on them and none of them is stored here.

Photos: Shihavuddin and Chen, "DTU - Drone inspection images of wind turbine", Mendeley Data,
doi 10.17632/hd96prn3nc.2. Damage marked by Gohar et al., github.com/imadgohar/DTU-annotations.

Each photo is cut into squares. A damaged square counts as found when an alarm touches the marked
damage. An alarm in a square without marks counts as false, although the marks may be incomplete.
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception.blade_detector import HEAD, SIDE, Backbone, cells_to_boxes, score_cells

LISTING = "https://data.mendeley.com/public-api/datasets/hd96prn3nc"
MARKS = ("https://raw.githubusercontent.com/imadgohar/DTU-annotations/HEAD/annotations/test-HR.json")
KINDS = {"LE;ER": "edge erosion", "LE;CR": "edge crack", "SF;PO": "surface peeling",
         "LR;DA": "lightning receptor damage"}       # not VG;MT: a part missing its teeth
THRESHOLDS = (0.5, 0.7, 0.9, 0.95)


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "blade-detector-test"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=120) as r:
                return r.read()
        except OSError:
            if attempt == 2:
                raise


def squares(width, height, side):
    """Top left corners of squares that cover the photo, the last ones moved inwards."""
    def along(length):
        return sorted({min(k, max(0, length - side)) for k in range(0, length, side)})
    return [(x, y) for y in along(height) for x in along(width)]


def marks_in(boxes, x, y, side):
    """Marked damage in one square, as (x, y, w, h) inside it. Slivers at its edge: None."""
    inside, sliver = [], False
    for kind, (bx, by, bw, bh) in boxes:
        x0, y0, x1, y1 = max(bx, x), max(by, y), min(bx + bw, x + side), min(by + bh, y + side)
        if x1 <= x0 or y1 <= y0:
            continue
        if (x1 - x0) * (y1 - y0) < 0.3 * bw * bh and (x1 - x0) * (y1 - y0) < 0.02 * side ** 2:
            sliver = True
        else:
            inside.append((kind, (x0 - x, y0 - y, x1 - x0, y1 - y0)))
    return inside, sliver


def touches(a, b, room):
    return all(a[i] - room < b[i] + b[i + 2] and b[i] - room < a[i] + a[i + 2] for i in (0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sides", type=int, nargs="+", default=[640, 1024],
                    help="size of the squares in pixels; the detector sees each at 640")
    ap.add_argument("--photos", type=int, help="only the first so many")
    ap.add_argument("--out", type=Path, default=Path("results/real_drone.json"))
    args = ap.parse_args()
    marked = json.loads(get(MARKS))
    names = {c["id"]: c["name"] for c in marked["categories"]}
    boxes = defaultdict(list)
    for a in marked["annotations"]:
        boxes[a["image_id"]].append((names[a["category_id"]], a["bbox"]))
    where = {f["filename"]: f["content_details"]["download_url"]
             for f in json.loads(get(LISTING))["files"]}
    photos = marked["images"][:args.photos]
    head, backbone = dict(np.load(HEAD)), Backbone()
    rows = []
    with ThreadPoolExecutor(4) as pool:
        for info, raw in zip(photos, pool.map(lambda i: get(where[i["file_name"]]), photos)):
            image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
            if image.shape[:2] != (info["height"], info["width"]):
                print("skipped, another size:", info["file_name"], image.shape, flush=True)
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            for side in args.sides:
                for x, y in squares(info["width"], info["height"], side):
                    here, sliver = marks_in(boxes[info["id"]], x, y, side)
                    wanted = [(k, b) for k, b in here if k in KINDS]
                    if not wanted and (here or sliver):
                        continue             # neither clearly damaged nor clearly unmarked
                    scores = score_cells((backbone(image[y:y + side, x:x + side]) - head["center"])
                                         @ head["axes"], head)
                    found = {t: cells_to_boxes(scores, t, side, side) for t in THRESHOLDS}
                    rows.append({"photo": info["file_name"], "side": side,
                                 "kinds": [k for k, _ in wanted],
                                 "hit": {t: [any(touches(b, d[:4], side / 40) for d in found[t])
                                             for _, b in wanted] for t in THRESHOLDS},
                                 "alarm": {t: bool(found[t]) for t in THRESHOLDS}})
            print(info["file_name"], len(rows), flush=True)
    out = {"photos": len({r["photo"] for r in rows}), "detector_input": SIDE, "results": []}
    for side in args.sides:
        for t in THRESHOLDS:
            mine = [r for r in rows if r["side"] == side]
            clean = [r["alarm"][t] for r in mine if not r["kinds"]]
            by_kind = defaultdict(list)
            for r in mine:
                for k, hit in zip(r["kinds"], r["hit"][t]):
                    by_kind[KINDS[k]].append(hit)
            hits = [h for v in by_kind.values() for h in v]
            out["results"].append({
                "square_px": side, "threshold": t, "marks": len(hits), "found": sum(hits),
                "unmarked_squares": len(clean), "alarms_there": sum(clean),
                "by_kind": {k: f"{sum(v)} of {len(v)}" for k, v in sorted(by_kind.items())}})
    print(json.dumps(out, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
