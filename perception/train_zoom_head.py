"""Retrain the damage detector with pictures taken through the drone's zoom camera.

    python3 perception/train_zoom_head.py --save        (after make_zoom_photos.py, both parts)

The saved detector learnt from ordinary photographs only. This adds cells from
make_zoom_photos.py, whose damage comes from the same training photos. Everything is chosen on
the validation part. The test part, which is what flights and evaluate_zoom_photos.py show the
drone, is never looked at here.

Two thresholds are saved: one for ordinary photographs (best F1) and one for the zoom camera,
where a sighting must be confirmed in several pictures before it counts.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception import train_blade_detector as t
from perception.blade_detector import HEAD, Backbone, cells_to_boxes, score_cells
from perception.zoom_photo import touch

DATA = Path.home() / "data" / "zoom_photos"
DAMAGED, CLEAN = 60, 120         # cells kept per training picture
THRESHOLDS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
MOST_FALSE = 0.02                # share of bare-blade and tip pictures that may raise an alarm
_net = None


def _features(path):
    global _net
    if _net is None:
        cv2.setNumThreads(1)
        with np.load(t.CACHE / "projection.npz") as z:
            _net = Backbone(), z["center"], z["axes"]
    net, center, axes = _net
    return ((net(cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)) - center) @ axes).astype(np.float16)


def cell_values(row):
    """1 damaged, 0 clean, -1 at the edge of damage."""
    return np.array([["x.#".index(c) - 1 for c in line] for line in row["cells"]]).ravel()


def extract(labels, pool):
    """Features of one site's pictures, kept next to its labels. For training only some cells."""
    out = labels.with_suffix(".npz")
    if out.exists():
        return
    rows, rng, parts = json.loads(labels.read_text()), np.random.default_rng(0), []
    files = [str(labels.parent / f"{r['stem']}{k}.jpg") for r in rows for k in ("", "_faded")]
    for n, f in enumerate(pool.imap(_features, files, 8)):
        y = cell_values(rows[n // 2])
        keep = np.arange(len(y)) if labels.parent.name == "val" else np.concatenate([
            rng.permutation(np.flatnonzero(y == v))[:count] for v, count in ((1, DAMAGED), (0, CLEAN))])
        parts.append((np.full(len(keep), n // 2), y[keep], f[keep]))
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: np.concatenate(v) for k, v in zip(("view", "y", "x"), zip(*parts))})
    tmp.rename(out)


def in_sight(part, labels, rows):
    """False for pictures of a blade's back that the tower hides."""
    from perception.make_zoom_photos import make_site
    from simulation.cockpit.layout import TOWER_RADIUS
    index = json.loads((DATA / f"{part}_patches" / "index.json").read_text())
    world = labels.stem.split("_")[1]
    rotor = {k.id: k.rotor_deg for k in make_site(index, random.Random(f"{part}-{world}"))}
    out = []
    for r in rows:
        a = math.radians(rotor[r["turbine"]] + 120 * r["blade"])
        out.append(not (r["side"] == "back" and math.cos(a) * r["along"] < 0.5
                        and abs(math.sin(a) * r["along"]) < TOWER_RADIUS + 0.5))
    return np.array(out)


def load(part):
    for labels in sorted((DATA / part).glob("labels_*.json")):
        rows = json.loads(labels.read_text())
        with np.load(labels.with_suffix(".npz")) as z:
            yield rows, in_sight(part, labels, rows), z["view"], z["y"], z["x"]


def judged(scores, threshold):
    """As zoom_photo.judge: found, and found again with the background faded out."""
    first, again = (cells_to_boxes(s, threshold, t.GRID, t.GRID) for s in scores)
    return [b for b in first if any(touch(b, c) for c in again)]


def check(head, views, threshold):
    """Damage found, and alarms on pictures of bare blade and blade tips."""
    found, false = [], []
    for row, scores in views:
        near = cell_values(row).reshape(t.GRID, t.GRID) != 0
        boxes = judged(scores, threshold)
        if row["photo"].startswith("damage"):
            found.append(any(near[y:y + h, x:x + w].any() for x, y, w, h, _ in boxes))
        elif row["photo"] in ("plain", "tip") and not near.any():
            false.append(bool(boxes))
    return {"damage_found": round(float(np.mean(found)), 3), "damage_pictures": len(found),
            "false_alarms": int(sum(false)), "healthy_pictures": len(false)}


def report(head, val, views):
    """Both kinds of pictures at every threshold."""
    cells = {n: score_cells(x, head) for n, x in val.items()}
    views = [(row, [score_cells(x.astype(np.float32), head) for x in pair]) for row, pair in views]
    out = {}
    for v in THRESHOLDS:
        s = t.score(list(val), lambda n: [tuple(c / 1000 for c in b[:4]) for b in
                                          cells_to_boxes(cells[n], v, 1000, 1000)])
        out[v] = {"ordinary_f1": s["f1"], **check(head, views, v)}
        print(v, json.dumps(out[v]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    with mp.get_context("spawn").Pool(3) as pool:
        for labels in sorted(DATA.glob("*/labels_*.json")):
            extract(labels, pool)
    names = [n for n in sorted((p.stem for p in (t.DATA / "JPEGImages").glob("*.jpg")), key=int)
             if t.load_boxes(n)]
    parts, rng = t.split_groups(names, t.group_copies(names), 0), np.random.default_rng(args.seed)
    xs, ys = ([v] for v in t.sample_cells(parts["train"], rng))
    for _, seen, view, y, x in load("train"):
        use = seen[view] & (y >= 0)
        xs.append(x[use])
        ys.append(y[use].astype(np.float32))
    head = t.train_head(np.concatenate(xs), np.concatenate(ys), rng)
    del xs, ys
    val, views = {}, []
    for n in parts["val"]:
        with np.load(t.CACHE / f"{n}.npz") as z:
            val[n] = z["plain"].astype(np.float32)
    for rows, seen, _, _, x in load("val"):
        x = x.reshape(len(rows), 2, t.GRID ** 2, -1)
        views += [(r, x[i]) for i, r in enumerate(rows) if seen[i]]
    with np.load(HEAD) as z:
        saved = dict(z)
    print("the detector as it is")
    before = report(saved, val, views)
    print("trained with zoom pictures too")
    after = report(head, val, views)
    ordinary = max(THRESHOLDS, key=lambda v: after[v]["ordinary_f1"])
    fine = [v for v in THRESHOLDS
            if after[v]["false_alarms"] <= MOST_FALSE * after[v]["healthy_pictures"]]
    zoom = max(fine, key=lambda v: (after[v]["damage_found"], v))
    print("thresholds:", ordinary, "for photographs,", zoom, "for the zoom camera")
    if args.save:
        np.savez_compressed(HEAD, **head, center=saved["center"], axes=saved["axes"],
                            threshold=np.float32(ordinary), zoom_threshold=np.float32(zoom))
        (HEAD.parent / "zoom_head.json").write_text(json.dumps({
            "chosen_on": "validation photos only", "threshold": ordinary, "zoom_threshold": zoom,
            "before": {str(k): v for k, v in before.items()},
            "after": {str(k): v for k, v in after.items()}}, indent=1) + "\n")
        print("saved", HEAD)


if __name__ == "__main__":
    main()
