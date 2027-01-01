"""False alarms on photos of whole, healthy blades, and whether training on some helps.

Photos: "Small Wind Turbine Blade dataset (CAI-SWTB)", Utah Valley University, from Kaggle
(mohammadshekaramiz/small-wind-turbine-blade-dataset-cai-swtb), in ~/data/cai_swtb. The
database is open (ODbL) but the photos belong to their authors: do not copy them here.

    python3 perception/evaluate_healthy_blades.py      (after train_blade_detector.py)

All 6,000 photos show the same six small blades, so their own train/test split leaks.
Instead healthy photos from one setting (indoor or outdoor) are added to training, and the
other setting is used for testing. A detector could pass by learning "this photo set is
always clean", so the faulty blades of the tested setting are scored too: fewer false
alarms only count if those are still flagged.
"""
from __future__ import annotations

import json
import multiprocessing as mp
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception import train_blade_detector as t
from perception.blade_detector import Backbone, cells_to_boxes, score_cells

DATA = Path.home() / "data" / "cai_swtb"
CACHE = Path.home() / "data" / "cai_swtb_features"
OUT = ROOT / "perception" / "models" / "healthy_blades.json"
PER_KIND = 200
SEEDS = 3
CELLS_PER_PHOTO = 80             # same number of clean cells a damage photo contributes
_net = None


def photos(setting, state):
    """A fixed random sample, e.g. ("outdoor", "healthy")."""
    found = sorted(p for p in DATA.rglob("*.jpg")
                   if p.parent.name.lower() == state
                   and p.name.lower().startswith(("areial", "aerial")) == (setting == "outdoor"))
    order = np.random.default_rng(0).permutation(len(found))[:PER_KIND]
    return [found[i] for i in order]


def extract(path):
    global _net
    if _net is None:
        cv2.setNumThreads(2)
        with np.load(t.CACHE / "projection.npz") as z:
            _net = Backbone(), z["center"], z["axes"]
    net, center, axes = _net
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    return ((net(rgb) - center) @ axes).astype(np.float16)


def load_features():
    CACHE.mkdir(exist_ok=True)
    out = {}
    with mp.get_context("spawn").Pool(4) as pool:
        for setting in ("indoor", "outdoor"):
            for state in ("healthy", "faulty"):
                path = CACHE / f"{setting}_{state}_{PER_KIND}.npy"
                if not path.exists():
                    files = photos(setting, state)
                    if len(files) < PER_KIND:
                        raise SystemExit(f"only {len(files)} {setting} {state} photos in {DATA}")
                    np.save(path, np.stack(pool.map(extract, files, 8)))
                out[setting, state] = np.load(path, mmap_mode="r")
    return out


def flagged(features, head, threshold):
    """Share of photos with at least one alarm."""
    return float(np.mean([bool(cells_to_boxes(score_cells(f.astype(np.float32), head),
                                              threshold, 300, 300)) for f in features]))


def evaluate(parts, extra, feats, seed):
    """Train (with extra clean cells, if given), pick the threshold on validation, score."""
    rng = np.random.default_rng(seed)
    x, y = t.sample_cells(parts["train"], rng)
    if extra is not None:
        clean = np.concatenate([f[rng.permutation(len(f))[:CELLS_PER_PHOTO]] for f in extra])
        x, y = np.concatenate([x, clean]), np.concatenate([y, np.zeros(len(clean), np.float32)])
    head = t.train_head(x, y, rng)
    cells = {}
    for n in parts["val"] + parts["test"]:
        with np.load(t.CACHE / f"{n}.npz") as z:
            cells[n] = score_cells(z["plain"].astype(np.float32), head)

    def result(names, threshold):
        return t.score(names, lambda n: [tuple(v / 1000 for v in b[:4])
                                         for b in cells_to_boxes(cells[n], threshold, 1000, 1000)])
    threshold = max((result(parts["val"], v)["f1"], v) for v in np.arange(0.3, 0.96, 0.05))[1]
    real = result(parts["test"], threshold)
    row = {"threshold": round(float(threshold), 2), "defects_found": real["defects_found"],
           "alarms_on_real_damage": real["alarms_on_real_damage"]}
    for (setting, state), f in feats.items():
        row[f"{setting}_{state}_flagged"] = round(flagged(f, head, threshold), 3)
    return row


def main():
    feats = load_features()
    names = [n for n in sorted((p.stem for p in (t.DATA / "JPEGImages").glob("*.jpg")), key=int)
             if t.load_boxes(n)]
    groups = t.group_copies(names)
    rows = {"damage_photos_only": [], "plus_indoor_healthy": [], "plus_outdoor_healthy": []}
    for seed in range(SEEDS):
        parts = t.split_groups(names, groups, seed)
        for name, extra in (("damage_photos_only", None),
                            ("plus_indoor_healthy", feats["indoor", "healthy"]),
                            ("plus_outdoor_healthy", feats["outdoor", "healthy"])):
            rows[name].append(evaluate(parts, extra, feats, seed))
            print(seed, name, json.dumps(rows[name][-1]), flush=True)
    mean = {k: {c: round(float(np.mean([r[c] for r in v])), 3) for c in v[0]}
            for k, v in rows.items()}
    OUT.write_text(json.dumps({"photos_per_kind": PER_KIND, "mean": mean, "splits": rows},
                              indent=2) + "\n")
    print(json.dumps(mean, indent=1))


if __name__ == "__main__":
    main()
