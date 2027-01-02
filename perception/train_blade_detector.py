"""Train and honestly test the blade-damage detector on real photographs.

Data: "Multiclass Dataset for Intelligent Detection of Wind Turbine Blade Defects Using
Drone Imagery" (CC BY 4.0), doi 10.6084/m9.figshare.30210175, unzipped in ~/data/wtbd.

    python3 perception/train_blade_detector.py --save

Two traps are handled on purpose:
  * About a third of the photos are near-copies (some mirrored or brightened). Copies are
    grouped and a group is never split between training and testing.
  * The threshold is chosen on validation photos; test photos are scored once.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np

from perception.blade_detector import SIDE, Backbone, cells_to_boxes, score_cells
from perception.camera_detector import detect_corrosion

DATA = Path.home() / "data" / "wtbd" / "WT blade defect dataset"
CACHE = Path.home() / "data" / "wtbd_features"
GRID = SIDE // 16
KEEP = 192                       # features kept per cell; the full set would need 12 GB
COPY_BITS = 24                   # of 256 fingerprint bits
COPY_COSINE = 0.93               # whole-photo feature similarity


def load_boxes(name):
    """[(x0, y0, x1, y1, class)] as fractions of the photo."""
    root = ET.parse(DATA / "Annotations" / f"{name}.xml").getroot()
    w, h = (float(root.find(f"size/{k}").text) for k in ("width", "height"))
    out = []
    for o in root.findall("object"):
        x0, y0, x1, y1 = (float(o.find(f"bndbox/{k}").text)
                          for k in ("xmin", "ymin", "xmax", "ymax"))
        out.append((x0 / w, y0 / h, x1 / w, y1 / h, o.find("name").text))
    return out


def read_rgb(name):
    return cv2.cvtColor(cv2.imread(str(DATA / "JPEGImages" / f"{name}.jpg")), cv2.COLOR_BGR2RGB)


def fingerprint(gray):
    g = cv2.resize(gray, (17, 16), interpolation=cv2.INTER_AREA).astype(int)
    return (g[:, 1:] > g[:, :-1]).ravel()


_net = None


def fit_projection(names):
    """Compress features with PCA. Uses no labels, only cells from 80 random photos."""
    net, rng = Backbone(), np.random.default_rng(0)
    x = np.concatenate([net(read_rgb(n))[rng.permutation(GRID * GRID)[:120]]
                        for n in rng.permutation(names)[:80]])
    center = x.mean(0)
    _, axes = np.linalg.eigh(np.cov((x - center).T))
    np.savez(CACHE / "projection.npz", center=center.astype(np.float32),
             axes=axes[:, ::-1][:, :KEEP].astype(np.float32))


def _extract(name):
    global _net
    path = CACHE / f"{name}.npz"
    if path.exists():
        return
    if _net is None:
        cv2.setNumThreads(2)
        with np.load(CACHE / "projection.npz") as z:
            _net = Backbone(), z["center"], z["axes"]
    net, center, axes = _net

    def features(image):
        return ((net(image) - center) @ axes).astype(np.float16)
    rgb = read_rgb(name)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    prints = np.stack([fingerprint(g) for g in
                       (gray, gray[:, ::-1], gray[::-1], gray[::-1, ::-1])])
    tmp = CACHE / f"{name}.tmp.npz"
    np.savez(tmp, plain=features(rgb),
             mirrored=features(rgb[:, ::-1].copy()), prints=prints)
    tmp.rename(path)


def group_copies(names):
    """Union photos that are near-copies, including mirrored ones. Returns group ids."""
    prints, means = [], []
    for n in names:
        with np.load(CACHE / f"{n}.npz") as z:
            prints.append(z["prints"])
            means.append(z["plain"].astype(np.float32).mean(0))
    prints, means = np.array(prints), np.array(means)
    base = prints[:, 0].astype(np.float32)
    same = np.zeros((len(names),) * 2, bool)
    for k in range(4):
        other = prints[:, k].astype(np.float32)
        same |= (base @ (1 - other).T + (1 - base) @ other.T) <= COPY_BITS
    z = (means - means.mean(0)) / (means.std(0) + 1e-6)
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    same |= z @ z.T > COPY_COSINE
    parent = list(range(len(names)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in zip(*np.nonzero(np.triu(same | same.T, 1))):
        parent[find(i)] = find(j)
    return [find(i) for i in range(len(names))]


def split_groups(names, groups, seed=0):
    """70 / 15 / 15 by group."""
    order = sorted(set(groups))
    random.Random(seed).shuffle(order)
    members = {g: [n for n, k in zip(names, groups) if k == g] for g in order}
    parts, want = {"test": [], "val": [], "train": []}, len(names)
    for g in order:
        key = ("test" if len(parts["test"]) < 0.15 * want else
               "val" if len(parts["val"]) < 0.15 * want else "train")
        parts[key] += members[g]
    return parts


def official_split():
    parts = {"train": [], "val": [], "test": []}
    for line in (DATA / "train_val_test_split.txt").read_text().splitlines()[1:]:
        name, part = line.strip().split(",")
        parts[part].append(name[:-4])
    return parts


def cell_labels(boxes, mirrored=False):
    """1 damaged, 0 clean, -1 on a box edge (ignored)."""
    lab = np.zeros((GRID, GRID), np.int8)
    c = (np.arange(GRID) + 0.5) / GRID
    pad = 1.0 / GRID
    for x0, y0, x1, y1, _ in boxes:
        if mirrored:
            x0, x1 = 1 - x1, 1 - x0
        near = np.outer((c > y0 - pad) & (c < y1 + pad), (c > x0 - pad) & (c < x1 + pad))
        lab[near & (lab == 0)] = -1
        inside = np.outer((c > y0) & (c < y1), (c > x0) & (c < x1))
        if not inside.any():            # thinner than one cell
            inside[min(GRID - 1, int((y0 + y1) / 2 * GRID)),
                   min(GRID - 1, int((x0 + x1) / 2 * GRID))] = True
        lab[inside] = 1
    return lab.ravel()


def sample_cells(names, rng, per_photo=40):
    xs, ys = [], []
    for n in names:
        boxes = load_boxes(n)
        with np.load(CACHE / f"{n}.npz") as z:
            for key in ("plain", "mirrored"):
                f, lab = z[key], cell_labels(boxes, key == "mirrored")
                for value in (0, 1):
                    idx = np.nonzero(lab == value)[0]
                    idx = rng.permutation(idx)[:per_photo]
                    xs.append(f[idx])
                    ys.append(np.full(len(idx), value, np.float32))
    return np.concatenate(xs), np.concatenate(ys)


def train_head(x, y, rng, hidden=48, epochs=12, lr=1e-3, decay=1e-3, drop=0.3):
    """One hidden layer, Adam, plain NumPy."""
    mean = x[::7].astype(np.float32).mean(0)
    std = x[::7].astype(np.float32).std(0) + 1e-3
    p = [rng.normal(0, (2 / x.shape[1]) ** 0.5, (x.shape[1], hidden)).astype(np.float32),
         np.zeros(hidden, np.float32),
         rng.normal(0, 0.1, (hidden, 1)).astype(np.float32), np.zeros(1, np.float32)]
    m, v, t = [np.zeros_like(a) for a in p], [np.zeros_like(a) for a in p], 0
    for epoch in range(epochs):
        order = rng.permutation(len(y))
        rate = lr * 0.5 * (1 + np.cos(np.pi * epoch / epochs))
        for i in range(0, len(y), 512):
            b = order[i:i + 512]
            xb = (x[b].astype(np.float32) - mean) / std
            xb *= (rng.random(xb.shape, dtype=np.float32) > drop) / (1 - drop)
            h = np.maximum(0, xb @ p[0] + p[1])
            q = 1 / (1 + np.exp(-(h @ p[2] + p[3]).ravel()))
            e = ((q - y[b]) / len(b))[:, None].astype(np.float32)
            back = (e @ p[2].T) * (h > 0)
            grads = [xb.T @ back + decay * p[0], back.sum(0), h.T @ e + decay * p[2], e.sum(0)]
            t += 1
            for k, g in enumerate(grads):
                m[k] = 0.9 * m[k] + 0.1 * g
                v[k] = 0.999 * v[k] + 0.001 * g * g
                p[k] -= rate * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
    return {"mean": mean, "std": std, "w1": p[0], "b1": p[1], "w2": p[2], "b2": p[3]}


def overlap(box, truth):
    """Intersection over union, and the share of `box` lying on `truth`."""
    x0, y0, w, h = box
    ix = max(0.0, min(x0 + w, truth[2]) - max(x0, truth[0]))
    iy = max(0.0, min(y0 + h, truth[3]) - max(y0, truth[1]))
    inter = ix * iy
    area = (truth[2] - truth[0]) * (truth[3] - truth[1])
    return inter / max(1e-9, w * h + area - inter), inter / max(1e-9, w * h)


def score(names, predict, boxes_of=load_boxes):
    """Defects found, and share of alarms that touch real damage."""
    found = shown = good = alarms = tight = photos_hit = 0
    by_class = {}
    for n in names:
        truth, boxes = boxes_of(n), predict(n)
        hits = [any(overlap(b, t)[0] >= 0.10 for b in boxes) for t in truth]
        tight += sum(any(overlap(b, t)[0] >= 0.50 for b in boxes) for t in truth)
        for t, hit in zip(truth, hits):
            a = by_class.setdefault(t[4], [0, 0])
            a[0] += hit
            a[1] += 1
        found, shown = found + sum(hits), shown + len(hits)
        photos_hit += any(hits)
        alarms += len(boxes)
        good += sum(any(overlap(b, t)[1] >= 0.25 for t in truth) for b in boxes)
    recall, precision = found / shown, good / max(1, alarms)
    return {"photos": len(names), "defects": shown, "defects_found": round(recall, 3),
            "found_with_tight_box": round(tight / shown, 3),
            "photos_with_a_defect_found": round(photos_hit / len(names), 3),
            "alarms": alarms, "alarms_on_real_damage": round(precision, 3),
            "f1": round(2 * recall * precision / max(1e-9, recall + precision), 3),
            "found_by_class": {k: f"{a}/{b}" for k, (a, b) in sorted(by_class.items())}}


def run(parts, seed=0):
    rng = np.random.default_rng(seed)
    head = train_head(*sample_cells(parts["train"], rng), rng)

    def scores_for(names):
        out = {}
        for n in names:
            with np.load(CACHE / f"{n}.npz") as z:
                out[n] = score_cells(z["plain"].astype(np.float32), head)
        return out
    val, test = scores_for(parts["val"]), scores_for(parts["test"])

    def at(cells, threshold):
        return lambda n: cells_to_boxes(cells[n], threshold, 1000, 1000)

    def unit(predict):
        return lambda n: [tuple(v / 1000 for v in b[:4]) for b in predict(n)]
    best = max((score(parts["val"], unit(at(val, t)))["f1"], t)
               for t in np.arange(0.3, 0.96, 0.05))
    head["threshold"] = np.float32(best[1])
    return head, score(parts["test"], unit(at(test, best[1])))


def rust_baseline(n):
    rgb = read_rgb(n)
    h, w = rgb.shape[:2]
    return [(d.box[0] / w, d.box[1] / h, d.box[2] / w, d.box[3] / h)
            for d in detect_corrosion(rgb) if d.confidence >= 0.45]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--seeds", type=int, default=3, help="number of different splits to test")
    args = ap.parse_args()
    names = sorted((p.stem for p in (DATA / "JPEGImages").glob("*.jpg")), key=int)
    CACHE.mkdir(exist_ok=True)
    if not (CACHE / "projection.npz").exists():
        fit_projection(names)
    with mp.get_context("spawn").Pool(4) as pool:
        for i, _ in enumerate(pool.imap_unordered(_extract, names, 8), 1):
            if i % 200 == 0:
                print(f"features {i}/{len(names)}", flush=True)
    if args.extract_only:
        return
    names = [n for n in names if load_boxes(n)]
    groups = group_copies(names)
    sizes = np.sort(np.unique(groups, return_counts=True)[1])[::-1]
    print(f"{len(names)} photos, {len(sizes)} distinct groups, largest {sizes[:6].tolist()}",
          flush=True)
    results = []
    for seed in range(args.seeds):
        parts = split_groups(names, groups, seed)
        head, result = run(parts, seed)
        results.append(result)
        print("split", seed, {k: len(v) for k, v in parts.items()}, json.dumps(result), flush=True)
        if seed == 0:
            keep, base = head, score(parts["test"], rust_baseline)
            print("rust-colour rule, same photos:", json.dumps(base), flush=True)
    _, leaky = run(official_split())
    print("official split (copies leak):", json.dumps(leaky), flush=True)
    if args.save:
        folder = ROOT / "perception" / "models"
        folder.mkdir(exist_ok=True)
        with np.load(CACHE / "projection.npz") as z:
            np.savez_compressed(folder / "blade_head.npz", **keep, center=z["center"], axes=z["axes"])
        (folder / "blade_head.json").write_text(json.dumps({
            "data": "CC BY 4.0, doi 10.6084/m9.figshare.30210175",
            "saved_model_is_from_split": 0, "splits": results,
            "rust_colour_rule_on_split_0": base, "official_split_with_copies": leaky,
        }, indent=2) + "\n")
        print("saved", folder)


if __name__ == "__main__":
    main()
