"""Teach the detector to say what kind of damage it found.

    python3 perception/train_damage_types.py --save      (needs the cache of train_blade_detector.py)

The features under each marked damage box are averaged and a small linear classifier picks one of
the dataset's classes. Strength of regularisation and the confidence below which the drone says
only "damage" are chosen on validation photos; the test photos are scored once, at the end.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from perception import train_blade_detector as t
from perception.blade_detector import pooled

OUT = Path(__file__).parent / "models" / "damage_types.npz"
# The dataset's names, in plain words. Crazing seen and crazing under the surface look alike.
NAMES = {"crack": "crack", "corrosion": "corrosion", "craze": "crazing", "hide_craze": "crazing",
         "surface_injure": "surface wear", "thunderstrike": "lightning strike"}
CLASSES = sorted(set(NAMES.values()))
SURE_RIGHT = 0.9                 # a named type should be right this often on validation photos


def gather(names):
    xs, ys = [], []
    for n in names:
        with np.load(t.CACHE / f"{n}.npz") as z:
            features = z["plain"].astype(np.float32)
        for *box, kind in t.load_boxes(n):
            xs.append(pooled(features, box))
            ys.append(CLASSES.index(NAMES[kind]))
    return np.array(xs), np.array(ys)


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def fit(x, y, decay, steps=600, rate=0.05):
    """Softmax regression with every class counting the same, by Adam on all examples."""
    weight = (len(y) / len(CLASSES) / np.bincount(y, minlength=len(CLASSES)))[y]
    target, w = np.eye(len(CLASSES))[y], np.zeros((x.shape[1] + 1, len(CLASSES)))
    x = np.c_[x, np.ones(len(x))]
    m, v = np.zeros_like(w), np.zeros_like(w)
    for k in range(1, steps + 1):
        g = x.T @ ((softmax(x @ w) - target) * weight[:, None]) / len(y)
        g[:-1] += decay * w[:-1]
        m, v = 0.9 * m + 0.1 * g, 0.999 * v + 0.001 * g * g
        w -= rate * (m / (1 - 0.9 ** k)) / (np.sqrt(v / (1 - 0.999 ** k)) + 1e-8)
    return w


def scores(p, y, sure):
    said, best = p.argmax(1), p.max(1)
    named = best >= sure
    return {"boxes": len(y), "right": round(float((said == y).mean()), 3),
            "right_averaged_over_types": round(float(np.mean(
                [(said[y == k] == k).mean() for k in range(len(CLASSES)) if (y == k).any()])), 3),
            "named": round(float(named.mean()), 3),
            "right_when_named": round(float((said == y)[named].mean()), 3) if named.any() else None,
            "table": {CLASSES[k]: {CLASSES[j]: int(((y == k) & (said == j)).sum())
                                   for j in range(len(CLASSES))} for k in range(len(CLASSES))}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()
    names = [n for n in sorted((p.stem for p in (t.DATA / "JPEGImages").glob("*.jpg")), key=int)
             if t.load_boxes(n)]
    parts = t.split_groups(names, t.group_copies(names), 0)
    data = {k: gather(parts[k]) for k in ("train", "val")}
    x, y = data["train"]
    mean, std = x.mean(0), x.std(0) + 1e-6
    best = None
    for decay in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3):
        w = fit((x - mean) / std, y, decay)
        vx, vy = data["val"]
        p = softmax((vx - mean) / std @ w[:-1] + w[-1])
        s = scores(p, vy, 0)
        print(decay, s["right"], s["right_averaged_over_types"], flush=True)
        if best is None or s["right_averaged_over_types"] > best[0]:
            best = s["right_averaged_over_types"], decay, w, p
    _, decay, w, p = best
    sure = next((c for c in np.arange(0.3, 1.0, 0.05)
                 if (p.max(1) >= c).sum() > 20
                 and (p.argmax(1) == vy)[p.max(1) >= c].mean() >= SURE_RIGHT), 0.95)
    tx, ty = gather(parts["test"])
    out = {"classes": CLASSES, "decay": decay, "sure": round(float(sure), 2),
           "validation": scores(p, vy, sure),
           "test": scores(softmax((tx - mean) / std @ w[:-1] + w[-1]), ty, sure)}
    print(json.dumps(out, indent=1))
    if args.save:
        np.savez_compressed(OUT, mean=mean.astype(np.float32), std=std.astype(np.float32),
                            w=w.astype(np.float32), sure=np.float32(sure), classes=np.array(CLASSES))
        OUT.with_suffix(".json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
