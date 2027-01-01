"""Score the policies on conveyors none of them was tuned on.

    python -m conveyor.benchmark                 about three minutes

Also repeats the test with a true world that differs from what the drone assumes: a method
that only works when its assumptions are exactly right is not worth much.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # the processes already share the cores
import numpy as np

from conveyor.policies import POLICIES, spare_seconds
from conveyor.site import PASSES, World, make_conveyor

TUNE_SEEDS = range(10_000, 10_040)
# Degrees above the median roller, see policies.compare.
TUNED = {"fixed": {"hot": np.arange(1, 18, 1.0)},
         "threshold": {"hot": np.arange(1, 26, 4.0), "sure": np.arange(3, 16, 2.0)},
         "hottest": {"hot": np.arange(1, 14, 2.0), "sure": np.arange(3, 16, 2.0)}}
WORLDS = {
    "as assumed": World(),
    "fainter faults": World(fault_median=14.0),
    "twice the glare": World(glare_rate=0.12),
    "fewer faults": World(fault_rate=0.02),
    "warmer healthy rollers": World(healthy_mean=6.0, healthy_sd=3.0),
}


def run(job):
    name, seed, length, world, settings, view = job
    conveyor = make_conveyor(seed, length, world)
    return POLICIES[name](conveyor, spare_seconds(len(conveyor)),
                          fly_past=PASSES[view], **settings)


def tune(pool, length, view):
    """Best settings for the simple rivals, on their own set of conveyors."""
    best = {}
    for name, options in TUNED.items():
        grid = [dict(zip(options, map(float, v))) for v in itertools.product(*options.values())]
        jobs = [(name, s, length, World(), g, view) for g in grid for s in TUNE_SEEDS]
        values = np.array([r["value"] for r in pool.map(run, jobs, 40)]).reshape(len(grid), -1)
        best[name] = grid[int(values.mean(1).argmax())]
    return best


def summarise(rows, rng):
    value = {n: np.array([r["value"] for r in rs]) for n, rs in rows.items()}
    picks = rng.integers(0, len(value["active"]), (4000, len(value["active"])))
    out = {}
    for n, rs in rows.items():
        lead = (value["active"] - value[n])[picks].mean(1)
        out[n] = {"faults_found": round(sum(r["found"] for r in rs) / sum(r["faults"] for r in rs), 3),
                  "value": round(float(value[n].mean()), 2),
                  "active_leads_by_95": [round(float(v), 2) for v in np.percentile(lead, [2.5, 97.5])]}
        out[n]["false_alarms_per_flight"] = round(sum(r["false_alarms"] for r in rs) / len(rs), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conveyors", type=int, default=60)
    ap.add_argument("--length", type=float, default=1500.0)
    ap.add_argument("--view", choices=PASSES, default="8 m", help="how near it flies past")
    ap.add_argument("--first-seed", type=int, default=20_000, help="of the conveyors scored")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", default="results/conveyor_benchmark.json")
    args = ap.parse_args()
    seeds, rng = range(args.first_seed, args.first_seed + args.conveyors), np.random.default_rng(0)
    result = {"conveyors": args.conveyors, "first_seed": args.first_seed,
              "length_m": args.length, "view": args.view}
    with Pool(args.workers) as pool:
        settings = result["tuned"] = tune(pool, args.length, args.view)
        for label, world in WORLDS.items():
            jobs = [(n, s, args.length, world, settings.get(n, {}), args.view)
                    for n in POLICIES for s in seeds]
            flat = pool.map(run, jobs, 5)
            k = args.conveyors
            rows = {n: flat[i * k:(i + 1) * k] for i, n in enumerate(POLICIES)}
            result[label] = summarise(rows, rng)
            print(f"\n{label}")
            for n, r in result[label].items():
                print(f"  {n:14} found {r['faults_found']:.0%}  false alarms "
                      f"{r['false_alarms_per_flight']:5.1f}  value {r['value']:5.1f}  "
                      f"active leads by {r['active_leads_by_95']}", flush=True)
    print("\ntuned:", settings)
    Path(args.out).parent.mkdir(exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
