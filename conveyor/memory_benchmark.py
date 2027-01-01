"""Does remembering earlier flights help? Same conveyors, five flights, with and without.

Between flights some healthy rollers start to fail and nobody repairs anything; glare is
different every time (another hour of the day).

    python -m conveyor.memory_benchmark
"""
from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from conveyor.belief import Beliefs
from conveyor.memory import after_time
from conveyor.policies import active, spare_seconds
from conveyor.site import World, make_conveyor

FLIGHTS, APPEAR = 5, 0.005


def history(seed):
    """Value of the report on each flight: [[without memory], [with memory]]."""
    world, rng = World(), np.random.default_rng([seed, 23])
    days = [make_conveyor(seed * 100 + 50_000 + k) for k in range(FLIGHTS)]
    for before, now in zip(days, days[1:]):
        starts = ~before.fault & (rng.random(len(now)) < APPEAR)
        hot = world.fault_median * np.exp(rng.normal(0, world.fault_spread, len(now)))
        now.fault = before.fault | starts
        now.heat = np.where(starts, hot, before.heat)
    out, budget = [], spare_seconds(len(days[0]))
    fresh = Beliefs(1).temperatures()[0]
    for remember in (False, True):
        memory, values = None, []
        for day in days:
            day.rng = np.random.default_rng([seed, 31])      # the same noise for both
            beliefs = []
            values.append(active(day, budget, memory=memory, beliefs_out=beliefs))
            memory = after_time(beliefs[0].temperatures(), fresh, APPEAR) if remember else None
        out.append(values)
    return out


def main():
    with Pool(2) as pool:
        rows = pool.map(history, range(40), 2)
    value = np.array([[[f["value"] for f in way] for way in r] for r in rows])
    rng, result = np.random.default_rng(0), []
    for k in range(FLIGHTS):
        gain = value[:, 1, k] - value[:, 0, k]
        low, high = np.percentile(gain[rng.integers(0, len(gain), (4000, len(gain)))].mean(1), [2.5, 97.5])

        def total(way, key):
            return sum(r[way][k][key] for r in rows)
        result.append({"flight": k + 1,
                       "found_without": round(total(0, "found") / total(0, "faults"), 3),
                       "found_with": round(total(1, "found") / total(1, "faults"), 3),
                       "false_alarms_without": total(0, "false_alarms") / len(rows),
                       "false_alarms_with": total(1, "false_alarms") / len(rows),
                       "value_gain_95": [round(float(low), 2), round(float(high), 2)]})
        print(result[-1], flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results/conveyor_memory.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
