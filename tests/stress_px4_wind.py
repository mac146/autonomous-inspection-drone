"""Hover PX4 while the wind changes hundreds of times a second, with and without our fix.

PX4 used to freeze in about one gusty flight in ten (see Px4Link._stop_saving). Changing the
wind far more often than a flight does makes that quick to see. Needs PX4, not run by pytest.

    ~/venv-drone/bin/python tests/stress_px4_wind.py --slots 1 2
"""
import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from simulation.cockpit.px4_link import Px4Link

FROZEN_S = 3.0          # no news from the simulated drone for this long


class SavingLink(Px4Link):
    """As before the fix: PX4 saves its settings in flight."""

    def _stop_saving(self):
        pass


def hover(slot, old, rate, seconds):
    link = (SavingLink if old else Px4Link)(slot)
    settings = Path(link.folder) / "parameters.bson"

    def saved():
        return settings.stat().st_mtime_ns if settings.exists() else 0
    out = dict(version="old" if old else "new", slot=slot, wind_changes=0, saves=0)
    try:
        if not link.wait_ready() or not link.arm():
            return dict(out, error="PX4 not ready")
        link.set_velocity(0, 0, 1.0)
        start, saved_at = time.monotonic(), saved()
        frozen = None
        while frozen is None and time.monotonic() - start < seconds:
            if link.estimate[0][2] > 8:
                link.set_velocity(0, 0, 0)
            n = out["wind_changes"] = out["wind_changes"] + 1
            link.set_wind(3 + n % 100 / 100, n % 77 / 77)
            now, changed = time.monotonic(), saved()
            out["saves"] += changed != saved_at
            saved_at = changed
            if now - link.truth_at > FROZEN_S and now - link.estimate_at > FROZEN_S:
                frozen = round(link.truth_at - start, 1)
            time.sleep(1 / rate)
        log = Path(link.log.name).read_text(errors="replace")
        return dict(out, froze_at_s=frozen, seconds=round(time.monotonic() - start, 1),
                    height_m=round(link.truth[0][2], 1), process_alive=link.proc.poll() is None,
                    failed_saves=log.count("parameter export to"),
                    errors=[line for line in log.splitlines() if line.startswith("ERROR")][:4])
    finally:
        link.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--runs", type=int, default=3, help="of each version in each slot")
    ap.add_argument("--rate", type=float, default=200.0, help="wind changes per second; a flight has 2")
    ap.add_argument("--seconds", type=float, default=60.0)
    args = ap.parse_args()

    def one(slot):
        for k in range(2 * args.runs):  # old and new take turns, so both see the same machine load
            old = (k + slot) % 2 == 0
            with get_context("spawn").Pool(1) as worker:
                print(json.dumps(worker.apply(hover, (slot, old, args.rate, args.seconds))), flush=True)
            time.sleep(1.0)
    with ThreadPoolExecutor(len(args.slots)) as pool:
        list(pool.map(one, args.slots))


if __name__ == "__main__":
    main()
