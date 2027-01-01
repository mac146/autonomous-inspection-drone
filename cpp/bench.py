"""Time the Python and C++ versions as the cockpit would call them, ctypes included.

    python3 cpp/bench.py        (about 20 s, after building; see README.md)
"""
import random
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cpp.flight_safety import SafetyLimits
from simulation.cockpit.control import limit_velocity
from simulation.cockpit.geometry import route_around
from simulation.cockpit.layout import farm_site

CALLS, TICK_US = 20_000, 50_000


def measure(name, call, inputs):
    call(*inputs[0])
    times = []
    for args in inputs:
        start = time.perf_counter_ns()
        call(*args)
        times.append((time.perf_counter_ns() - start) / 1e3)
    times.sort()
    print(f"{name:34} median {times[len(times) // 2]:7.2f}  p99 {times[len(times) * 99 // 100]:7.2f}"
          f"  worst {times[-1]:8.1f} us   p99 is {times[len(times) * 99 // 100] / TICK_US:.3%} of a tick")


def main():
    site, rng = farm_site(), random.Random(1)
    farm, safety = site.turbines, SafetyLimits(12, site.fence_x, site.fence_y)

    def place():
        return rng.uniform(-15, 173), rng.uniform(-65, 65), rng.uniform(0.35, 30)
    speeds = [(place(), tuple(rng.uniform(-5, 5) for _ in range(3)), farm) for _ in range(CALLS)]
    trips = [(place(), place(), farm) for _ in range(CALLS)]
    hard = [((11.0, 0.0, 22.0), (173.0, 0.0, 22.0), farm)] * (CALLS // 10)
    print(f"Called from Python, 12 turbines; one control tick is {TICK_US} us")
    for name, python, cpp, inputs in (
            ("limit_velocity", lambda p, v, t: limit_velocity(p, v, t, site.fence_x, site.fence_y),
             safety.limit_velocity, speeds),
            ("route_around, random trips", route_around, safety.route_around, trips),
            ("route_around, turbine in the way", route_around, safety.route_around, hard)):
        measure(f"Python {name}", python, inputs)
        measure(f"C++    {name}", cpp, inputs)
    print(flush=True)
    subprocess.run([Path(__file__).parent / "build" / "bench"], check=True)


if __name__ == "__main__":
    main()
