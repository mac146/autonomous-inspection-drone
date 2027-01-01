# The safety limiter in C++

Two functions from the cockpit, rewritten in C++17:

- `limit_velocity`: the last check on every command. It slows the drone near turbines and fences.
- `route_around`: the next point to steer for when a turbine is in the way.

The cockpit still flies the Python versions. This is a measured, proven-equal port to learn from.

## Build and check (in WSL)

    cmake -S cpp -B cpp/build && cmake --build cpp/build
    python3 -m pytest tests/test_cpp_control.py
    python3 cpp/bench.py

Without the build, the tests skip themselves. GitHub builds it on every push and sets `FAIL_IF_SKIPPED=1`,
which makes a missing build a failure.

## Was it worth it?

Microseconds per call with 12 turbines, second of two runs, on a laptop that was also running the
simulator. The control loop has **50,000 us** per tick.

| called from Python | Python median / p99 / worst | C++ median / p99 / worst |
|---|---|---|
| `limit_velocity` | 7.5 / 27 / 699 | 3.5 / 14 / 152 |
| `route_around`, random trips | 167 / 1,428 / 11,271 | 7.9 / 41 / 3,743 |
| `route_around`, turbine in the way | 620 / 2,212 / 8,957 | 10 / 44 / 586 |

| inside C++ only | median / p99 / worst |
|---|---|
| `limit_velocity` | 0.19 / 0.45 / 79 |
| `route_around`, random trips | 3.0 / 22 / 3,664 |
| `route_around`, turbine in the way | 5.8 / 15 / 2,958 |

**For this drone, no.** Python's slow 1% of route searches takes under 5% of a tick, so the drone
would fly the same. It would matter on a much weaker onboard computer, or in a loop running at
400 Hz or more, where a tick is 2,500 us and Python's slow cases no longer fit.

Two lessons in the table:

- **Crossing the border costs more than the work.** `limit_velocity` takes 0.2 us in C++ but 3.5 us
  from Python: the rest is copying numbers in and out through ctypes. Port a big piece of work,
  not a tiny function called often.
- **Look at p99 and worst, not the average.** A control loop fails on its slowest tick.

## How it is put together

| File | Job |
|---|---|
| `src/flight_safety.hpp`, `.cpp` | The maths. Knows nothing about Python. |
| `src/c_api.cpp` | The door: two C functions that check their input. |
| `flight_safety.py` | The Python side of the door. |
| `src/bench.cpp`, `bench.py` | Timing. |
| `../tests/test_cpp_control.py` | Proof that both versions agree. |

**Why a C interface?** C++ compilers disagree on how names, classes and exceptions look in a binary.
Plain C functions with plain structs look the same to everyone, so Python needs no extra package.
The price is that the struct is described twice, and a mismatch would be read as garbage. The
`static_assert` lines check the C++ size; the tests catch a wrong order.

**Who owns the memory?** Python does, all of it. `SafetyLimits` makes its buffers once and C++ only
borrows pointers to them during a call. C++ keeps nothing and frees nothing, so it cannot leak or
use memory that has gone. Two consequences: one `SafetyLimits` object per thread, and the turbine
count is checked before each call, because C++ trusts the length it is given.

**Why no allocation?** `new` usually takes nanoseconds, but sometimes it has to lock or ask the
operating system for memory, and you cannot predict when. Here a path has at most five points, so a
`std::array` on the stack is enough. `bench.cpp` replaces `operator new` with one that counts, and
the count is 0.

**What bounds the time?** Every loop has a limit: at most 40 candidate paths (4 + 12 + 24), each
checked every 0.4 m. So time grows with distance, which is why the door refuses anything over 10 km.
A bound in the code is still not a guaranteed time: the "worst" column is mostly the operating
system pausing the program. A hard guarantee needs a real-time kernel or a flight controller.

**Why not `-ffast-math`?** It lets the compiler reorder sums and assume NaN never happens. That is a
bad trade in safety code, and results would no longer match Python.

**What about NaN?** Here the two versions differ on purpose. Given a speed that is not a number, the
Python `limit_velocity` returns the largest speed the fence allows (67.5 m/s from the pad, in a
test), because every comparison with NaN is false. The C++ door refuses it and returns zero speed.

## How equal is equal?

60,000 random cases, including inside no-fly areas, exactly on fences and with overlapping turbines.
Speeds and routes agree within 1e-9; the largest speed difference in a separate 20,000 was 4e-15.
Changing one constant slightly (4.0 to 3.9) made the test fail, as it should.

There is one real exception. If the drone is exactly in line with a turbine, left and right are
equally long, and the last rounded digit decides. In 14 of 500 such cases C++ went the other way.
Both are correct, and the test checks that the lengths really are equal.

Not covered: other processors, and flying with it.

## Try it yourself

1. Change a `<` to `<=` in `limit_velocity`. Does a test notice? Should it?
2. Make `is_open` exact: compute the distance from a segment to a capsule instead of sampling every
   0.4 m. Which tests fail, and which version is right?
3. Build with `-fsanitize=address,undefined` and pass one turbine too few. What does it report?
