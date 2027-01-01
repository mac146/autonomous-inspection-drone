# Where am I, without GPS?

Works out the path of a phone from its camera and motion sensors alone, in C++17. This is called
visual-inertial odometry. A drone needs it wherever GPS is blocked or jammed.

> **Proven on simulated recordings only.** The first three real ones (Redmi Note 8, 1 Jan 2027)
> could not be used: see "What the first real recordings showed". There is no real accuracy number yet.

## Try it (in WSL)

    sudo apt install cmake g++ libeigen3-dev libopencv-dev
    cmake -S cpp/odometry -B cpp/odometry/build && cmake --build cpp/odometry/build -j4
    ctest --test-dir cpp/odometry/build
    python3 -m pytest tests/test_odometry.py

    python3 -m phone.simulate --out recordings/practice      # a pretend recording, about 1 minute
    python3 -m phone.track recordings/practice               # writes track.csv and report.html

For a real recording: run `phone.bat`, hold the phone upright and **still for 5 seconds**, walk a loop,
stop where you began, stand still for a few seconds, then run `phone.track` on the new folder.

## The idea in one minute

| | Good at | Bad at |
|---|---|---|
| Motion sensors | every small, quick movement; real metres | small errors add up: metres off within seconds |
| Camera | never forgets: a wall stays where it is | cannot tell a small near thing from a big far one |

Each covers the other's weakness. The motion sensors **predict** where the phone is now. The
pictures then **correct** that prediction, and while doing so also correct the sensors.

## How it works, step by step

**1. Follow points** (`src/tracker.cpp`). Find about 180 corners in a picture and search for each in
the next one. Three checks remove bad matches: following it back must return to the start, it must
not be at the edge, and it must fit the one camera movement that explains most of the others.

**2. Start** (`Filter::start`). While the phone is still, the accelerometer feels only gravity, which
gives "up", and whatever the gyroscope reads is its own error. Position is zero and the first
viewing direction is called "forward", because nothing could tell us better.

**3. Predict** (`Filter::propagate`). Add up turn rates to get the rotation. Use it to turn the
acceleration into world axes, take off gravity, add up once for speed and again for position.

**4. Know how wrong you may be.** This is the real work of a Kalman filter. Next to the estimate it
keeps a table `p_`: how unsure each number is, and how the errors hang together. If the tilt is off,
gravity leaks into the speed, so tilt errors and speed errors are linked. Because the table knows,
correcting one later corrects the other too. `f` in `propagate` holds those links.

**5. Remember recent poses** (`Filter::remember_pose`). One picture says little. What counts is how
a point moved over the last 20 pictures (1.7 s). So the filter keeps those 20 poses, as unknowns.

**6. Learn from a point** (`src/landmark.cpp`, `Filter::equations_for`). When a point is lost from
view, or was seen in all 20 pictures:

  1. Find where in the world it must be, given the 20 poses (`triangulate`).
  2. Predict its pixel in each picture. The differences are the evidence.
  3. Find how each pixel would change if each unknown changed a little (`linearise`).
  4. Remove the point itself from the equations. We never cared where it was, and it would make the
     table huge. An orthogonal turn leaves the noise alone and puts the point in 3 equations, which
     are thrown away. This trick is what makes an MSCKF small and fast.
  5. Ask whether the evidence is believable given the filter's own uncertainty. If not, drop it.

**7. Correct** (`Filter::kalman_update`). Blend prediction and evidence, each weighted by how sure it
is. That is the whole Kalman filter, in about ten lines.

**8. Notice standing still** (`Filter::standing_still`). Then pictures say nothing new, but "speed is
zero" is very strong evidence. It needs calm sensors *and* a still picture: a drone in smooth flight
feels nothing either.

### Which error?

The most important idea in the code, and the easiest to miss. Nothing can tell this filter which way
north is, so it must never become sure of its heading. Older filters do, by accident: they compute
step 6.3 from slightly different estimates of the same pose, and the mismatch looks like evidence.

The cure is to measure errors in world axes, so that a rotation error turns the whole world about
its origin and carries position and speed along (see `apply_correction`). Then the first three
columns of `f` contain only gravity, no estimates, and the mismatch cannot arise. `test.cpp` checks
the heart of it: "turning the world changes nothing". The name for this is a right-invariant filter.

### Things about phones that had to be learned

Each of these, left out, made the filter far too sure of itself. They were found by switching the
simulated faults on one at a time and looking at NEES (below). Now each is one more unknown, and the
filter works it out while you walk:

| Unknown | Why |
|---|---|
| Clock difference | the picture's time and the sensors' time are not from the same source |
| Age of the turn rate | the recorder stores each acceleration with the newest turn rate, up to 17 ms older |
| Readout time | a phone reads its picture row by row, so the bottom is about 20 ms later than the top |
| Focal length, centre, bending | every lens is a bit different |
| Mounting | the camera and the sensor chip are not perfectly parallel |

## Settings

`phone_config` in `bindings.py` holds them all; `src/filter.hpp` explains each.

- **Axes.** Sensors: x right, y up, z out of the screen. Camera: x right, y down, z into the scene.
  `MOUNTS` turns one into the other for a phone held upright or on either side. `phone.track` finds
  out which from gravity; `--hold` overrides it. Upside down is not supported.
- **Focal length.** The default, 0.76 x the long side of the picture, is a typical main camera. The
  filter refines it and prints the result. If it settles far from the default, pass it next time with
  `--focal`. To measure it: photograph an A4 sheet (0.297 m long) straight on from 1 m with the
  recorder; focal = its length in pixels x 1 / 0.297.

## How good is it?

All on simulated walks whose seeds were fixed beforehand and never used to choose a setting. "Drift" is
the true error where the walk ended, as a share of the distance walked. Raw numbers:
`recorded_results/odometry_points.json` and `odometry_pictures.json`.

**From pictures**, all the way from JPEG files (20 walks of about 20 m, 640x1138 pixels):

| Drift, median | worst 10% above | worst | NEES | Walks lost |
|---|---|---|---|---|
| **0.64%** (13 cm) | 1.03% | 1.30% | 2.8 | 0 of 20 |

**From points without pictures**, which is quicker and allows many more questions (30 walks of about
19 m each; 20 for three laps):

| | Drift, median | worst 10% above | worst | NEES |
|---|---|---|---|---|
| Normal | 0.42% | 0.86% | 1.00% | 2.3 |
| Rates of a Redmi Note 8 | 0.47% | 0.85% | 1.18% | 2.7 |
| Three laps | 0.34% | 0.62% | 0.78% | 3.0 |
| 15% wrong points | 0.52% | 0.89% | 1.02% | 4.4 |
| Only 30 points | 0.51% | 1.03% | 1.46% | 1.2 |
| Focal 5% longer | 0.42% | 0.72% | 1.04% | 2.4 |
| Focal 5% longer, not learned | 3.83% | 4.48% | 4.66% | 166 |
| Focal 5% shorter | 0.47% | 0.79% | 0.99% | 2.3 |
| Focal 5% shorter, not learned | 4.66% | 5.23% | 6.22% | 128 |
| Clock 30 ms ahead | 0.42% | 0.83% | 0.97% | 2.3 |
| Clock 30 ms ahead, not learned | 1.54% | 3.14% | 3.82% | 31 |
| Clock 30 ms behind | 0.43% | 0.76% | 1.01% | 2.3 |
| Clock 30 ms behind, not learned | 1.51% | 2.98% | 4.70% | 27 |
| Learns nothing about the phone | 2.32% | 4.56% | 8.40% | 447 |
| Camera only, told every step length | 0.99% | 2.82% | 6.07% | - |
| Motion sensors only | 287.60% | 450.43% | 530.04% | 0.5 |

Read it like this:

- **The camera does the work, the motion sensors give it metres.** Alone, the sensors end about 55 m off
  after half a minute. Two pictures at a time give a fair path, but only because that method was told
  the true length of every step and the true focal length. The filter was told neither.
- **Learning about the phone is not a luxury.** With a 5% wrong focal length or a 30 ms clock error,
  learning makes the difference vanish; without it drift is 3.5 to 10 times larger.
- **NEES asks whether the filter is honest**: the squared error divided by the error it expected.
  Perfect is 3. Below is modest, far above is bragging. In the worst case above the
  squared error is over 100 times what it expected. At the end of a walk the heading alone scores about 2.5 where 1 is perfect, and
  9.2 after three laps: it is still somewhat too sure of its heading, by a factor of 1.6 and 3.

Three laps drift no more in percent than one, probably because loops cancel part of the error. A straight
line may be worse; that has not been measured.

## What the first real recordings showed

| Recording | Turning, at most | Pictures where almost nothing could be followed | Result |
|---|---|---|---|
| 1 | 228 degrees/s, phone lying flat | 34% | refused: unsure by up to 64 m |
| 2 | 343 degrees/s | 68% | refused: unsure by up to 355 m |
| 3 | 375 degrees/s | 76% | refused: unsure by up to 85 m |

- **A wrong path looks just like a right one**, so `phone.track` now shows none when the filter is
  unsure, most points contradict it, or the speed is impossible. Passing that check is no proof.
- The two clocks were nine days apart. `phone.track` now notices, and finds the shift by comparing
  how much the picture changes with how fast the phone turns. Newer recordings have one clock.
- Good news: in the calmer parts, the turning seen by the camera has the same sign as the
  gyroscope's about all three axes, and the same size to 4% around the viewing direction. (About the
  other two, walking moves the picture as well.) So the axes are right. Chrome also rounds the
  readings exactly as the simulator assumes.
- Real points are followed less exactly than simulated ones: 1 to 2 pixels off, not 0.4.

## What is missing

- **A good real recording.** Possible surprises: video stabilisation (it shifts pictures without
  telling anyone, which this cannot model), autofocus changing the focal length, people.
- **Quick turns.** The tracker looks for a point near where it was. The gyroscope knows how far the
  picture turned and could tell it where to look instead. That would help with turns, not with blur.
- **No memory of places.** It never notices it is back where it started, so errors only ever grow.
  That is the next step (loop closing).
- Sensor scale errors are simulated but not estimated.
- A start while moving works, but it guesses "down" and can be far off. The report says so.

## Files

| File | Job |
|---|---|
| `src/rotation.hpp` | Three small helpers for rotations |
| `src/imu.cpp` | Memory of motion readings |
| `src/landmark.cpp` | One point: where is it, what does it say? All the camera maths |
| `src/filter.cpp` | The filter. Read `add_picture` first: it is the table of contents |
| `src/tracker.cpp` | Follows points through pictures (the only part that needs OpenCV) |
| `src/c_api.cpp`, `bindings.py` | The door between C++ and Python |
| `src/test.cpp` | Checks every derivative against small real changes |
| `measure.py` | Marks it on simulated walks |
| `../../phone/simulate.py`, `../../phone/track.py` | The pretend phone; recording to report |
