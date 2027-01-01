# AI brain vs hard rules — does a decision model beat fixed rules?

This is the core question of the project (PRD §6). We compare three decision engines
that choose the drone's next *high-level action* (investigate / continue / revisit /
skip / pause / return), under an identical deterministic safety layer:

| engine | what it is |
|---|---|
| `rule_based` | hard rules: fixed thresholds on confidence (0.75 / 0.45) and battery (20%) |
| `ai_heuristic` | a small hand-written "AI" policy that weighs battery + distance + confidence |
| `jev` | **TypeSafe AI "System One"** (the *Jev* classifier), a hosted decision model |

## Method

- Every engine runs the **same routes**, the **same perception noise**, and the **same
  safety layer**. Each decision is scored against ground truth; results are **averaged
  over 3 seeds**. Reproducible.
- The AI model runs **asynchronously** (its ~1–2 s latency never stalls the control/
  safety loop) with retry-on-failure, so numbers reflect its *decisions*, not network
  blips. The deterministic safety layer validates every decision regardless.
- Reproduce: `AI_PROVIDER=typesafe python run_comparison.py` → `results/comparison_ai_vs_rules.json`.

## Results (averaged over seeds 1, 7, 13)

### 1. Pipeline — clear-cut cases (baseline)
| metric | better | rule_based | ai_heuristic | **jev** |
|---|---|---|---|---|
| Anomalies correctly investigated | ↑ | 0.48 | 0.71 | **0.71** |
| Anomalies missed (sensor floor) | ↓ | 0.29 | 0.29 | 0.29 |
| False investigations | ↓ | **0** | 0.67 | 2.0 |
| Unnecessary revisits | ↓ | 2.33 | 1.67 | **0.33** |
| Completed route | ↑ | 1.0 | 1.0 | 1.0 |

Both AI engines catch far more anomalies than hard rules (71% vs 48%) — the rules'
fixed 0.75 threshold makes them *revisit* instead of *investigate* real anomalies
detected at borderline 0.60–0.74 confidence. The cost: the AI is **less precise**
(more false investigations). The 29% "missed" is the sensor's false-negative floor,
identical for all — no engine can investigate what it was never shown.

### 2. Tight battery + priority — limited budget, high-value targets placed late
| metric | better | rule_based | ai_heuristic | **jev** |
|---|---|---|---|---|
| **HIGH-priority anomalies caught** | ↑ | 0.0 | 0.0 | **0.33** |
| Battery used (%) | ↓ | 33.3 | 42.0 | **32.7** |

**Clear AI win.** Hard rules and the heuristic investigate greedily, drain, and return
before reaching the late high-priority defects — catching **0%** of them. Jev **skips
low-priority targets to budget battery**, reaches the high-priority ones, and catches
**33%** of them — while spending *less* battery overall.

### 3. Revisit memory — the route passes the same assets twice
| metric | better | rule_based | ai_heuristic | **jev** |
|---|---|---|---|---|
| **Re-inspected a known defect** | ↓ | 0.33 | 1.00 | **0** |
| Battery used (%) | ↓ | 31.0 | 33.7 | **30.7** |

**Clear AI win.** Jev reads `previous_inspection_results` and re-inspects an
already-confirmed defect **0 times**; the history-blind heuristic wastes a full
re-inspection every run.

## Conclusion (no winner is asserted — the PRD's stance)

The AI brain is **not** universally better — it earns its keep exactly where decisions
need **context that fixed logic can't encode**:

- **Memory** (don't re-inspect what you already confirmed) → clear win.
- **Priority + budget trade-offs** (conserve for what matters) → clear win.
- **Borderline judgement** (investigate a 0.7-confidence real defect) → higher recall.

Against that, the AI costs **precision** (more false investigations on clear cases),
**latency** (~1 s vs ~0 ms), and a **reliability dependency** (a hosted API can fail —
which is exactly why the deterministic safety layer is never bypassed). For simple,
clear-cut inspection, a cheap deterministic policy is competitive and more predictable.

**Takeaway:** use an AI decision layer where context and trade-offs dominate; keep
deterministic rules + an un-bypassable safety layer for everything else.

---

## Update: wind farm with real flight energy

`run_flight_comparison.py` charges each action the energy measured from the RotorPy
flight model, instead of a made-up cost. `budget_planner` is a new local, deterministic
engine that sets energy aside for the high-priority turbines still ahead.

| metric | better | rule_based | ai_heuristic | **budget_planner** |
|---|---|---|---|---|
| High-priority defects caught, fixed layout (5 seeds) | ↑ | 0.93 | 0.53 | **1.00** |
| High-priority defects caught, 200 random layouts | ↑ | 0.48 | 0.76 | **0.84** |
| All correct investigations, random layouts | ↑ | 2.45 | **3.81** | 3.13 |
| False investigations, random layouts | ↓ | **0.14** | 0.48 | 0.33 |
| Missed anomalies, random layouts | ↓ | **0.83** | 1.15 | 2.05 |
| Finished the route, random layouts | ↑ | 0.91 | 0.54 | **1.00** |

On the same random layouts, `budget_planner` beats the rules on high-priority catches by
0.36 (95% interval 0.31 to 0.41).

How to read this:

- **The gain comes from planning energy, not from "AI".** The best engine here is a short
  deterministic planner. A hosted model has to beat it, not just the simple rules.
- **It has a cost.** It deliberately skips lower-priority defects, so it misses more overall.
- **The fixed layout was misleading.** There, the older heuristic looked worse than the
  rules; on random layouts it is better. Prefer the random-layout numbers.
- **Jev ties with the planner, on a small test.** On 10 random layouts (each engine flew the same
  ones) Jev caught 0.796 of high-priority defects, as did `budget_planner`; the older heuristic
  caught 0.741 and the rules 0.426. On the fixed layout Jev caught 0.867 and the planner 1.0. Ten
  layouts cannot separate close engines: Jev's lead over the rules is somewhere between 0.13 and
  0.63. This run did not record failed model calls. Its total time rules out more than a few, and
  later runs report them. Repeat with `AI_PROVIDER=typesafe python run_flight_comparison.py`
  (about 180 paid calls).
- **So far a hosted model has not earned its cost here:** the planner matches it, and runs on the
  drone for free without a network.
- Detection noise is assumed (15% missed, 10% false alarms), not measured.

## Where Jev does help: reading maintenance notes before takeoff

The planner understands numbers and a priority label, not text. Here a reader turns each
turbine's maintenance note into "urgent" or "not urgent" before takeoff, and the free planner
flies with that. Jev is not called in the air. **The notes are synthetic: we wrote them.**

Both readers were developed on 50 notes, frozen, then scored once on 170 held-out notes:

| | all notes right | urgent notes caught | calm notes wrongly flagged |
|---|---|---|---|
| Free keyword reader | 79% | 66% | 12% |
| **Jev** | **100%** | **100%** | **0%** |

Effect on 12,000 simulated flights (random 12-turbine farms, one battery):

| urgency comes from | serious defects looked at closely | Jev's lead (95% interval) |
|---|---|---|
| Label right for 60% of turbines | 61% | +23 points (16 to 30) |
| Free keyword reader | 72% | **+12 points (6 to 18)** |
| Label right for 80% (our assumption) | 74% | +10 points (4 to 15) |
| Label right for 90% | 79% | +5 points (2 to 9) |
| **Jev** | **83%** | |
| True urgency (upper bound) | 83% | 0 |

How to read this:

- **Jev helps when priority labels are wrong or missing and the truth is in the notes.** With
  labels that are already right, it adds nothing.
- **The gap is in difficult wording.** On plainly worded urgent notes the keyword reader got 16 of
  17. On hedged, indirect or mixed ones it got 29 of 51.
- **100% is flattering.** We wrote clear-cut notes and decided the right answers ourselves. Real
  notes are messier, full of jargon, often in other languages, and experts disagree on them.
  Real, expert-labelled notes are needed before claiming this for a real farm.
- **The keyword reader is the only free reader tested.** It scored 100% on the 50 notes it was
  built on, so it was overfitted. A small model running locally might match Jev.
- How often labels are wrong on real farms is not known here.
- All 170 held-out notes were answered without a failed call; the median reply took 0.3 s. The
  whole study used 225 calls. Cost per call was not measured.

Replies are saved, so `python -m benchmarking.notes_benchmark test --jev` repeats this for free.
