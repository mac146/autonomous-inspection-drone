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
