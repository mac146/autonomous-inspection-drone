"""AI decision-model adapter (PRD sections 3.3 approach B, 9, 10).

Wraps a *replaceable* model callable with a fixed JSON contract:
    model_fn(payload: dict) -> JSON string (or dict)
where payload = {"state": <state dict>, "observation": <obs dict>} and the response
is {"decision", "reason", "confidence", "target_id"}.

The adapter enforces an inference timeout and rejects invalid JSON / missing or
unknown decisions by raising ModelError, so the caller (and the deterministic safety
layer) can fall back. A default local heuristic model ships so the system runs with
no external model and no paid API — swap `model_fn` for a real local model/LLM.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout

from decision_engine.interface import DecisionEngine
from decision_engine.types import Decision, ACTION_NAMES
from environment_state.state import EnvironmentState
from perception.observation import Observation


class ModelError(Exception):
    """Raised when the model times out or returns an unusable response."""


def default_local_model(payload: dict) -> str:
    """Stand-in 'AI' policy: cost-aware and holistic (weighs battery + distance, not
    just a confidence threshold). Deterministic. Replace with a real model adapter
    that honours the same JSON contract.
    """
    obs = payload["observation"]
    st = payload["state"]
    battery = st["battery"]
    conf = obs["confidence"]
    detected = obs["anomaly_detected"]
    dist = obs["distance"]
    tid = obs.get("target_id")

    if battery <= 15:
        d = {"decision": "RETURN_TO_BASE", "reason": "Battery critical.",
             "confidence": 1.0, "target_id": tid}
    elif detected and conf >= 0.60 and battery > 25:
        d = {"decision": "INVESTIGATE_ANOMALY",
             "reason": "Likely anomaly worth the battery cost.",
             "confidence": round(conf, 2), "target_id": tid}
    elif detected and 0.40 <= conf < 0.60 and dist <= 4.0 and battery > 35:
        d = {"decision": "REVISIT_LOCATION",
             "reason": "Borderline detection; a second look is cheap here.",
             "confidence": round(conf, 2), "target_id": tid}
    elif detected and conf < 0.40:
        d = {"decision": "CONTINUE_INSPECTION",
             "reason": "Weak signal; not worth diverting.",
             "confidence": round(1 - conf, 2), "target_id": tid}
    else:
        d = {"decision": "CONTINUE_INSPECTION", "reason": "Nominal section.",
             "confidence": 0.70, "target_id": tid}
    return json.dumps(d)


class AIModelAdapter(DecisionEngine):
    name = "ai_model"

    def __init__(self, model_fn=default_local_model, timeout_s: float = 1.0):
        self.model_fn = model_fn
        self.timeout_s = timeout_s
        self._pool = ThreadPoolExecutor(max_workers=1)

    def _call_model(self, payload: dict):
        future = self._pool.submit(self.model_fn, payload)
        try:
            return future.result(timeout=self.timeout_s)
        except FutureTimeout:
            raise ModelError("model inference timed out")

    def decide(self, state: EnvironmentState, obs: Observation) -> Decision:
        payload = {"state": state.to_dict(), "observation": obs.to_dict()}
        raw = self._call_model(payload)

        if isinstance(raw, dict):
            data = raw
        else:
            try:
                data = json.loads(raw)
            except (ValueError, TypeError) as exc:
                raise ModelError(f"invalid JSON from model: {exc}")

        if not isinstance(data, dict) or "decision" not in data:
            raise ModelError("model response missing 'decision'")
        if data["decision"] not in ACTION_NAMES:
            raise ModelError(f"unknown decision: {data['decision']!r}")
        return Decision.from_dict(data)
