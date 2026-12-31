"""TypeSafe AI "System One" (the "Jev" model) decision client for AIModelAdapter.

System One is a decision/classifier API, NOT a chat model: it answers named
questions about a state. We ask one `choice` question -> the drone's next action,
and map the answer onto the {decision, reason, confidence, target_id} JSON that
AIModelAdapter expects.

    POST {base}/v1/systemone
    body: {model, state, questions:{action:{type:"choice", instructions, criteria:{...}}}}
    resp: answers.action.choice / .confidence / .probabilities

    from decision_engine.ai_adapter import AIModelAdapter
    from decision_engine.typesafe_model import make_typesafe_model
    engine = AIModelAdapter(make_typesafe_model("jev-latest"), timeout_s=25.0)

The API key is read at call time from a .env file (default: endgame's) and never
logged.
"""
from __future__ import annotations

import json
import os
import time
import urllib.request

from decision_engine.openrouter_model import get_secret

# The 6 high-level actions, each with the criterion System One classifies against.
ACTIONS = {
    "CONTINUE_INSPECTION": "Keep inspecting along the route; nothing new worth diverting to now, or this target was already inspected (it appears in previous_inspection_results).",
    "INVESTIGATE_ANOMALY": "A credible, not-yet-inspected anomaly worth the battery; stop and inspect it closely.",
    "REVISIT_LOCATION": "A borderline or uncertain detection; go back for a second look.",
    "SKIP_LOW_PRIORITY_TARGET": "A low-priority or low-value target not worth the battery, especially when battery is limited; skip it to preserve battery for high-priority targets.",
    "PAUSE_INSPECTION": "Hold position; conditions require pausing the inspection.",
    "RETURN_TO_BASE": "Battery is low or the mission is complete; return to base.",
}

DEFAULT_BASE = "https://api.typesafe.ai"

_INSTRUCTIONS = (
    "You are the decision layer of an autonomous industrial-inspection drone. Given "
    "the drone's state and its latest perception observation, choose the single best "
    "high-level action. A deterministic safety layer validates the choice, and you "
    "never issue raw flight or motor commands. Decide holistically: "
    "(1) weigh battery, distance and detection confidence together, not one threshold; "
    "(2) battery is a budget -- when it is limited, SKIP low-priority or low-value "
    "targets so you can still reach and investigate HIGH-priority ones later; "
    "(3) do NOT re-investigate a target already in previous_inspection_results -- it is "
    "confirmed, so CONTINUE past it; "
    "(4) only INVESTIGATE a credible detection that is worth the battery."
)


def _load_credentials(env_path=None):
    key = get_secret("TYPESAFE_API_KEY", env_path)
    base = get_secret("TYPESAFE_BASE_URL", env_path, DEFAULT_BASE)
    if not key:
        raise RuntimeError(
            "TYPESAFE_API_KEY not set. Export it, or add it to a .env file "
            "(see .env.example), or point $DRONE_AI_ENV at a .env.")
    return key, base.rstrip("/")


def make_typesafe_model(model: str = "jev-latest", env_path=None,
                        http_timeout: float = 10.0, retries: int = 5):
    """Build a model_fn bound to TypeSafe System One. Credentials loaded once here.

    Retries transient failures (network, empty/invalid response) a few times so one
    network blip does not force the caller into a safety fallback.
    """
    key, base = _load_credentials(env_path)
    url = f"{base}/v1/systemone"
    body_template = {
        "model": model,
        "questions": {
            "action": {"type": "choice", "instructions": _INSTRUCTIONS, "criteria": ACTIONS},
        },
    }

    def model_fn(payload: dict) -> str:
        body = dict(body_template, state=payload)
        data = json.dumps(body).encode("utf-8")
        last_err = None
        for attempt in range(retries):
            try:
                req = urllib.request.Request(url, data=data, method="POST")
                req.add_header("Authorization", f"Bearer {key}")
                req.add_header("Content-Type", "application/json")
                with urllib.request.urlopen(req, timeout=http_timeout) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                ans = (out.get("answers") or {}).get("action") or {}
                choice = ans.get("choice")
                if choice not in ACTIONS:
                    raise RuntimeError(f"no valid choice: {choice!r}")
                conf = ans.get("confidence")
                tid = (payload.get("observation") or {}).get("target_id")
                conf_txt = f" (p={conf:.2f})" if isinstance(conf, (int, float)) else ""
                return json.dumps({
                    "decision": choice,
                    "reason": f"System One classified the situation as {choice}{conf_txt}.",
                    "confidence": float(conf) if isinstance(conf, (int, float)) else 0.8,
                    "target_id": tid,
                })
            except Exception as exc:                # network, empty, invalid
                last_err = exc
                time.sleep(0.4 * (attempt + 1))
        raise RuntimeError(f"System One failed after {retries} tries: {last_err}")

    return model_fn
