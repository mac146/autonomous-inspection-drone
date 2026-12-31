"""OpenRouter-backed decision model for the AIModelAdapter.

Provides `make_openrouter_model(...) -> model_fn`, where `model_fn(payload) -> JSON`
asks a hosted LLM to choose one high-level inspection action (the same JSON contract
AIModelAdapter expects). The API key is read at call time from a .env file (default:
the endgame project's) and is never logged.

    from decision_engine.ai_adapter import AIModelAdapter
    from decision_engine.openrouter_model import make_openrouter_model
    engine = AIModelAdapter(make_openrouter_model("deepseek/deepseek-v4-flash"),
                            timeout_s=16.0)
"""
from __future__ import annotations

import json
import os
import urllib.request

from decision_engine.types import Action

ACTIONS = [a.value for a in Action]
DEFAULT_BASE = "https://openrouter.ai/api/v1"

# Project root (two levels up from decision_engine/openrouter_model.py).
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _env_file_candidates(explicit=None):
    """.env files to search for keys (no hardcoded personal paths): an explicit
    path, then $DRONE_AI_ENV, then a .env in the project root."""
    paths = []
    if explicit:
        paths.append(explicit)
    if os.environ.get("DRONE_AI_ENV"):
        paths.append(os.environ["DRONE_AI_ENV"])
    paths.append(os.path.join(_PROJECT_ROOT, ".env"))
    return paths


def get_secret(name, env_path=None, default=None):
    """Resolve a key/config value: environment variable first, then a .env file."""
    val = os.environ.get(name)
    if val:
        return val
    for p in _env_file_candidates(env_path):
        val = _read_env_value(p, name)
        if val:
            return val
    return default

_SYSTEM = (
    "You are the decision layer of an autonomous industrial-inspection drone. "
    "Given the drone STATE and the latest perception OBSERVATION, choose exactly one "
    "high-level action. You never issue raw flight or motor commands; a separate "
    "deterministic safety layer validates your choice. Weigh battery, distance and "
    "detection confidence holistically, not just a single threshold.\n"
    "Allowed actions: " + ", ".join(ACTIONS) + ".\n"
    "Respond with ONLY a JSON object, no prose:\n"
    '{"decision": "<one allowed action>", "reason": "<short>", '
    '"confidence": <number 0..1>, "target_id": <string or null>}'
)


def _read_env_value(path: str, key: str):
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                if k.strip() == key:
                    return v.strip().strip('"').strip("'")
    except OSError:
        return None
    return None


def _load_credentials(env_path=None):
    key = get_secret("OPENROUTER_API_KEY", env_path)
    base = get_secret("OPENROUTER_BASE_URL", env_path, DEFAULT_BASE)
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY not set. Export it, or add it to a .env file "
            "(see .env.example), or point $DRONE_AI_ENV at a .env.")
    return key, base.rstrip("/")


def _extract_json(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text[:4].lower() == "json":
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        return text[start:end + 1]
    return text


def make_openrouter_model(model: str = "deepseek/deepseek-v4-flash",
                          env_path=None,
                          temperature: float = 0.0,
                          http_timeout: float = 15.0):
    """Build a model_fn bound to an OpenRouter model. Credentials loaded once here."""
    key, base = _load_credentials(env_path)
    url = f"{base}/chat/completions"

    def model_fn(payload: dict) -> str:
        body = {
            "model": model,
            "temperature": temperature,
            "max_tokens": 200,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": json.dumps(payload)},
            ],
        }
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), method="POST")
        req.add_header("Authorization", f"Bearer {key}")
        req.add_header("Content-Type", "application/json")
        req.add_header("X-Title", "autonomous-inspection-drone")
        with urllib.request.urlopen(req, timeout=http_timeout) as resp:
            out = json.loads(resp.read().decode("utf-8"))
        content = (out.get("choices") or [{}])[0].get("message", {}).get("content")
        if not content:
            raise RuntimeError("empty content from model")
        return _extract_json(content)

    return model_fn
