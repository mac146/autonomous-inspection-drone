"""Use free-text maintenance notes in flight planning.

Before takeoff a reader turns each turbine's note into "needs an urgent look" or not.
In flight the free BudgetPlannerEngine decides as usual, with that urgency in place of the
priority label. So no network is needed in the air.

    urgent = {id: reader(note) for id, note in notes.items()}
    engine = InformedPlanner(urgent, route=[ids in flying order])

Readers: `keyword_reader` (free, local) and `JevNoteReader` (hosted, paid).
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from decision_engine.budget_planner import BudgetPlannerEngine

# ---------------------------------------------------------------- free keyword reader
_DAMAGE = re.compile(
    r"crack|split|delaminat|erosion|eroded|corro|\brust|damage|lightning strike|strike\b|struck|"
    r"scorch|burn|hole\b|puncture|fract|broke|missing|bent\b|bulge|dent\b|loose|soft|dull sound|"
    r"fibre|laminate|open\b|opening|gap\b|lifting|torn|flak|peel|bond line|unusual|"
    r"vibrat|whistl|rattl|shak|shudder|imbalance|thump|daylight|turned by hand|under its neighbours|"
    r"noise|dropped|water", re.I)
_CLEARED = re.compile(
    r"\bno\b|\bnot? (?:show|find|a)\b|\bnone\b|\bnothing\b|neither|without|free of|undamaged|intact|"
    r"turned out|false alarm|traced to|rule[sd]? out|are fine|blades fine|all fine|is sound|"
    r"zero|could not find", re.I)
_REPAIRED = re.compile(
    r"repaired|fixed|ground out|laminated|signed off|retorqued|injected|replaced|renewed|rebuilt|"
    r"exchanged|filled|recoated|rewelded|closed|rectified|accepted|solved|new tape|passed|"
    r"is holding|treated|history", re.I)
_STILL_OPEN = re.compile(
    r"not (?:yet )?(?:repaired|fixed|scheduled|planned|confirmed|verified)|unrepaired|unchecked|"
    r"awaiting|waiting for|pending|needs? (?:repair|a closer|another)|to be repaired|still|"
    r"again|nobody|cause unknown|should not wait|new \w* ?crack|fresh split|recommend|"
    r"growing|deeper|look again|unsure|wasn't sure|verify", re.I)
_ELSEWHERE = re.compile(
    r"\broad\b|\bvan\b|\bgate\b|fence|office|landowner|kiosk|neighbouring|another operator|"
    r"\btrack\b|container|parking|visitor|lightning warning|printer|substation|invoice", re.I)
_MINOR = re.compile(r"cosmetic|scuff|dirt|insect|faded|grease streak|decal|paint\b|when convenient", re.I)


def keyword_reader(note: str) -> bool:
    """Flag a note if any sentence reports damage that nothing clears, repairs or relocates."""
    sentences = [s for s in re.split(r"(?<=[.!?:;])\s+", note) if s]
    for i, s in enumerate(sentences):
        if not _DAMAGE.search(s):
            continue
        after = " ".join(sentences[i:])              # repairs are often told one sentence later
        if _ELSEWHERE.search(s):
            continue
        if _STILL_OPEN.search(after):
            return True
        if _CLEARED.search(s) or _MINOR.search(s) or _REPAIRED.search(after) \
                or _CLEARED.search(after):
            continue
        return True
    return False


# ---------------------------------------------------------------- hosted reader
INSTRUCTIONS = (
    "You read the latest maintenance note for one wind turbine before an inspection drone "
    "takes off. The drone has battery for only a few close looks. Decide whether THIS turbine "
    "has a possible structural or safety problem that is still open. Judge the meaning, not "
    "the words: damage that was repaired and checked, ruled out, or is on something else does "
    "not count, and a worrying symptom counts even if no damage is named."
)
CRITERIA = {
    "URGENT": "An open sign of damage or a safety risk to the blades, tower, bolts or rotor: "
              "confirmed and not yet repaired, or suspected and not yet ruled out. Includes "
              "symptoms such as new noise, vibration or lost parts with no known cause, and "
              "repairs that failed or were never done.",
    "NOT_URGENT": "Nothing structural is open: routine service, damage ruled out, damage "
                  "repaired and accepted, dirt or cosmetic marks, or a problem with something "
                  "other than this turbine.",
}


class CallBudgetExceeded(RuntimeError):
    pass


class ServiceRefused(RuntimeError):
    """Key, billing or quota trouble: stop at once instead of retrying."""


class JevNoteReader:
    """Every HTTP attempt is counted in the cache file, so the cap holds across runs."""

    def __init__(self, cache_path, max_calls, model="jev-latest", timeout_s=10.0, send=None):
        self.path, self.max_calls, self.model, self.timeout_s = Path(cache_path), max_calls, model, timeout_s
        self.send = send or self._http
        self.lock = threading.Lock()
        self.data = (json.loads(self.path.read_text(encoding="utf8")) if self.path.exists()
                     else {"calls": 0, "failed_attempts": 0, "replies": {}})
        self._auth = None

    def _key(self, note):
        raw = json.dumps([self.model, INSTRUCTIONS, CRITERIA, note])
        return hashlib.sha256(raw.encode()).hexdigest()[:20]

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=1), encoding="utf8")
        for attempt in range(20):        # Windows virus scanners briefly lock new files
            try:
                return tmp.replace(self.path)
            except PermissionError:
                time.sleep(0.05 * (attempt + 1))
        raise OSError(f"cannot write {self.path}")

    def _http(self, body):
        if self._auth is None:
            from decision_engine.typesafe_model import _load_credentials
            self._auth = _load_credentials()
        key, base = self._auth
        req = urllib.request.Request(f"{base}/v1/systemone", data=json.dumps(body).encode(),
                                     method="POST", headers={"Authorization": f"Bearer {key}",
                                                             "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode())

    def ask(self, note):
        """{"choice", "confidence", "seconds"}, or None if the service failed twice."""
        key = self._key(note)
        if key in self.data["replies"]:
            return self.data["replies"][key]
        body = {"model": self.model, "state": {"maintenance_note": note},
                "questions": {"urgency": {"type": "choice", "instructions": INSTRUCTIONS,
                                          "criteria": CRITERIA}}}
        for _ in range(2):
            with self.lock:
                if self.data["calls"] >= self.max_calls:
                    raise CallBudgetExceeded(f"{self.max_calls} calls used")
                self.data["calls"] += 1
                self._save()
            start = time.perf_counter()
            try:
                answer = self.send(body)["answers"]["urgency"]
                if answer["choice"] not in CRITERIA:
                    raise ValueError("unknown choice")
            except urllib.error.HTTPError as exc:
                with self.lock:
                    self.data["failed_attempts"] += 1
                    self._save()
                if exc.code in (401, 402, 403, 429):
                    raise ServiceRefused(f"HTTP {exc.code}") from None
                continue
            except (OSError, ValueError, KeyError, TypeError):
                with self.lock:
                    self.data["failed_attempts"] += 1
                    self._save()
                continue
            reply = {"choice": answer["choice"], "confidence": answer.get("confidence"),
                     "seconds": round(time.perf_counter() - start, 3)}
            with self.lock:
                self.data["replies"][key] = reply
                self._save()
            return reply
        return None

    def __call__(self, note):
        """An unanswered note falls back to the free keyword reader."""
        reply = self.ask(note)
        return keyword_reader(note) if reply is None else reply["choice"] == "URGENT"


def read_notes(notes, reader="keywords", cache="results/jev_notes.json"):
    """{turbine: urgent?}, read before takeoff. Jev is asked once per note, never again."""
    if reader == "jev":
        ask = JevNoteReader(cache, max_calls=10 ** 9)
        ask.max_calls = ask.data["calls"] + 2 * len(notes)       # one retry each, no more
    else:
        ask = keyword_reader
    out = {}
    for turbine, note in notes.items():
        try:
            out[turbine] = bool(ask(note))
        except (RuntimeError, OSError) as exc:       # no key, no network, no credit
            print(f"[warning] Jev did not answer ({exc}): reading the notes by keywords", flush=True)
            ask = keyword_reader
            out[turbine] = ask(note)
    return out


def by_urgency(turbines, urgent):
    """The turbines with urgent notes first, as high priority. One without a note keeps its own."""
    for t in turbines:
        if t.id in urgent:
            t.priority = "high" if urgent[t.id] else "normal"
    return sorted(turbines, key=lambda t: not urgent.get(t.id, False))


# ---------------------------------------------------------------- planner
class InformedPlanner(BudgetPlannerEngine):
    """The budget planner, with urgency decided before takeoff instead of the label."""

    name = "informed_planner"

    def __init__(self, urgent: dict, route: list, **kwargs):
        super().__init__(**kwargs)
        self.urgent, self.route = urgent, list(route)

    def decide(self, state, obs):
        obs = dataclasses.replace(
            obs, priority="high" if self.urgent[obs.target_id] else "normal")
        if state.mission_context:
            ahead = self.route[self.route.index(obs.target_id) + 1:]
            state = dataclasses.replace(state, mission_context=dict(
                state.mission_context, high_priority_ahead=sum(self.urgent[t] for t in ahead)))
        return super().decide(state, obs)
