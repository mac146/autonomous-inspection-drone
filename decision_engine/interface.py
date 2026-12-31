"""Replaceable decision-engine interface (PRD section 3.3).

Different decision models (rule-based, local AI adapter, future custom-trained model)
implement `decide` so they can be swapped without changing the rest of the system.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from environment_state.state import EnvironmentState
from perception.observation import Observation
from decision_engine.types import Decision


class DecisionEngine(ABC):
    name = "base"

    @abstractmethod
    def decide(self, state: EnvironmentState, obs: Observation) -> Decision:
        """Return a high-level inspection Decision for the given state + observation."""
        raise NotImplementedError
