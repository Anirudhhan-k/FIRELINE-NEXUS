"""Module 21 — Autonomous Scenario Laboratory & Strategic Simulation."""

from __future__ import annotations

from .lab import ScenarioLaboratory
from .models import ExperimentStatus, ScenarioConfig

_SINGLETON_M21: ScenarioLaboratory | None = None


def get_module21_lab() -> ScenarioLaboratory:
    global _SINGLETON_M21
    if _SINGLETON_M21 is None:
        _SINGLETON_M21 = ScenarioLaboratory()
    return _SINGLETON_M21


__all__ = [
    "ExperimentStatus",
    "ScenarioConfig",
    "ScenarioLaboratory",
    "get_module21_lab",
]
