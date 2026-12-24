"""Module 15 — Emergency Response Optimization."""

from __future__ import annotations

from .engine import Module15Engine
from .models import POPULATION_INFRASTRUCTURE_CATALOG, DataProvenance, ExplainableRecommendation

_SINGLETON_M15: Module15Engine | None = None


def get_module15_engine() -> Module15Engine:
    global _SINGLETON_M15
    if _SINGLETON_M15 is None:
        _SINGLETON_M15 = Module15Engine()
    return _SINGLETON_M15


__all__ = [
    "DataProvenance",
    "POPULATION_INFRASTRUCTURE_CATALOG",
    "ExplainableRecommendation",
    "Module15Engine",
    "get_module15_engine",
]
