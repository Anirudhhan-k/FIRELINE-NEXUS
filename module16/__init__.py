"""Module 16 — Predictive Risk Intelligence."""

from __future__ import annotations

from .engine import Module16RiskEngine
from .models import DataProvenance, RiskClass, classify_risk_score

_SINGLETON_M16: Module16RiskEngine | None = None


def get_module16_engine() -> Module16RiskEngine:
    global _SINGLETON_M16
    if _SINGLETON_M16 is None:
        _SINGLETON_M16 = Module16RiskEngine()
    return _SINGLETON_M16


__all__ = [
    "DataProvenance",
    "RiskClass",
    "classify_risk_score",
    "Module16RiskEngine",
    "get_module16_engine",
]
