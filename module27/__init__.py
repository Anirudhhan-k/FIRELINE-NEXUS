"""Module 27 — FIRELINE PREDICTIVE INTELLIGENCE."""

from __future__ import annotations

from .engine import SCENARIO_PRESETS, SUPPORTED_HORIZONS, PredictiveIntelligenceEngine

_SINGLETON_M27: PredictiveIntelligenceEngine | None = None


def get_module27_engine() -> PredictiveIntelligenceEngine:
    global _SINGLETON_M27
    if _SINGLETON_M27 is None:
        _SINGLETON_M27 = PredictiveIntelligenceEngine()
    return _SINGLETON_M27


__all__ = [
    "SCENARIO_PRESETS",
    "SUPPORTED_HORIZONS",
    "PredictiveIntelligenceEngine",
    "get_module27_engine",
]
