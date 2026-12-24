"""Module 34 — Advanced Satellite & Drone Intelligence."""

from __future__ import annotations

from .engine import SatelliteDroneIntelligenceEngine

_DEFAULT_ENGINE: SatelliteDroneIntelligenceEngine | None = None


def get_module34_engine() -> SatelliteDroneIntelligenceEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = SatelliteDroneIntelligenceEngine()
    return _DEFAULT_ENGINE


__all__ = [
    "SatelliteDroneIntelligenceEngine",
    "get_module34_engine",
]
