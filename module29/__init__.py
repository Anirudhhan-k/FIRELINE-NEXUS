"""Module 29 — FIRELINE Evacuation & Community Safety Intelligence."""

from __future__ import annotations

from .engine import EvacuationIntelligenceEngine
from .models import (
    SHELTER_REGISTRY_DEFAULTS,
    EvacuationZoneStatus,
    PlanApprovalStatus,
    RouteVerificationStatus,
    ShelterStatus,
)

_SINGLETON_M29: EvacuationIntelligenceEngine | None = None


def get_module29_engine() -> EvacuationIntelligenceEngine:
    global _SINGLETON_M29
    if _SINGLETON_M29 is None:
        _SINGLETON_M29 = EvacuationIntelligenceEngine()
    return _SINGLETON_M29


__all__ = [
    "EvacuationZoneStatus",
    "ShelterStatus",
    "RouteVerificationStatus",
    "PlanApprovalStatus",
    "SHELTER_REGISTRY_DEFAULTS",
    "EvacuationIntelligenceEngine",
    "get_module29_engine",
]
