"""Module 32 — Real-Time Field Intelligence & Situational Awareness."""

from __future__ import annotations

from core.operational_store import get_operational_store

from .engine import FieldIntelligenceEngine
from .models import (
    FIELD_ROLE_PERMISSIONS,
    CorrelationOutcome,
    ObservationCategory,
    ObservationStatus,
    TeamLocationStatus,
)

_DEFAULT_ENGINE: FieldIntelligenceEngine | None = None


def get_module32_engine() -> FieldIntelligenceEngine:
    global _DEFAULT_ENGINE
    store = get_operational_store()
    if _DEFAULT_ENGINE is None or getattr(_DEFAULT_ENGINE, "_store", None) is not store:
        _DEFAULT_ENGINE = FieldIntelligenceEngine(store=store)
    return _DEFAULT_ENGINE


__all__ = [
    "CorrelationOutcome",
    "FIELD_ROLE_PERMISSIONS",
    "FieldIntelligenceEngine",
    "ObservationCategory",
    "ObservationStatus",
    "TeamLocationStatus",
    "get_module32_engine",
]
