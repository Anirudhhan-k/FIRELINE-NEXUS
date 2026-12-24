"""Module 37 — Multi-Agency Collaboration & Emergency Communication."""

from __future__ import annotations

from core.operational_store import get_operational_store

from .engine import MultiAgencyEngine

_DEFAULT_ENGINE: MultiAgencyEngine | None = None


def get_module37_engine() -> MultiAgencyEngine:
    global _DEFAULT_ENGINE
    store = get_operational_store()
    if _DEFAULT_ENGINE is None or getattr(_DEFAULT_ENGINE, "_store", None) is not store:
        _DEFAULT_ENGINE = MultiAgencyEngine(store=store)
    return _DEFAULT_ENGINE


__all__ = [
    "MultiAgencyEngine",
    "get_module37_engine",
]
