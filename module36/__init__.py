"""Module 36 — Infrastructure & Critical Asset Protection."""

from __future__ import annotations

from core.operational_store import get_operational_store

from .engine import InfrastructureProtectionEngine

_DEFAULT_ENGINE: InfrastructureProtectionEngine | None = None


def get_module36_engine() -> InfrastructureProtectionEngine:
    global _DEFAULT_ENGINE
    store = get_operational_store()
    if _DEFAULT_ENGINE is None or getattr(_DEFAULT_ENGINE, "_store", None) is not store:
        _DEFAULT_ENGINE = InfrastructureProtectionEngine(store=store)
    return _DEFAULT_ENGINE


__all__ = [
    "InfrastructureProtectionEngine",
    "get_module36_engine",
]
