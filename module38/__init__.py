"""Module 38 — Post-Fire Damage Assessment & Recovery Intelligence."""

from __future__ import annotations

from core.operational_store import get_operational_store

from .engine import PostFireRecoveryEngine

_DEFAULT_ENGINE: PostFireRecoveryEngine | None = None


def get_module38_engine() -> PostFireRecoveryEngine:
    global _DEFAULT_ENGINE
    store = get_operational_store()
    if _DEFAULT_ENGINE is None or getattr(_DEFAULT_ENGINE, "_store", None) is not store:
        _DEFAULT_ENGINE = PostFireRecoveryEngine(store=store)
    return _DEFAULT_ENGINE


__all__ = [
    "PostFireRecoveryEngine",
    "get_module38_engine",
]
