"""Module 39 — Cybersecurity, Reliability & Production Readiness."""

from __future__ import annotations

from .engine import SecurityReadinessEngine

_DEFAULT_ENGINE: SecurityReadinessEngine | None = None


def get_module39_engine() -> SecurityReadinessEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = SecurityReadinessEngine()
    return _DEFAULT_ENGINE


__all__ = [
    "SecurityReadinessEngine",
    "get_module39_engine",
]
