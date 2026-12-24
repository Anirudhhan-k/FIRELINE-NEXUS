"""Module 35 — Fire Spread Uncertainty & Scientific Validation."""

from __future__ import annotations

from .engine import UncertaintyValidationEngine

_DEFAULT_ENGINE: UncertaintyValidationEngine | None = None


def get_module35_engine() -> UncertaintyValidationEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = UncertaintyValidationEngine()
    return _DEFAULT_ENGINE


__all__ = [
    "UncertaintyValidationEngine",
    "get_module35_engine",
]
