"""Module 20 — Population & Critical Infrastructure Protection."""

from __future__ import annotations

from .engine import Module20ProtectionEngine
from .models import CRITICAL_INFRASTRUCTURE_CATALOG, POPULATION_SETTLEMENTS, FacilityCategory

_SINGLETON_M20: Module20ProtectionEngine | None = None


def get_module20_engine() -> Module20ProtectionEngine:
    global _SINGLETON_M20
    if _SINGLETON_M20 is None:
        _SINGLETON_M20 = Module20ProtectionEngine()
    return _SINGLETON_M20


__all__ = [
    "FacilityCategory",
    "POPULATION_SETTLEMENTS",
    "CRITICAL_INFRASTRUCTURE_CATALOG",
    "Module20ProtectionEngine",
    "get_module20_engine",
]
