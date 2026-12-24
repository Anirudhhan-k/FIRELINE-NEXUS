"""Module 40 — FIRELINE Autonomous Ecosystem Final Integration."""

from __future__ import annotations

from core.operational_store import get_operational_store

from .engine import AutonomousEcosystemEngine, build_module_inventory

_DEFAULT_ENGINE: AutonomousEcosystemEngine | None = None


def get_module40_engine() -> AutonomousEcosystemEngine:
    global _DEFAULT_ENGINE
    store = get_operational_store()
    if _DEFAULT_ENGINE is None or getattr(_DEFAULT_ENGINE, "_store", None) is not store:
        _DEFAULT_ENGINE = AutonomousEcosystemEngine(store=store)
    return _DEFAULT_ENGINE


__all__ = [
    "AutonomousEcosystemEngine",
    "build_module_inventory",
    "get_module40_engine",
]
