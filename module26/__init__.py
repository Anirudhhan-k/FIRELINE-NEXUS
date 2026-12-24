"""Module 26 — FIRELINE GLOBAL."""

from __future__ import annotations

from .global_engine import ALL_GLOBAL_REGIONS, COUNTRY_BOUNDS, FirelineGlobalEngine, check_64x64_grid_compatibility

_SINGLETON_M26: FirelineGlobalEngine | None = None


def get_module26_global() -> FirelineGlobalEngine:
    global _SINGLETON_M26
    if _SINGLETON_M26 is None:
        _SINGLETON_M26 = FirelineGlobalEngine()
    return _SINGLETON_M26


__all__ = [
    "COUNTRY_BOUNDS",
    "ALL_GLOBAL_REGIONS",
    "check_64x64_grid_compatibility",
    "FirelineGlobalEngine",
    "get_module26_global",
]
