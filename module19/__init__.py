"""Module 19 — Advanced Satellite Intelligence & Earth Observation."""

from __future__ import annotations

from .connectors import get_satellite_provider_statuses
from .fusion import SatelliteFusionEngine
from .spectral import (
    analyze_burned_area_and_vegetation_change,
    compute_spectral_indices,
    make_demo_spectral_pair,
)

_SINGLETON_M19: SatelliteFusionEngine | None = None


def get_module19_engine() -> SatelliteFusionEngine:
    global _SINGLETON_M19
    if _SINGLETON_M19 is None:
        _SINGLETON_M19 = SatelliteFusionEngine()
    return _SINGLETON_M19


__all__ = [
    "get_satellite_provider_statuses",
    "compute_spectral_indices",
    "analyze_burned_area_and_vegetation_change",
    "make_demo_spectral_pair",
    "SatelliteFusionEngine",
    "get_module19_engine",
]
