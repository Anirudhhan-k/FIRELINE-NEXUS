"""Module 33 — Geospatial Digital Twin & Terrain Intelligence."""

from __future__ import annotations

from .engine import GeospatialDigitalTwinEngine, classify_terrain_cell

_DEFAULT_ENGINE: GeospatialDigitalTwinEngine | None = None


def get_module33_engine() -> GeospatialDigitalTwinEngine:
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = GeospatialDigitalTwinEngine()
    return _DEFAULT_ENGINE


__all__ = [
    "GeospatialDigitalTwinEngine",
    "classify_terrain_cell",
    "get_module33_engine",
]
