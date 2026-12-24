"""Module 18 — 3D Digital Twin & Advanced Terrain Simulation."""

from __future__ import annotations

from .digital_twin import Module18DigitalTwin
from .terrain import build_3d_terrain_mesh, compute_hillshade, compute_ridge_valley_index, query_elevation_cell

_SINGLETON_M18: Module18DigitalTwin | None = None


def get_module18_twin() -> Module18DigitalTwin:
    global _SINGLETON_M18
    if _SINGLETON_M18 is None:
        _SINGLETON_M18 = Module18DigitalTwin()
    return _SINGLETON_M18


__all__ = [
    "build_3d_terrain_mesh",
    "compute_hillshade",
    "compute_ridge_valley_index",
    "query_elevation_cell",
    "Module18DigitalTwin",
    "get_module18_twin",
]
