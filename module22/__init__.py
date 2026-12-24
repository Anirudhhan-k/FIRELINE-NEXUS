"""Module 22 — Explainable AI, Scientific Validation & Model Intelligence."""

from __future__ import annotations

from .registry import get_registered_model, list_registered_models
from .validation import Module22ValidationEngine, compute_spatial_fire_metrics

_SINGLETON_M22: Module22ValidationEngine | None = None


def get_module22_engine() -> Module22ValidationEngine:
    global _SINGLETON_M22
    if _SINGLETON_M22 is None:
        _SINGLETON_M22 = Module22ValidationEngine()
    return _SINGLETON_M22


__all__ = [
    "list_registered_models",
    "get_registered_model",
    "compute_spatial_fire_metrics",
    "Module22ValidationEngine",
    "get_module22_engine",
]
