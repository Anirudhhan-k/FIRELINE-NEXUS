"""Module 28 — FIRELINE Early Warning & Alert Intelligence."""

from __future__ import annotations

from core.operational_store import get_operational_store

from .engine import EarlyWarningEngine, classify_warning_level
from .models import AlertLifecycleStatus, NotificationStatus, WarningLevel

_SINGLETON_M28: EarlyWarningEngine | None = None


def get_module28_engine() -> EarlyWarningEngine:
    global _SINGLETON_M28
    store = get_operational_store()
    if _SINGLETON_M28 is None or getattr(_SINGLETON_M28, "_store", None) is not store:
        _SINGLETON_M28 = EarlyWarningEngine(store=store)
    return _SINGLETON_M28


__all__ = [
    "WarningLevel",
    "AlertLifecycleStatus",
    "NotificationStatus",
    "classify_warning_level",
    "EarlyWarningEngine",
    "get_module28_engine",
]
