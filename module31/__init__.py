"""Module 31 — FIRELINE Command & Control Intelligence."""

from __future__ import annotations

from core.operational_store import get_operational_store

from .engine import CommandControlEngine
from .models import COMMAND_ROLE_PERMISSIONS, CommandIncidentStatus, CommandRole, DecisionStatus

_SINGLETON_M31: CommandControlEngine | None = None


def get_module31_engine() -> CommandControlEngine:
    global _SINGLETON_M31
    store = get_operational_store()
    if _SINGLETON_M31 is None or getattr(_SINGLETON_M31, "_store", None) is not store:
        _SINGLETON_M31 = CommandControlEngine(store=store)
    return _SINGLETON_M31


__all__ = [
    "CommandIncidentStatus",
    "CommandRole",
    "COMMAND_ROLE_PERMISSIONS",
    "DecisionStatus",
    "CommandControlEngine",
    "get_module31_engine",
]
