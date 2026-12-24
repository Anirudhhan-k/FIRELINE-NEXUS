"""Module 24 — The Unified FIRELINE Command Center."""

from __future__ import annotations

from .command_center import MODULE_INVENTORY, UnifiedCommandCenter

_SINGLETON_M24: UnifiedCommandCenter | None = None


def get_module24_command_center() -> UnifiedCommandCenter:
    global _SINGLETON_M24
    if _SINGLETON_M24 is None:
        _SINGLETON_M24 = UnifiedCommandCenter()
    return _SINGLETON_M24


__all__ = [
    "MODULE_INVENTORY",
    "UnifiedCommandCenter",
    "get_module24_command_center",
]
