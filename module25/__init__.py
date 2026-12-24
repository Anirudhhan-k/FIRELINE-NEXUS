"""Module 25 — FIRELINE NEXUS."""

from __future__ import annotations

from .nexus_service import (
    MODULE_DEPENDENCY_EDGES,
    NEXUS_NAVIGATION_GROUPS,
    get_nexus_navigation,
    global_nexus_search,
)

__all__ = [
    "NEXUS_NAVIGATION_GROUPS",
    "MODULE_DEPENDENCY_EDGES",
    "get_nexus_navigation",
    "global_nexus_search",
]
