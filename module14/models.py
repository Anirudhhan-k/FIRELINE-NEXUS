from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Module14Result:
    overview: dict[str, Any]
    infrastructure: list[dict[str, Any]]
    impact_forecast: list[dict[str, Any]]
    settlement_risk: list[dict[str, Any]]
    evacuation: list[dict[str, Any]]
    resources: list[dict[str, Any]]
    alerts: list[dict[str, Any]]
    decisions: dict[str, Any]
