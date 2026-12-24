"""Typed models and status enums for Module 21 Autonomous Scenario Laboratory."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any

from module16.models import DataProvenance


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ExperimentStatus(str, Enum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


@dataclass
class ScenarioConfig:
    name: str = "Custom Scenario"
    scenario_id: str = field(default_factory=lambda: f"SCN-{uuid.uuid4().hex[:8]}")
    ignition_points: list[tuple[int, int]] = field(default_factory=lambda: [(30, 30)])
    wind_speed_m_s: float = 5.5
    wind_direction_deg: float = 45.0
    temperature_c: float = 31.0
    humidity_pct: float = 35.0
    fuel_multiplier: float = 1.0
    steps: int = 6
    seed: int = 42
    strategy: str = "baseline"
    provenance: str = DataProvenance.SIMULATED.value
    metadata: dict[str, Any] = field(default_factory=dict)
