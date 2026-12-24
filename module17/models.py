"""Typed schemas and shared intelligence state for Module 17."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class AgentStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    TIMED_OUT = "TIMED_OUT"
    DEGRADED = "DEGRADED"
    SKIPPED = "SKIPPED"


@dataclass
class AgentOutput:
    agent_id: str
    agent_name: str
    role: str
    dependencies: list[str]
    status: AgentStatus
    confidence: float
    uncertainty: float
    provenance: str
    findings: dict[str, Any]
    evidence: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    started_at_utc: str = ""
    finished_at_utc: str = ""
    duration_ms: float = 0.0
    wave: int = 0
    attempts: int = 1
    error: str | None = None


@dataclass
class ContradictionRecord:
    contradiction_id: str
    agents_involved: list[str]
    topic: str
    severity: str
    description: str
    resolution: str


@dataclass
class SharedIntelligenceState:
    run_id: str
    scenario_id: str
    checkpoint_step: int
    requires_human_approval: bool
    real_dispatch_authorized: bool
    agent_outputs: dict[str, AgentOutput] = field(default_factory=dict)
    contradictions: list[ContradictionRecord] = field(default_factory=list)
    communications: list[dict[str, Any]] = field(default_factory=list)
    consensus: dict[str, Any] = field(default_factory=dict)
    audit_trail: list[dict[str, Any]] = field(default_factory=list)
    total_duration_ms: float = 0.0
