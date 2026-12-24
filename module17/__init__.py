"""Module 17 — Multi-Agent Disaster Intelligence."""

from __future__ import annotations

from .agents import (
    BaseDisasterAgent,
    EmergencyResponseAgent,
    EvacuationIntelligenceAgent,
    FireIntelligenceAgent,
    GISInfrastructureAgent,
    PredictiveRiskAgent,
    ResourceOptimizationAgent,
    SatelliteObservationAgent,
    WeatherIntelligenceAgent,
)
from .coordinator import MultiAgentCoordinator
from .models import AgentOutput, AgentStatus, ContradictionRecord, SharedIntelligenceState

_SINGLETON_M17: MultiAgentCoordinator | None = None


def get_module17_coordinator() -> MultiAgentCoordinator:
    global _SINGLETON_M17
    if _SINGLETON_M17 is None:
        _SINGLETON_M17 = MultiAgentCoordinator()
    return _SINGLETON_M17


__all__ = [
    "AgentStatus",
    "AgentOutput",
    "ContradictionRecord",
    "SharedIntelligenceState",
    "BaseDisasterAgent",
    "FireIntelligenceAgent",
    "WeatherIntelligenceAgent",
    "GISInfrastructureAgent",
    "SatelliteObservationAgent",
    "PredictiveRiskAgent",
    "EmergencyResponseAgent",
    "ResourceOptimizationAgent",
    "EvacuationIntelligenceAgent",
    "MultiAgentCoordinator",
    "get_module17_coordinator",
]
