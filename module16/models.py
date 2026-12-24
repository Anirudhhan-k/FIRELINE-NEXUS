"""Models, risk classification tiers, and provenance tags for Module 16."""

from __future__ import annotations

from enum import Enum


class RiskClass(str, Enum):
    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    VERY_HIGH = "VERY_HIGH"
    EXTREME = "EXTREME"


class DataProvenance(str, Enum):
    LIVE = "LIVE"
    CACHED = "CACHED"
    SIMULATED = "SIMULATED"
    ESTIMATED = "ESTIMATED"
    UNKNOWN = "UNKNOWN"
    UNAVAILABLE = "UNAVAILABLE"


def classify_risk_score(score: float) -> RiskClass:
    if score >= 0.82:
        return RiskClass.EXTREME
    if score >= 0.65:
        return RiskClass.VERY_HIGH
    if score >= 0.45:
        return RiskClass.HIGH
    if score >= 0.25:
        return RiskClass.MODERATE
    return RiskClass.LOW
