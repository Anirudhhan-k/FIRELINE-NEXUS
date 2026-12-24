"""Typed models, provenance enums, and reference population/infrastructure catalog for Module 15."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class DataProvenance(str, Enum):
    LIVE = "LIVE"
    CACHED = "CACHED"
    SIMULATED = "SIMULATED"
    ESTIMATED = "ESTIMATED"
    UNKNOWN = "UNKNOWN"
    UNAVAILABLE = "UNAVAILABLE"


POPULATION_INFRASTRUCTURE_CATALOG: list[dict[str, Any]] = [
    {
        "asset_id": "POP-OOTY",
        "name": "Udhagamandalam (Ooty) Municipal Zone",
        "asset_type": "settlement",
        "latitude": 11.4102,
        "longitude": 76.6950,
        "estimated_population": 88430,
        "safe_assembly_hub": {"name": "Ooty Racecourse Assembly Hub", "latitude": 11.4048, "longitude": 76.7010},
        "data_provenance": DataProvenance.ESTIMATED.value,
    },
    {
        "asset_id": "POP-COONOOR",
        "name": "Coonoor Town & NH-181 Corridor",
        "asset_type": "settlement_and_road",
        "latitude": 11.3530,
        "longitude": 76.7959,
        "estimated_population": 45494,
        "safe_assembly_hub": {"name": "Coonoor Sim's Park Open Ground", "latitude": 11.3562, "longitude": 76.7985},
        "data_provenance": DataProvenance.ESTIMATED.value,
    },
    {
        "asset_id": "INF-PYKARA",
        "name": "Pykara Hydroelectric & Substation",
        "asset_type": "critical_infrastructure",
        "latitude": 11.4628,
        "longitude": 76.5978,
        "estimated_population": 250,
        "safe_assembly_hub": {"name": "Gudalur Highway Junction", "latitude": 11.4950, "longitude": 76.5200},
        "data_provenance": DataProvenance.ESTIMATED.value,
    },
    {
        "asset_id": "POP-KOTAGIRI",
        "name": "Kotagiri Settlement & Tea Estates",
        "asset_type": "settlement",
        "latitude": 11.4216,
        "longitude": 76.8617,
        "estimated_population": 28207,
        "safe_assembly_hub": {"name": "Kotagiri Nehru Park Ground", "latitude": 11.4240, "longitude": 76.8650},
        "data_provenance": DataProvenance.ESTIMATED.value,
    },
]


@dataclass
class ExplainableRecommendation:
    scenario: str
    reason: str
    supporting_evidence: list[str]
    resource_requirements: dict[str, Any]
    expected_benefit: str
    confidence: float
    uncertainties: list[str]
    alternative_actions: list[str]
    provenance: dict[str, str] = field(default_factory=dict)
