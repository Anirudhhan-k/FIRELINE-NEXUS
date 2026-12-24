"""Enums and reference shelter catalog for Module 29 — Evacuation & Community Safety."""

from __future__ import annotations

from enum import Enum
from typing import Any

from module16 import DataProvenance


class EvacuationZoneStatus(str, Enum):
    MONITORING = "MONITORING"
    PREPARATION = "PREPARATION"
    EVACUATION_RECOMMENDED = "EVACUATION_RECOMMENDED"
    EVACUATION_IN_PROGRESS = "EVACUATION_IN_PROGRESS"
    EVACUATED = "EVACUATED"
    RESTRICTED = "RESTRICTED"
    CLEARED = "CLEARED"


class ShelterStatus(str, Enum):
    VERIFIED_OPEN = "VERIFIED_OPEN"
    VERIFIED_CLOSED = "VERIFIED_CLOSED"
    UNVERIFIED = "UNVERIFIED"
    FULL = "FULL"
    TEMPORARILY_UNAVAILABLE = "TEMPORARILY_UNAVAILABLE"


class RouteVerificationStatus(str, Enum):
    UNVERIFIED = "UNVERIFIED"
    BLOCKED_OR_UNSAFE = "BLOCKED_OR_UNSAFE"
    NO_VERIFIED_ROUTE = "NO_VERIFIED_ROUTE"


class PlanApprovalStatus(str, Enum):
    DRAFT = "DRAFT"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CHANGES_REQUESTED = "CHANGES_REQUESTED"


# Reference Nilgiris assembly points; capacities are NEVER invented when unverified.
SHELTER_REGISTRY_DEFAULTS: list[dict[str, Any]] = [
    {
        "shelter_id": "SHL-OOTY-RACE",
        "name": "Ooty Racecourse Assembly Hub",
        "shelter_type": "Open Assembly Ground",
        "latitude": 11.4048,
        "longitude": 76.7010,
        "verified_capacity": None,
        "verified_occupancy": None,
        "operating_status": ShelterStatus.UNVERIFIED.value,
        "verified_at_utc": None,
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "shelter_id": "SHL-COONOOR-SIMS",
        "name": "Coonoor Sim's Park Open Ground",
        "shelter_type": "Assembly Point",
        "latitude": 11.3562,
        "longitude": 76.7985,
        "verified_capacity": None,
        "verified_occupancy": None,
        "operating_status": ShelterStatus.UNVERIFIED.value,
        "verified_at_utc": None,
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "shelter_id": "SHL-KOTAGIRI-NEHRU",
        "name": "Kotagiri Nehru Park Ground",
        "shelter_type": "Assembly Point",
        "latitude": 11.4240,
        "longitude": 76.8650,
        "verified_capacity": None,
        "verified_occupancy": None,
        "operating_status": ShelterStatus.UNVERIFIED.value,
        "verified_at_utc": None,
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "shelter_id": "SHL-GUDALUR-JCT",
        "name": "Gudalur Highway Junction Staging",
        "shelter_type": "Transit Staging Area",
        "latitude": 11.4950,
        "longitude": 76.5200,
        "verified_capacity": None,
        "verified_occupancy": None,
        "operating_status": ShelterStatus.UNVERIFIED.value,
        "verified_at_utc": None,
        "data_provenance": DataProvenance.CACHED.value,
    },
]
