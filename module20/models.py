"""Typed models, provenance tags, and reference settlement/infrastructure catalogs for Module 20."""

from __future__ import annotations

from enum import Enum
from typing import Any

from emergency_response import NILGIRIS_WATER_SOURCES
from module16.models import DataProvenance


class FacilityCategory(str, Enum):
    SETTLEMENT = "SETTLEMENT"
    HOSPITAL = "HOSPITAL"
    HEALTHCARE = "HEALTHCARE"
    SCHOOL_COLLEGE = "SCHOOL_COLLEGE"
    ELECTRICITY = "ELECTRICITY"
    WATER_INFRASTRUCTURE = "WATER_INFRASTRUCTURE"
    EMERGENCY_FACILITY = "EMERGENCY_FACILITY"
    TRANSPORT_CORRIDOR = "TRANSPORT_CORRIDOR"
    SHELTER = "SHELTER"


# Reference Nilgiris settlements (Census 2011 municipal baseline; no PII)
POPULATION_SETTLEMENTS: list[dict[str, Any]] = [
    {
        "settlement_id": "SET-OOTY",
        "name": "Udhagamandalam (Ooty)",
        "taluk": "Udhagamandalam",
        "latitude": 11.4102,
        "longitude": 76.6950,
        "census_population": 88430,
        "census_year": 2011,
        "road_accessibility": "good",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "settlement_id": "SET-COONOOR",
        "name": "Coonoor",
        "taluk": "Coonoor",
        "latitude": 11.3530,
        "longitude": 76.7959,
        "census_population": 45494,
        "census_year": 2011,
        "road_accessibility": "good",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "settlement_id": "SET-KOTAGIRI",
        "name": "Kotagiri",
        "taluk": "Kotagiri",
        "latitude": 11.4216,
        "longitude": 76.8617,
        "census_population": 28207,
        "census_year": 2011,
        "road_accessibility": "moderate",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "settlement_id": "SET-WELLINGTON",
        "name": "Wellington Cantonment",
        "taluk": "Coonoor",
        "latitude": 11.3636,
        "longitude": 76.7875,
        "census_population": 19462,
        "census_year": 2011,
        "road_accessibility": "good",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "settlement_id": "SET-GUDALUR",
        "name": "Gudalur",
        "taluk": "Gudalur",
        "latitude": 11.5032,
        "longitude": 76.4918,
        "census_population": 49535,
        "census_year": 2011,
        "road_accessibility": "moderate",
        "data_provenance": DataProvenance.CACHED.value,
    },
]


CRITICAL_INFRASTRUCTURE_CATALOG: list[dict[str, Any]] = [
    {
        "facility_id": "HOSP-OOTY-GOVT",
        "name": "Govt. Medical College & Hospital, Ooty",
        "category": FacilityCategory.HOSPITAL.value,
        "latitude": 11.4118,
        "longitude": 76.7032,
        "criticality_weight": 0.95,
        "capacity_value": None,
        "capacity_status": DataProvenance.UNKNOWN.value,
        "road_accessibility": "good",
        "verification_status": "REFERENCE_CATALOG",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "facility_id": "HOSP-COONOOR-LAWLEY",
        "name": "Govt. Lawley Hospital, Coonoor",
        "category": FacilityCategory.HOSPITAL.value,
        "latitude": 11.3485,
        "longitude": 76.7942,
        "criticality_weight": 0.90,
        "capacity_value": None,
        "capacity_status": DataProvenance.UNKNOWN.value,
        "road_accessibility": "good",
        "verification_status": "REFERENCE_CATALOG",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "facility_id": "ELEC-PYKARA-HYDRO",
        "name": "Pykara Hydroelectric Powerhouse",
        "category": FacilityCategory.ELECTRICITY.value,
        "latitude": 11.4628,
        "longitude": 76.5978,
        "criticality_weight": 0.92,
        "capacity_value": None,
        "capacity_status": DataProvenance.UNKNOWN.value,
        "road_accessibility": "moderate",
        "verification_status": "REFERENCE_CATALOG",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "facility_id": "EMER-OOTY-FIRE-HQ",
        "name": "Nilgiris Fire & Rescue Station, Ooty",
        "category": FacilityCategory.EMERGENCY_FACILITY.value,
        "latitude": 11.4060,
        "longitude": 76.7050,
        "criticality_weight": 0.95,
        "capacity_value": None,
        "capacity_status": DataProvenance.UNKNOWN.value,
        "road_accessibility": "good",
        "verification_status": "REFERENCE_CATALOG",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "facility_id": "SHELTER-OOTY-RACECOURSE",
        "name": "Ooty Racecourse Emergency Assembly Hub",
        "category": FacilityCategory.SHELTER.value,
        "latitude": 11.4048,
        "longitude": 76.7010,
        "criticality_weight": 0.80,
        "capacity_value": None,
        "capacity_status": DataProvenance.UNKNOWN.value,
        "road_accessibility": "good",
        "verification_status": "REFERENCE_CATALOG",
        "data_provenance": DataProvenance.CACHED.value,
    },
    {
        "facility_id": "TRANS-NH181-COONOOR",
        "name": "NH-181 Ghat Transport Corridor",
        "category": FacilityCategory.TRANSPORT_CORRIDOR.value,
        "latitude": 11.3510,
        "longitude": 76.7980,
        "criticality_weight": 0.88,
        "capacity_value": None,
        "capacity_status": DataProvenance.UNKNOWN.value,
        "road_accessibility": "moderate",
        "verification_status": "REFERENCE_CATALOG",
        "data_provenance": DataProvenance.CACHED.value,
    },
    *[
        {
            "facility_id": ws["source_id"],
            "name": ws["name"],
            "category": FacilityCategory.WATER_INFRASTRUCTURE.value,
            "latitude": ws["latitude"],
            "longitude": ws["longitude"],
            "criticality_weight": 0.85,
            "capacity_value": ws.get("capacity_liters"),
            "capacity_status": DataProvenance.CACHED.value if ws.get("capacity_liters") is not None else DataProvenance.UNKNOWN.value,
            "road_accessibility": "good" if ws.get("road_accessible") else "poor",
            "verification_status": "REFERENCE_CATALOG",
            "data_provenance": DataProvenance.CACHED.value,
        }
        for ws in NILGIRIS_WATER_SOURCES
    ],
]
