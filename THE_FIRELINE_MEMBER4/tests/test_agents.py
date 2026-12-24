"""Automated tests for all five agent classes, distance calculations, and adapters."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from agents import (
    BulldozerAgent,
    DroneAgent,
    FireEngineAgent,
    GroundCrewAgent,
    HelicopterAgent,
    calculate_distance,
    create_agents,
    estimate_travel_metrics,
    get_available_agents,
)
from models import AssignmentRole, AvailabilityStatus, fire_from_dict


def test_create_all_five_agent_types_from_sample_csv():
    agents = create_agents()
    assert len(agents) >= 10
    types = {a.agent_type.value for a in agents}
    assert types == {"ground_crew", "fire_engine", "helicopter", "bulldozer", "drone"}


def test_agent_type_specific_constraints():
    crew = GroundCrewAgent("GC1", "Crew 1", 11.40, 76.70, crew_size=12)
    engine = FireEngineAgent("FE1", "Engine 1", 11.40, 76.70)
    heli = HelicopterAgent("H1", "Heli 1", 11.40, 76.70)
    dozer = BulldozerAgent("B1", "Dozer 1", 11.40, 76.70, water_capacity=9999.0)
    drone = DroneAgent("D1", "Drone 1", 11.40, 76.70, water_capacity=999.0)

    # Bulldozer and Drone must NEVER be treated as water-spraying agents
    assert dozer.water_capacity == 0.0
    assert dozer.has_water_suppression is False
    assert dozer.has_firebreak_capability is True
    assert drone.water_capacity == 0.0
    assert drone.has_water_suppression is False
    assert drone.has_monitoring_capability is True

    remote_fire = fire_from_dict(
        {
            "fire_id": "F_REM",
            "latitude": 11.45,
            "longitude": 76.64,
            "severity": "critical",
            "accessibility": "none",
            "terrain_type": "air_only",
        }
    )

    assert crew.check_accessibility(remote_fire)[0] is False
    assert engine.check_accessibility(remote_fire)[0] is False
    assert dozer.check_accessibility(remote_fire)[0] is False
    assert heli.check_accessibility(remote_fire)[0] is True
    assert drone.check_accessibility(remote_fire)[0] is True

    assert dozer.check_capability(remote_fire, role=AssignmentRole.PRIMARY_SUPPRESSION.value)[0] is False
    assert drone.check_capability(remote_fire, role=AssignmentRole.PRIMARY_SUPPRESSION.value)[0] is False
    assert drone.check_capability(remote_fire, role=AssignmentRole.MONITORING.value)[0] is True


def test_haversine_distance_calculation():
    # Equator 1 degree longitude ≈ 111.195 km
    dist = calculate_distance(0.0, 0.0, 0.0, 1.0)
    assert 111.0 < dist < 111.4
    assert calculate_distance(11.41, 76.70, 11.41, 76.70) == pytest.approx(0.0, abs=1e-6)


def test_road_distance_override_vs_haversine_approximation():
    engine = FireEngineAgent("FE1", "Engine 1", 11.40, 76.70, speed_kmh=60.0)
    fire_no_road = fire_from_dict({"fire_id": "F1", "latitude": 11.45, "longitude": 76.70})
    est_approx = estimate_travel_metrics(engine, fire_no_road)
    assert est_approx["distance_source"] == "haversine_approximation"
    assert est_approx["is_approximation"] is True

    fire_with_road = fire_from_dict(
        {
            "fire_id": "F2",
            "latitude": 11.45,
            "longitude": 76.70,
            "road_distance_km_by_agent": {"FE1": 12.0},
        }
    )
    est_road = estimate_travel_metrics(engine, fire_with_road)
    assert est_road["distance_source"] == "road_input"
    assert est_road["is_approximation"] is False
    assert est_road["distance_km"] == pytest.approx(12.0)
    assert est_road["estimated_travel_time_min"] == pytest.approx(12.0)


def test_get_available_agents_filtering():
    agents = create_agents()
    agents[0].availability = AvailabilityStatus.UNAVAILABLE.value
    avail = get_available_agents(agents)
    assert agents[0] not in avail

    water_units = get_available_agents(agents, require_water_suppression=True)
    assert all(a.has_water_suppression for a in water_units)
    assert all(a.agent_type.value not in {"bulldozer", "drone"} for a in water_units)


def test_missing_optional_fire_fields_are_flagged():
    minimal = fire_from_dict({"fire_id": "F_MIN", "latitude": 11.42, "longitude": 76.71})
    assert "severity" in minimal.missing_fields
    assert "risk_score" in minimal.missing_fields
    assert "predicted_spread" in minimal.missing_fields
    assert "accessibility" in minimal.missing_fields
    assert len(minimal.assumed_defaults) >= 4

    with pytest.raises(ValueError):
        fire_from_dict({"fire_id": "F_BAD", "latitude": 11.42})


def test_fire_level_road_distance_only_applies_near_reference_depot():
    # Far-sector engine must NOT inherit Central-Depot road_distance_km
    far_engine = FireEngineAgent("FE_EAST", "East Engine", 11.4290, 76.7420, speed_kmh=55.0)
    fire = fire_from_dict(
        {"fire_id": "F01", "latitude": 11.4125, "longitude": 76.6950, "road_distance_km": 6.2}
    )
    est = estimate_travel_metrics(far_engine, fire)
    assert est["distance_source"] == "haversine_approximation"
    assert est["is_approximation"] is True
    assert "effective_travel_km" in est

    # Central-depot engine SHOULD use the supplied fire-level road distance
    central_engine = FireEngineAgent("FE_CENT", "Central Engine", 11.4060, 76.7040, speed_kmh=55.0)
    est_c = estimate_travel_metrics(central_engine, fire)
    assert est_c["distance_source"] == "road_input"
    assert est_c["distance_km"] == pytest.approx(6.2)
