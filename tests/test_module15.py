from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app
from emergency_response import DetectionSourceType, EmergencyResponseManager
from module15 import DataProvenance, Module15Engine


def test_module15_assessment_and_evacuation() -> None:
    mgr = EmergencyResponseManager()
    inc = mgr.register_detection(
        latitude=11.4090,
        longitude=76.6960,
        detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
        observation_confidence=0.84,
        fire_probability=0.88,
        estimated_affected_area_ha=9.0,
        estimated_perimeter_m=2400.0,
        fire_intensity=78.0,
        predicted_spread_direction_deg=90.0,
        uncertainty_level=0.30,
        is_synthetic=True,
    )["incident"]

    m15 = Module15Engine(mgr)
    assess = m15.assess_emergency_intelligence(inc["incident_id"])
    assert len(assess["threatened_assets"]) >= 1
    assert assess["provenance"]["incident_detection"] == DataProvenance.SIMULATED.value
    assert assess["provenance"]["fleet_and_equipment"] == DataProvenance.SIMULATED.value
    assert assess["provenance"]["routes"] == DataProvenance.ESTIMATED.value

    evac = m15.plan_evacuation_corridors(inc["incident_id"])
    assert len(evac["corridors"]) >= 1
    assert evac["corridors"][0]["evacuation_priority"] == "IMMEDIATE_EVACUATION"
    assert evac["corridors"][0]["route_status"] == "BLOCKED_OR_UNSAFE"
    assert evac["corridors"][0]["data_provenance"] == DataProvenance.ESTIMATED.value


def test_module15_multi_scenario_optimization_and_explainability() -> None:
    mgr = EmergencyResponseManager()
    i1 = mgr.register_detection(
        latitude=11.410,
        longitude=76.695,
        detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
        observation_confidence=0.85,
        fire_probability=0.85,
        estimated_affected_area_ha=6.0,
        fire_intensity=70.0,
        is_synthetic=True,
    )["incident"]["incident_id"]
    i2 = mgr.register_detection(
        latitude=11.355,
        longitude=76.794,
        detection_source=DetectionSourceType.SATELLITE_OBSERVED_HOTSPOT,
        observation_confidence=0.72,
        fire_probability=0.75,
        estimated_affected_area_ha=5.0,
        fire_intensity=62.0,
        is_synthetic=True,
    )["incident"]["incident_id"]

    m15 = Module15Engine(mgr)
    res = m15.optimize_multi_scenario([i1, i2], limited_water_factor=0.35)
    assert res["requires_human_approval"] is True
    assert res["dispatch_mode"] == DataProvenance.SIMULATED.value
    names = [s["scenario"] for s in res["scenarios"]]
    assert names == [
        "min_response_time",
        "min_resource_consumption",
        "max_population_protection",
        "limited_resource_shortage",
        "multi_incident_simultaneous",
    ]
    for s in res["scenarios"]:
        assert s["reason"]
        assert s["supporting_evidence"]
        assert s["expected_benefit"]
        assert s["uncertainties"]
        assert s["alternative_actions"]

    # Confirm multi_incident_simultaneous did not double-assign the same vehicle
    multi = res["scenarios"][4]["resource_requirements"]["assignments"]
    assigned_v = [a["assigned_vehicle_id"] for a in multi if a["assigned_vehicle_id"]]
    assert len(assigned_v) == len(set(assigned_v))


def test_module15_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v15/status").status_code == 200
    assert client.post("/api/v15/assess?incident_id=NONEXISTENT").status_code == 404

    r_det = client.post(
        "/api/incidents/detect?latitude=11.412&longitude=76.698&is_synthetic=true&observation_confidence=0.85&fire_probability=0.86"
    )
    inc_id = r_det.json()["incident"]["incident_id"]
    assert client.post(f"/api/v15/assess?incident_id={inc_id}").status_code == 200
    assert client.post(f"/api/v15/evacuation?incident_id={inc_id}").status_code == 200
    r_opt = client.post(f"/api/v15/optimize-scenarios?incident_ids={inc_id}")
    assert r_opt.status_code == 200
    assert len(r_opt.json()["scenarios"]) == 5
