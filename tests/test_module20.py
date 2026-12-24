from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app
from emergency_response import DetectionSourceType, EmergencyResponseManager
from module16.models import DataProvenance
from module20 import CRITICAL_INFRASTRUCTURE_CATALOG, POPULATION_SETTLEMENTS, Module20ProtectionEngine


def test_population_grid_and_infrastructure_provenance() -> None:
    eng = Module20ProtectionEngine()
    pop = eng.get_population_grid()
    assert pop["grid_shape"] == [64, 64]
    assert pop["data_provenance"] == DataProvenance.ESTIMATED.value
    assert len(POPULATION_SETTLEMENTS) >= 5
    # Hospital bed capacity is not fabricated
    hospitals = [f for f in CRITICAL_INFRASTRUCTURE_CATALOG if f["category"] == "HOSPITAL"]
    assert len(hospitals) >= 2
    for h in hospitals:
        assert h["capacity_value"] is None
        assert h["capacity_status"] == DataProvenance.UNKNOWN.value


def test_exposure_vulnerability_and_protection_summary() -> None:
    mgr = EmergencyResponseManager()
    inc_id = mgr.register_detection(
        latitude=11.4095,
        longitude=76.6965,
        detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
        observation_confidence=0.85,
        fire_probability=0.88,
        estimated_affected_area_ha=8.0,
        estimated_perimeter_m=2200.0,
        fire_intensity=75.0,
        predicted_spread_direction_deg=90.0,
        is_synthetic=True,
    )["incident"]["incident_id"]

    eng = Module20ProtectionEngine(mgr)
    exp_0 = eng.analyze_fire_exposure(inc_id, time_horizon_min=0)
    exp_60 = eng.analyze_fire_exposure(inc_id, time_horizon_min=60)
    assert exp_60["horizon_buffer_km"] > exp_0["horizon_buffer_km"]
    assert exp_60["settlement_exposures"][0]["settlement_id"] == "SET-OOTY"
    assert exp_60["settlement_exposures"][0]["threat_classification"] == "CRITICAL_THREAT"

    vuln = eng.assess_vulnerability(inc_id)
    assert len(vuln["settlement_vulnerabilities"]) == len(POPULATION_SETTLEMENTS)
    assert vuln["settlement_vulnerabilities"][0]["factors"]["fire_proximity_factor"] >= 0.0

    summary = eng.get_protection_summary(inc_id)
    assert summary["requires_human_authorization"] is True
    assert summary["automated_public_evacuation_disabled"] is True
    assert len(summary["evacuation_corridors"]) >= 1


def test_module20_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v20/population").status_code == 200
    assert client.get("/api/v20/infrastructure").status_code == 200
    assert client.post("/api/v20/exposure?incident_id=MISSING").status_code == 404

    r_det = client.post(
        "/api/incidents/detect?latitude=11.410&longitude=76.696&is_synthetic=true&observation_confidence=0.85&fire_probability=0.86"
    )
    inc_id = r_det.json()["incident"]["incident_id"]
    assert client.post(f"/api/v20/exposure?incident_id={inc_id}").status_code == 200
    assert client.post(f"/api/v20/vulnerability?incident_id={inc_id}").status_code == 200
    r_sum = client.post(f"/api/v20/protection-summary?incident_id={inc_id}")
    assert r_sum.status_code == 200
    assert r_sum.json()["automated_public_evacuation_disabled"] is True
