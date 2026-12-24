from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app
from emergency_response import (
    DetectionSourceType,
    DispatchStatus,
    EmergencyResponseManager,
    VerificationStatus,
    calculate_water_requirements,
)


class _FakeRealDispatchAdapter:
    is_real_integration = True
    mode_label = "REAL_DISPATCH_API"

    def submit_dispatch(self, dispatch):
        return {
            "accepted": True,
            "execution_mode": self.mode_label,
            "is_real_dispatch": True,
            "external_confirmation_id": "REAL-001",
        }


def test_detection_deduplication_and_verification_workflow() -> None:
    mgr = EmergencyResponseManager()
    r1 = mgr.register_detection(
        latitude=11.415,
        longitude=76.705,
        detection_source=DetectionSourceType.SATELLITE_OBSERVED_HOTSPOT,
        observation_confidence=0.45,
        fire_probability=0.55,
        is_synthetic=False,
    )
    assert r1["created"] is True
    inc_id = r1["incident"]["incident_id"]
    assert r1["incident"]["verification_status"] == VerificationStatus.PENDING_VERIFICATION.value

    # Duplicate nearby detection suppressed
    r2 = mgr.register_detection(
        latitude=11.416,
        longitude=76.706,
        detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
        observation_confidence=0.80,
        fire_probability=0.82,
        is_synthetic=False,
    )
    assert r2["created"] is False
    assert r2["duplicate_of"] == inc_id

    verified = mgr.verify_incident(inc_id, operator_id="cmd_01", verified=True)
    assert verified["verification_status"] == VerificationStatus.VERIFIED.value


def test_vehicle_selection_water_equipment_staging_and_route() -> None:
    mgr = EmergencyResponseManager()
    inc = mgr.register_detection(
        latitude=11.412,
        longitude=76.708,
        detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
        observation_confidence=0.85,
        fire_probability=0.88,
        estimated_affected_area_ha=8.0,
        estimated_perimeter_m=1200.0,
        fire_intensity=72.0,
        is_synthetic=True,
    )["incident"]

    plan = mgr.build_response_plan(inc["incident_id"], terrain_accessibility="poor")
    assert plan["selected_vehicle"] is not None
    assert plan["selected_vehicle"]["is_simulated_vehicle"] is True
    assert plan["water_plan"]["estimable"] is True
    assert plan["water_plan"]["is_estimate"] is True
    assert plan["equipment_plan"]["items"]
    # Staging must NOT be the fire centre and must flag human review on poor terrain
    assert (plan["staging_location"]["latitude"], plan["staging_location"]["longitude"]) != (
        inc["latitude"],
        inc["longitude"],
    )
    assert plan["staging_location"]["human_review_required"] is True
    assert plan["routes"]["route_data_status"] == "ESTIMATED_NO_LIVE_ROAD_TRAFFIC_DATA"
    assert plan["routes"]["primary_route"]["avoids_active_fire_zone"] is True
    assert plan["routes"]["alternative_route"]["avoids_active_fire_zone"] is True


def test_missing_water_inputs_never_fabricates_exact_requirement() -> None:
    mgr = EmergencyResponseManager()
    inc_dict = mgr.register_detection(
        latitude=11.42,
        longitude=76.71,
        detection_source=DetectionSourceType.MODEL_PREDICTED_FIRE,
        observation_confidence=0.5,
        fire_probability=0.5,
        estimated_affected_area_ha=0.0,
        fire_intensity=0.0,
        is_synthetic=True,
    )["incident"]
    water = calculate_water_requirements(mgr._incidents[inc_dict["incident_id"]], None)
    assert water["estimable"] is False
    assert water["estimated_initial_water_liters"] is None


def test_authorization_gates_parameter_invalidation_and_simulated_vs_real() -> None:
    mgr = EmergencyResponseManager()
    inc_id = mgr.register_detection(
        latitude=11.41,
        longitude=76.70,
        detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
        observation_confidence=0.85,
        fire_probability=0.85,
        is_synthetic=True,
    )["incident"]["incident_id"]
    dsp = mgr.recommend_dispatch(inc_id)
    disp_id = dsp["dispatch_id"]

    # Unauthorized dispatch blocked
    with pytest.raises(PermissionError):
        mgr.execute_dispatch(disp_id, operator_id="cmd_01")

    # Approve
    approved = mgr.approve_dispatch(disp_id, operator_id="cmd_01")
    assert approved["status"] == DispatchStatus.APPROVED.value

    # Duplicate approval prevented
    with pytest.raises(ValueError):
        mgr.approve_dispatch(disp_id, operator_id="cmd_01")

    # Modifying destination invalidates prior approval
    modified = mgr.modify_dispatch_parameters(
        disp_id, operator_id="cmd_01", destination_lat=11.419, destination_lon=76.699
    )
    assert modified["status"] == DispatchStatus.PENDING_APPROVAL.value

    # Re-approve and execute (simulated)
    mgr.approve_dispatch(disp_id, operator_id="cmd_01")
    executed = mgr.execute_dispatch(disp_id, operator_id="cmd_01")
    assert executed["status"] == DispatchStatus.EN_ROUTE.value
    assert executed["execution_mode"] == DispatchStatus.SIMULATED_DISPATCH.value
    assert executed["is_real_dispatch"] is False

    # Advance telemetry -> arrival -> operation -> completion & replenishment check
    s1 = mgr.advance_dispatch(disp_id, step_fraction=0.5)
    assert s1["progress_pct"] == 50.0
    s2 = mgr.advance_dispatch(disp_id, step_fraction=0.5)
    assert s2["status"] == DispatchStatus.ARRIVED.value
    req = mgr.request_replenishment(disp_id, operator_id="cmd_01")
    assert req["status"] == DispatchStatus.PENDING_APPROVAL.value
    mgr.cancel_dispatch(disp_id, operator_id="cmd_01", reason="stood down")
    assert mgr.get_dispatch(disp_id)["status"] == DispatchStatus.CANCELLED.value
    assert len(mgr.get_audit_log()) >= 5

    # Synthetic incident must NEVER trigger real dispatch adapter
    real_mgr = EmergencyResponseManager(real_dispatch_adapter=_FakeRealDispatchAdapter())
    syn_inc = real_mgr.register_detection(
        latitude=11.41,
        longitude=76.70,
        detection_source=DetectionSourceType.SATELLITE_OBSERVED_HOTSPOT,
        observation_confidence=0.9,
        fire_probability=0.9,
        is_synthetic=True,
        human_confirmed=True,
    )["incident"]["incident_id"]
    syn_dsp = real_mgr.recommend_dispatch(syn_inc)["dispatch_id"]
    real_mgr.approve_dispatch(syn_dsp, operator_id="cmd_01")
    with pytest.raises(PermissionError):
        real_mgr.execute_dispatch(syn_dsp, operator_id="cmd_01")


def test_rejection_and_api_endpoints() -> None:
    client = TestClient(app)
    r_det = client.post(
        "/api/incidents/detect?latitude=11.421&longitude=76.711&is_synthetic=true&observation_confidence=0.85&fire_probability=0.82"
    )
    assert r_det.status_code == 200
    inc_id = r_det.json()["incident"]["incident_id"]

    assert client.get("/api/incidents").status_code == 200
    assert client.get(f"/api/incidents/{inc_id}").status_code == 200
    assert client.get("/api/vehicles").status_code == 200
    assert client.get("/api/resources/availability").status_code == 200
    assert client.get("/api/resources/water-sources").status_code == 200

    r_rec = client.post(f"/api/dispatch/recommend?incident_id={inc_id}")
    assert r_rec.status_code == 200
    disp_id = r_rec.json()["dispatch_id"]
    assert client.get(f"/api/routes/{disp_id}").status_code == 200
    assert client.get(f"/api/dispatch/{disp_id}/status").status_code == 200

    r_rej = client.post(f"/api/dispatch/{disp_id}/reject?operator_id=cmd_02&reason=false_alarm")
    assert r_rej.status_code == 200
    assert r_rej.json()["status"] == DispatchStatus.REJECTED.value
