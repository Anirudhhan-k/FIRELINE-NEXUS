from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app
from module29 import (
    EvacuationIntelligenceEngine,
    EvacuationZoneStatus,
    PlanApprovalStatus,
    RouteVerificationStatus,
    ShelterStatus,
)


def test_zones_shelters_routes_and_safety_guards() -> None:
    eng = EvacuationIntelligenceEngine()
    # Unverified shelters never invent capacity
    for s in eng.list_shelters():
        assert s["operating_status"] == ShelterStatus.UNVERIFIED.value
        assert s["verified_capacity"] is None

    # Invalid polygon rejected
    with pytest.raises(ValueError):
        eng.create_zone(name="Bad Poly", polygon=[[11.4, 76.7]])

    z = eng.create_zone(
        name="Ooty Sector A",
        polygon=[[11.39, 76.68], [11.39, 76.72], [11.43, 76.72], [11.43, 76.68]],
        operator_id="op1",
    )
    assert z["is_government_order"] is False
    eng.update_zone_status(z["zone_id"], status=EvacuationZoneStatus.PREPARATION, operator_id="op1", rationale="Pre-stage")

    # Route without live traffic is marked UNVERIFIED, never safe
    rt = eng.assess_routes(origin_lat=11.41, origin_lon=76.70, shelter_id="SHL-OOTY-RACE")
    assert rt["route_verification_status"] == RouteVerificationStatus.UNVERIFIED.value
    assert rt["has_live_traffic_data"] is False

    # Scenario sim explicitly labeled SIMULATION / DEMONSTRATION ONLY
    sim = eng.simulate_evacuation_scenario(zone_id=z["zone_id"], estimated_demand_people=800)
    assert sim["classification"] == "SIMULATION / DEMONSTRATION ONLY"
    assert sim["unserved_demand_people"] is None  # no verified shelter capacities yet

    # External messaging blocked without approved plan
    plan = eng.create_plan(zone_id=z["zone_id"], created_by="op1")
    with pytest.raises(PermissionError):
        eng.draft_and_send_message(plan_id=plan["plan_id"], channel="sms", approved=False)

    eng.review_plan(plan["plan_id"], action="approve", operator_id="cmd1", rationale="Approved")
    msg = eng.draft_and_send_message(plan_id=plan["plan_id"], channel="sms", operator_id="cmd1", approved=True)
    assert msg["delivery_status"] == "FAILED_PROVIDER_UNCONFIGURED"

    demo = eng.run_nilgiris_evacuation_demo()
    assert demo["approved_plan"]["approval_status"] == PlanApprovalStatus.APPROVED.value


def test_module29_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/evacuation/overview").status_code == 200
    assert client.get("/api/evacuation/shelters").status_code == 200
    r_z = client.post(
        "/api/evacuation/zones",
        json={"name": "API Zone", "polygon": [[11.39, 76.68], [11.39, 76.72], [11.43, 76.72]]},
    )
    assert r_z.status_code == 200
    zid = r_z.json()["zone_id"]
    assert client.post(f"/api/evacuation/scenarios?zone_id={zid}").status_code == 200
    assert client.post("/api/evacuation/routes").status_code == 200
    assert client.post("/api/evacuation/demo/nilgiris").status_code == 200
    assert client.delete(f"/api/evacuation/zones/{zid}").status_code == 200
