from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app
from mission01.agent_coordinator import GridAgentCoordinator, default_mission01_fleet
from mission01.scenario_evaluator import evaluate_adaptive_stress_suite


def test_event_driven_reassessment_constraints_and_audit():
    fleet = default_mission01_fleet((64, 64))
    coord = GridAgentCoordinator(fleet, cell_size_m=100.0)
    # Initial assignment
    coord.assign_milp([(12, 12, 0.5), (12, 13, 0.5)], allow_reassign_moving=True)
    # Event-driven reassessment with blocked target & failed unit
    res = coord.reassess_and_reallocate(
        [(12, 12, 0.5), (50, 50, 0.99)],
        trigger_event="SECONDARY_IGNITION+RESOURCE_FAILURE+ROUTE_BLOCKED",
        blocked_targets={(12, 12)},
        failed_unit_ids={"HELI-01"},
        step_idx=2,
    )
    assert "executed_reassignments" in res
    assert len(coord.reassignment_audit) >= 1
    heli = next(u for u in coord.units if u.unit_id == "HELI-01")
    assert heli.remaining_resource == 0.0


def test_adaptive_stress_suite_and_api():
    res = evaluate_adaptive_stress_suite(seeds=(42, 101))
    assert len(res["summary"]) == 9
    assert len(res["decision_audit"]) > 0

    client = TestClient(app)
    r_suite = client.post("/api/adaptive/stress-suite?steps=6")
    assert r_suite.status_code == 200
    assert len(r_suite.json()["summary"]) == 9

    r_dec = client.get("/api/adaptive/decisions")
    assert r_dec.status_code == 200
    assert "decisions" in r_dec.json()
