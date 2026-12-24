from __future__ import annotations

import api.app as api


def test_integrated_api_state_and_advance() -> None:
    started = api.start_integrated(api.IntegratedStartRequest(
        ignition_points=[(50, 50)], scenario_id="api-test", seed=42
    ))
    assert started["simulation"]["scenario_id"] == "api-test"
    assert started["prediction"]["scenario_id"] == "api-test"
    state = api.integrated_state()
    assert state["environment"]["grid"]["crs"] == "EPSG:32643"
    advanced = api.advance_integrated(api.IntegratedAdvanceRequest(steps=1, dt=300.0))
    assert advanced["simulation"]["step"] >= 1


def test_integrated_api_rejects_mission_without_intervention() -> None:
    api.start_integrated(api.IntegratedStartRequest(
        ignition_points=[(50, 50)], scenario_id="api-reject", seed=42
    ))
    pending = api.integrated_coordination().get("pending_decisions", [])
    assert pending
    response = api.reject_integrated_mission(
        pending[0]["decision_id"], api.MissionActionRequest(operator_note="unsafe")
    )
    assert response["action"]["status"] == "rejected"
    assert response["state"]["intervention_history"] == []
