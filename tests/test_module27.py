from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app
from module16 import DataProvenance
from module27 import PredictiveIntelligenceEngine


def test_unified_prediction_horizons_and_provenance() -> None:
    eng = PredictiveIntelligenceEngine()
    assert len(eng.get_model_inventory()) >= 5

    p_24 = eng.run_unified_prediction(horizon="24h", scenario_preset="baseline")
    assert p_24["is_hypothetical_scenario"] is False
    assert p_24["data_provenance"] == DataProvenance.ESTIMATED.value
    assert p_24["requires_human_authorization"] is True

    p_60 = eng.run_unified_prediction(horizon="60m", scenario_preset="dry_conditions", checkpoint_step=6)
    assert p_60["is_hypothetical_scenario"] is True
    assert p_60["data_provenance"] == DataProvenance.SIMULATED.value
    assert p_60["model_id"] == "blackout_reconstruction_forecaster"

    with pytest.raises(ValueError):
        eng.run_unified_prediction(horizon="999h")

    comp = eng.compare_prediction_scenarios(horizon="24h")
    assert len(comp["scenarios"]) == 5

    demo = eng.run_nilgiris_predictive_demo()
    assert demo["classification"] == "DEMONSTRATION_SIMULATED_AND_ESTIMATED"
    assert demo["compatible_simulation"]["burned_area_ha"] >= 1.0


def test_module27_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v27/inventory").status_code == 200
    assert client.post("/api/v27/predict?horizon=24h&scenario_preset=baseline").status_code == 200
    assert client.post("/api/v27/predict?horizon=bad").status_code == 400
    assert client.post("/api/v27/scenarios/compare?horizon=24h").status_code == 200
    assert client.get("/api/v27/history").status_code == 200
    assert client.post("/api/v27/demo/nilgiris").status_code == 200
