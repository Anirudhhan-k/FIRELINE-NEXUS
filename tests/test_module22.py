from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import app
from module16.models import DataProvenance
from module22 import (
    Module22ValidationEngine,
    compute_spatial_fire_metrics,
    get_registered_model,
    list_registered_models,
)


def test_spatial_metrics_and_registry() -> None:
    pred = np.array([[1, 1], [0, 0]], dtype=bool)
    true = np.array([[1, 0], [1, 0]], dtype=bool)
    m = compute_spatial_fire_metrics(pred, true, pred_area_ha=2.0, true_area_ha=2.0)
    assert np.isclose(m["iou"], 1 / 3, atol=1e-3)
    assert np.isclose(m["dice"], 0.5, atol=1e-3)
    assert m["mae_ha"] == 0.0

    models = list_registered_models()
    assert len(models) >= 5
    assert get_registered_model("m16_risk_random_forest")["model_id"] == "m16_risk_random_forest"
    with pytest.raises(KeyError):
        get_registered_model("nonexistent_model")


def test_validation_calibration_xai_drift_and_reproducibility(tmp_path: Path) -> None:
    miss = Module22ValidationEngine("output", cal01_gt_path=tmp_path / "missing.csv").evaluate_probabilistic_model()
    assert miss["available"] is False
    assert miss["data_provenance"] == DataProvenance.UNAVAILABLE.value

    eng = Module22ValidationEngine("output")
    e1 = eng.evaluate_probabilistic_model(seed=42)
    e2 = eng.evaluate_probabilistic_model(seed=42)
    assert e1["available"] is True
    assert e1["uncalibrated_rf"]["roc_auc"] == e2["uncalibrated_rf"]["roc_auc"]
    assert e1["calibrated_rf"]["brier_score"] <= e1["baseline_heuristic"]["brier_score"]

    xai = eng.explain_model(seed=42, row=30, col=30)
    assert xai["available"] is True
    assert len(xai["global_permutation_importance"]) == 3
    assert "NOT physical causation" in xai["causation_disclaimer"]

    drift_ok = eng.detect_feature_drift()
    assert drift_ok["status"] == "STABLE"
    drift_high = eng.detect_feature_drift(temp_offset_c=8.0, humidity_offset_pct=-20.0, wind_multiplier=2.0)
    assert drift_high["drift_alert"] is True
    assert drift_high["status"] == "DRIFT_DETECTED"


def test_module22_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v22/registry").status_code == 200
    assert client.get("/api/v22/registry/m2_cellular_automaton").status_code == 200
    assert client.get("/api/v22/registry/missing").status_code == 404
    assert client.post("/api/v22/evaluate?seed=42").status_code == 200
    assert client.post("/api/v22/explain?seed=42&row=30&col=30").status_code == 200
    assert client.post("/api/v22/drift?temp_offset_c=5.0").status_code == 200
    r_rep = client.get("/api/v22/report?seed=42")
    assert r_rep.status_code == 200
    assert "Module 22 Scientific Validation Report" in r_rep.json()["markdown"]
    assert client.get("/api/v22/history").status_code == 200
