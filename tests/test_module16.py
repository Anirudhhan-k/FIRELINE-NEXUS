from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.app import app
from module16 import DataProvenance, Module16RiskEngine, RiskClass, classify_risk_score


def test_risk_classification_tiers() -> None:
    assert classify_risk_score(0.10) == RiskClass.LOW
    assert classify_risk_score(0.30) == RiskClass.MODERATE
    assert classify_risk_score(0.50) == RiskClass.HIGH
    assert classify_risk_score(0.70) == RiskClass.VERY_HIGH
    assert classify_risk_score(0.90) == RiskClass.EXTREME


def test_multi_factor_assessment_and_missing_firms_graceful(tmp_path: Path) -> None:
    eng = Module16RiskEngine(
        data_dir="output",
        firms_db_path=tmp_path / "nonexistent.sqlite3",
    )
    res = eng.assess_risk(temp_offset_c=4.0, humidity_offset_pct=-10.0, wind_multiplier=1.4)
    assert res["grid_shape"] == [64, 64]
    assert 0.0 <= res["mean_risk_score"] <= 1.0
    assert sum(res["risk_class_distribution"].values()) == 4096
    assert len(res["high_risk_zones"]) == 8
    assert res["provenance"]["historical_firms"] == DataProvenance.UNAVAILABLE.value
    assert res["provenance"]["weather_inputs"] == DataProvenance.ESTIMATED.value


def test_forecast_horizons_and_uncertainty_monotonicity() -> None:
    eng = Module16RiskEngine(data_dir="output")
    fc = eng.forecast_horizons()
    h24 = fc["horizons"]["24h"]
    h48 = fc["horizons"]["48h"]
    h72 = fc["horizons"]["72h"]
    assert h24["mean_uncertainty"] < h48["mean_uncertainty"] < h72["mean_uncertainty"]
    assert fc["data_provenance"] == DataProvenance.ESTIMATED.value


def test_backtest_validation_and_missing_gt_handling(tmp_path: Path) -> None:
    eng_missing = Module16RiskEngine(data_dir="output", cal01_gt_path=tmp_path / "missing.csv")
    miss = eng_missing.run_backtest_validation()
    assert miss["available"] is False
    assert miss["data_provenance"] == DataProvenance.UNAVAILABLE.value

    eng = Module16RiskEngine(data_dir="output")
    val = eng.run_backtest_validation(seed=42)
    assert val["available"] is True
    assert val["temporal_holdout"]["available"] is True
    assert val["spatial_holdout"]["available"] is True
    for split in (val["temporal_holdout"], val["spatial_holdout"]):
        assert "roc_auc" in split["random_forest_model"]
        assert "pr_auc" in split["random_forest_model"]
        assert "brier_score" in split["random_forest_model"]
        assert "calibration_error" in split["random_forest_model"]
        assert "roc_auc" in split["baseline_heuristic"]


def test_module16_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v16/status").status_code == 200
    r_risk = client.post("/api/v16/risk-assessment?temp_offset_c=2.0")
    assert r_risk.status_code == 200
    assert r_risk.json()["grid_shape"] == [64, 64]

    r_fc = client.post("/api/v16/forecast")
    assert r_fc.status_code == 200
    assert set(r_fc.json()["horizons"].keys()) == {"24h", "48h", "72h"}

    r_val = client.post("/api/v16/validate?seed=42")
    assert r_val.status_code == 200
    assert r_val.json()["available"] is True
