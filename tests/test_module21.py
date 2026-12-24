from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app
from module16.models import DataProvenance
from module21 import ExperimentStatus, ScenarioConfig, ScenarioLaboratory


def test_seed_reproducibility_and_multi_ignition() -> None:
    lab = ScenarioLaboratory("output", max_workers=2)
    c1 = ScenarioConfig(name="Repro-A", ignition_points=[(28, 28), (34, 34)], seed=77, steps=4)
    c2 = ScenarioConfig(name="Repro-B", ignition_points=[(28, 28), (34, 34)], seed=77, steps=4)
    r1 = lab.run_single_scenario(c1)
    r2 = lab.run_single_scenario(c2)
    assert r1["burned_area_ha"] == r2["burned_area_ha"]
    assert r1["provenance"] == DataProvenance.SIMULATED.value


def test_parallel_batch_monte_carlo_sensitivity_and_pareto() -> None:
    lab = ScenarioLaboratory("output", max_workers=2)
    mc = lab.run_monte_carlo(n_runs=6, base_seed=101, steps=3)
    assert mc["n_runs"] == 6
    assert mc["burned_area_ha_stats"]["p10"] <= mc["burned_area_ha_stats"]["p50"] <= mc["burned_area_ha_stats"]["p90"]
    assert mc["data_provenance"] == DataProvenance.SIMULATED.value

    sens = lab.run_sensitivity_analysis(steps=3, seed=42)
    assert len(sens["rankings"]) == 4
    assert sens["rankings"][0]["sensitivity_swing_ha"] >= sens["rankings"][-1]["sensitivity_swing_ha"]

    par = lab.compare_strategies_pareto(steps=4, seed=42)
    assert len(par["strategies"]) == 5
    assert len(par["pareto_frontier_strategies"]) >= 1
    assert par["requires_human_authorization"] is True

    exp_id = par["experiment_id"]
    md = lab.export_report_markdown(exp_id)
    assert "Module 21 Experiment Report" in md
    cancelled = lab.cancel_experiment(exp_id)
    assert cancelled["status"] == ExperimentStatus.CANCELLED.value


def test_module21_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v21/status").status_code == 200
    assert client.post("/api/v21/scenarios/run?steps=3&seed=42").status_code == 200
    assert client.post("/api/v21/monte-carlo?n_runs=4&steps=2").status_code == 200
    assert client.post("/api/v21/sensitivity?steps=2").status_code == 200
    r_par = client.post("/api/v21/pareto?steps=3")
    assert r_par.status_code == 200
    exp_id = r_par.json()["experiment_id"]
    assert client.get(f"/api/v21/experiments/{exp_id}").status_code == 200
    assert client.get(f"/api/v21/experiments/{exp_id}/report").status_code == 200
    assert client.get("/api/v21/history").status_code == 200
    assert client.get("/api/v21/experiments/MISSING").status_code == 404
