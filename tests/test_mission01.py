from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from core.evaluation_engine import EvaluationEngine
from integration.fire_adapter import create_member2_controller
from mission01 import (
    MISSION01_CELL_SIZE_M,
    MISSION01_DT_SECONDS,
    MISSION01_GRID_SIZE,
    AgentStatus,
    FirefightingUnit,
    GridAgentCoordinator,
    build_mission01_environment,
    evaluate_strategies,
    run_single_strategy,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEMBER1_DIR = PROJECT_ROOT / "output"


def test_mission01_64x64_100m_preprocessing():
    env = build_mission01_environment(MEMBER1_DIR, scenario_id="m01-test")
    assert env.bundle.grid.shape == (MISSION01_GRID_SIZE, MISSION01_GRID_SIZE)
    assert env.bundle.grid.resolution_m == MISSION01_CELL_SIZE_M == 100.0
    assert env.bundle.grid.crs == "EPSG:32643"
    assert env.preprocessing_log
    assert env.bundle.provenance.synthetic is True


def test_mission01_rejects_out_of_bounds_window():
    with pytest.raises(ValueError, match="window_origin"):
        build_mission01_environment(MEMBER1_DIR, window_origin=(80, 80))


def test_agent_lifecycle_movement_suppression_cooldown_and_resource_limits():
    env = build_mission01_environment(MEMBER1_DIR)
    ctrl = create_member2_controller(env.bundle, random_seed=42)
    ctrl.fire.ignite(32, 32, current_time=0.0)

    unit = FirefightingUnit(
        unit_id="U1",
        unit_type="fire_engine",
        row=32,
        col=30,  # 200m west of fire
        travel_speed_m_per_min=30.0,  # 300m per 10-min step -> arrives in 1 step
        suppression_capacity=2,
        suppression_radius_cells=1,
        max_resource=20.0,
        remaining_resource=20.0,
        resource_cost_per_suppression=15.0,
        cooldown_steps=1,
    )
    coord = GridAgentCoordinator([unit], cell_size_m=100.0)
    assert unit.status == AgentStatus.AVAILABLE

    assign_res = coord.assign_milp([(32, 32, 0.9)])
    assert len(assign_res["assignments"]) == 1
    assert unit.status == AgentStatus.ASSIGNED

    # Step 1: unit moves 200m to (32, 32), suppresses fire, enters COOLDOWN
    step1 = coord.step_units(ctrl, MISSION01_DT_SECONDS)
    assert step1["suppressed_cells"] >= 1
    assert unit.row == 32 and unit.col == 32
    assert unit.status == AgentStatus.COOLDOWN
    assert unit.remaining_resource == pytest.approx(5.0)

    # Step 2: cooldown expires -> AVAILABLE (but insufficient resource for another drop)
    coord.step_units(ctrl, MISSION01_DT_SECONDS)
    assert unit.status == AgentStatus.AVAILABLE
    assert coord._eligible_units() == []  # respects resource limit!


def test_agent_conflict_prevention_no_two_units_same_target():
    u1 = FirefightingUnit("U1", "fire_engine", 10, 10, 400.0, 3, 1, 100.0, 100.0, 10.0)
    u2 = FirefightingUnit("U2", "fire_engine", 10, 11, 400.0, 3, 1, 100.0, 100.0, 10.0)
    coord = GridAgentCoordinator([u1, u2], cell_size_m=100.0)
    res = coord.assign_milp([(12, 12, 0.95)])
    assert len(res["assignments"]) == 1
    assert len(res["unallocated_units"]) == 1


def test_mission01_deterministic_reproducibility():
    env = build_mission01_environment(MEMBER1_DIR)
    r1 = run_single_strategy(env, "OPTIMIZED", steps=6, seed=42)
    r2 = run_single_strategy(env, "OPTIMIZED", steps=6, seed=42)
    assert r1["total_burned_area_ha"] == r2["total_burned_area_ha"]
    assert r1["total_resource_consumed"] == r2["total_resource_consumed"]
    np.testing.assert_array_equal(r1["final_fire_state"], r2["final_fire_state"])


def test_mission01_4_scenario_comparison_and_metrics():
    result = evaluate_strategies(
        data_dir=str(MEMBER1_DIR),
        seeds=(42, 101),
        steps=8,
        dt_seconds=MISSION01_DT_SECONDS,
    )
    assert result["specification"]["grid_shape"] == [64, 64]
    assert result["specification"]["cell_resolution_m"] == 100.0
    assert result["specification"]["dt_seconds"] == 600.0
    strategies = [row["strategy"] for row in result["summary"]]
    assert strategies == ["BASELINE", "STATIC", "OPTIMIZED", "ADAPTIVE"]
    for row in result["summary"]:
        assert row["total_burned_area_ha_mean"] >= 0.0
        assert row["containment_time_min_mean"] > 0.0


def test_evaluation_engine_includes_pr_auc_and_log_loss():
    metrics = EvaluationEngine().evaluate_ground_truth_extended(
        np.array([0.1, 0.9, 0.8, 0.2]),
        np.array([0, 1, 1, 0]),
    )
    assert set(metrics) >= {"precision", "recall", "f1", "roc_auc", "pr_auc", "brier_score", "log_loss"}
    assert metrics["pr_auc"] == pytest.approx(1.0)
    assert metrics["log_loss"] < 0.25
