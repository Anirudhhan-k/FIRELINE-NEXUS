"""Automated tests for optimizer, nearest deployment, reallocation, and strategy comparison."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import BulldozerAgent, DroneAgent, FireEngineAgent, GroundCrewAgent, HelicopterAgent, create_agents
from models import AssignmentRole, AvailabilityStatus, fire_from_dict
from optimizer import (
    calculate_fire_priority,
    get_deployment_results,
    nearest_deployment,
    optimized_deployment,
    reallocate_agents,
)
from simulation_engine import WildfireCoordinationSimulator
from strategy_comparison import compare_strategies


def test_risk_based_prioritization():
    low_fire = fire_from_dict(
        {
            "fire_id": "F_LOW",
            "latitude": 11.40,
            "longitude": 76.70,
            "severity": "low",
            "fire_intensity": 20,
            "fire_area": 3,
            "spread_rate": 0.4,
            "wind_speed": 8,
            "vulnerable_assets": 0.1,
        }
    )
    crit_fire = fire_from_dict(
        {
            "fire_id": "F_CRIT",
            "latitude": 11.42,
            "longitude": 76.72,
            "severity": "critical",
            "fire_intensity": 95,
            "fire_area": 35,
            "spread_rate": 3.5,
            "wind_speed": 40,
            "vulnerable_assets": 0.95,
        }
    )
    p_low = calculate_fire_priority(low_fire)
    p_crit = calculate_fire_priority(crit_fire)
    assert p_crit["priority_score"] > p_low["priority_score"]
    assert p_crit["priority_label"] == "CRITICAL"


def test_nearest_agent_respects_accessibility_and_resources():
    # Very close engine has NO access to air-only fire; farther helicopter MUST be chosen
    near_engine = FireEngineAgent("FE_NEAR", "Near Engine", 11.400, 76.700)
    low_heli = HelicopterAgent("H_LOW", "Low Fuel Heli", 11.402, 76.700, remaining_fuel=40.0)
    good_heli = HelicopterAgent("H_OK", "Ready Heli", 11.425, 76.720, remaining_fuel=800.0)
    air_fire = fire_from_dict(
        {
            "fire_id": "F_AIR",
            "latitude": 11.401,
            "longitude": 76.700,
            "severity": "critical",
            "accessibility": "none",
            "terrain_type": "air_only",
        }
    )
    decisions = nearest_deployment([air_fire], [near_engine, low_heli, good_heli], apply_assignments=False)
    assert len(decisions) == 1
    assert decisions[0].selected_agent_id == "H_OK"
    rej_map = {r.agent_id: r.stage for r in decisions[0].rejected_candidates}
    assert rej_map["FE_NEAR"] == "accessibility"
    assert rej_map["H_LOW"] == "resource"


def test_optimized_deployment_no_duplicate_assignments_and_explanations():
    fires = [
        fire_from_dict({"fire_id": "F1", "latitude": 11.41, "longitude": 76.70, "severity": "critical", "accessibility": "none", "terrain_type": "air_only", "fire_intensity": 94}),
        fire_from_dict({"fire_id": "F2", "latitude": 11.42, "longitude": 76.71, "severity": "high", "accessibility": "good", "terrain_type": "forest_road", "fire_intensity": 75, "spread_rate": 2.4}),
        fire_from_dict({"fire_id": "F3", "latitude": 11.40, "longitude": 76.72, "severity": "low", "accessibility": "good", "terrain_type": "grassland", "fire_intensity": 25}),
    ]
    agents = create_agents()
    decisions = optimized_deployment(fires, agents, apply_assignments=True, assign_support_roles=True)
    selected_ids = [d.selected_agent_id for d in decisions if d.selected_agent_id is not None]
    # Zero duplicate assignments across all roles
    assert len(selected_ids) == len(set(selected_ids))

    # Critical air-only fire MUST get a helicopter
    f1_primary = next(d for d in decisions if d.fire_id == "F1" and d.role == AssignmentRole.PRIMARY_SUPPRESSION.value)
    assert f1_primary.selected_agent_type == "helicopter"
    assert "F1" in f1_primary.reason
    assert f1_primary.score_breakdown is not None

    # Serialize cleanly for external integration
    exported = get_deployment_results(decisions)
    assert exported["assigned_count"] == len(selected_ids)
    assert "assignments_by_fire" in exported


def test_dynamic_reallocation_protects_near_complete_mission():
    f_almost_done = fire_from_dict(
        {"fire_id": "F_DONE", "latitude": 11.41, "longitude": 76.70, "severity": "moderate", "containment_pct": 85.0}
    )
    f_new_crit = fire_from_dict(
        {"fire_id": "F_NEW", "latitude": 11.42, "longitude": 76.71, "severity": "critical", "accessibility": "good", "fire_intensity": 95}
    )
    busy_engine = FireEngineAgent("FE1", "Engine 1", 11.41, 76.70)
    busy_engine.assign_fire(f_almost_done, role=AssignmentRole.PRIMARY_SUPPRESSION.value)
    busy_engine.mission_progress_pct = 85.0

    recs = reallocate_agents([f_almost_done, f_new_crit], [busy_engine], trigger_reason="new_fire_appeared")
    assert len(recs) == 1
    assert recs[0].action == "keep_current"
    assert recs[0].should_interrupt is False


def test_dynamic_reallocation_handles_contained_and_unavailable():
    f_contained = fire_from_dict(
        {"fire_id": "F_OK", "latitude": 11.41, "longitude": 76.70, "severity": "low", "status": "contained", "containment_pct": 100.0}
    )
    crew = GroundCrewAgent("GC1", "Crew 1", 11.41, 76.70)
    crew.assign_fire(f_contained)
    recs = reallocate_agents([f_contained], [crew], trigger_reason="fire_contained")
    assert any(r.action == "recall_to_base" and r.agent_id == "GC1" for r in recs)

    engine = FireEngineAgent("FE1", "Engine 1", 11.41, 76.70)
    engine.availability = AvailabilityStatus.UNAVAILABLE.value
    engine.assigned_fire_id = "F_OTHER"
    recs2 = reallocate_agents([f_contained], [engine], trigger_reason="agent_unavailable")
    assert any(r.trigger_reason == "agent_unavailable" for r in recs2)


def test_manual_override_enforces_safety_and_logs():
    sim = WildfireCoordinationSimulator(auto_deploy=False)
    # Trying to manually assign bulldozer as suppression to air-only fire F06 MUST fail
    ok, msg = sim.manual_assign("B01", "F06", operator_note="Invalid override test")
    assert ok is False
    assert "blocked" in msg.lower()

    # Valid manual override (H01 -> F06) succeeds and records is_manual_override=True
    ok2, _ = sim.manual_assign("H01", "F06", operator_note="Commander priority air drop")
    assert ok2 is True
    assert any(e.is_manual_override and e.agent_id == "H01" for e in sim.mission_log)


def test_strategy_comparison_reproducible_real_runs():
    res1 = compare_strategies(scenario_name="Standard Multi-Fire", seeds=(42,), max_steps=16, step_minutes=5.0)
    res2 = compare_strategies(scenario_name="Standard Multi-Fire", seeds=(42,), max_steps=16, step_minutes=5.0)
    assert set(res1["summary_df"]["strategy"].tolist()) == {"random", "nearest", "optimized"}
    # Same seed must produce identical actual metrics
    assert res1["summary_records"] == res2["summary_records"]


def test_get_deployment_results_preserves_multi_role_assignments():
    fires = [
        fire_from_dict({"fire_id": "F1", "latitude": 11.41, "longitude": 76.70, "severity": "high", "accessibility": "good", "fire_intensity": 80, "spread_rate": 2.5}),
    ]
    agents = create_agents()
    decs = optimized_deployment(fires, agents, apply_assignments=False, assign_support_roles=True)
    res = get_deployment_results(decs)
    assigned_count = sum(1 for d in decs if d.selected_agent_id is not None)
    assert res["assigned_count"] == assigned_count
    assert len(res["all_assignments_by_fire"]["F1"]) == assigned_count
    # assignments_by_fire MUST keep the primary suppression assignment, not overwrite it with support units
    assert res["assignments_by_fire"]["F1"]["role"] == AssignmentRole.PRIMARY_SUPPRESSION.value


def test_reallocate_agents_accepts_dict_weights_and_checks_safety():
    f_crit = fire_from_dict({"fire_id": "F_AIR", "latitude": 11.45, "longitude": 76.64, "severity": "critical", "accessibility": "none", "terrain_type": "air_only"})
    drone = DroneAgent("DR1", "Drone 1", 11.41, 76.70)
    recs = reallocate_agents(
        [f_crit],
        [drone],
        weights={"risk_weight": 0.7, "accessibility_weight": 0.2, "resource_weight": 0.1},
    )
    assert isinstance(recs, list)

    # Simulator apply_reallocation must block putting a bulldozer onto an air-only fire
    sim = WildfireCoordinationSimulator(auto_deploy=False)
    sim.inject_new_fire({"fire_id": "F_AIR_ONLY", "latitude": 11.46, "longitude": 76.62, "severity": "critical", "accessibility": "none", "terrain_type": "air_only"})
    from models import ReallocationRecommendation
    bad_rec = ReallocationRecommendation(
        recommendation_id="REA-TEST",
        trigger_reason="test",
        agent_id="B01",
        agent_type="bulldozer",
        current_fire_id=None,
        proposed_fire_id="F_AIR_ONLY",
        action="dispatch_reserve",
        score_delta=0.5,
        current_mission_progress_pct=0.0,
        should_interrupt=False,
        explanation="Invalid dozer test",
    )
    sim.reallocation_queue.append(bad_rec)
    ok, msg = sim.apply_reallocation("REA-TEST")
    assert ok is False
    assert "blocked" in msg.lower()


def test_load_external_fires_resets_fleet_and_wind_is_non_compounding():
    sim = WildfireCoordinationSimulator(auto_deploy=True)
    sim.step(5.0)
    assert sim.elapsed_min == 5.0
    sim.load_external_fires(
        [{"fire_id": "EXT1", "latitude": 11.42, "longitude": 76.71, "severity": "high"}],
        label="Test External",
    )
    assert sim.elapsed_min == 0.0
    assert sim.step_count == 0
    assert all(a.assigned_fire_id is None for a in sim.agents)

    f = sim.get_fire("EXT1")
    initial_spread = f.spread_rate
    sim.update_wind(40.0, "NE")
    sim.update_wind(15.0, "NE")  # shift back to default wind speed (15.0)
    assert abs(f.spread_rate - initial_spread) < 0.05
