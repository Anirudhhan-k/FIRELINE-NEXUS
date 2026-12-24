"""Reproducible 4-scenario comparison & quantitative evaluation engine for Mission 01."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from integration.fire_adapter import create_member2_controller

from .agent_coordinator import GridAgentCoordinator, default_mission01_fleet, default_realistic_mission01_fleet
from .data_pipeline import (
    MISSION01_CELL_SIZE_M,
    MISSION01_DT_SECONDS,
    Mission01Environment,
    build_mission01_environment,
)

SCENARIO_STRATEGIES = ("BASELINE", "STATIC", "OPTIMIZED", "ADAPTIVE")


def _safe_pct_improvement(baseline: float, candidate: float, *, lower_is_better: bool) -> Optional[float]:
    if not np.isfinite(baseline) or not np.isfinite(candidate) or baseline == 0.0:
        return None
    if lower_is_better:
        return float(((baseline - candidate) / baseline) * 100.0)
    return float(((candidate - baseline) / baseline) * 100.0)


def _extract_scored_targets(controller, risk_grid: Optional[np.ndarray] = None) -> list[tuple[int, int, float]]:
    state = controller.fire.get_state()
    burning = np.argwhere(state == 1)
    targets: list[tuple[int, int, float]] = []
    for r, c in burning:
        r_i, c_i = int(r), int(c)
        intensity = float(controller.intensity[r_i, c_i])
        risk_v = float(risk_grid[r_i, c_i]) if (risk_grid is not None and np.isfinite(risk_grid[r_i, c_i])) else 0.5
        score = max(0.05, 0.6 * max(intensity, 0.2) + 0.4 * risk_v)
        targets.append((r_i, c_i, score))
    targets.sort(key=lambda item: (-item[2], item[0], item[1]))
    return targets[:30]


def run_single_strategy(
    env: Mission01Environment,
    strategy: str,
    *,
    ignition_points: Iterable[Sequence[int]] = ((32, 32), (32, 33), (33, 32)),
    steps: int = 12,
    dt_seconds: float = MISSION01_DT_SECONDS,
    seed: int = 42,
    spread_rates: Optional[dict[int, float]] = None,
    wind_shift_step: Optional[int] = None,
    wind_shift_direction: Optional[float] = None,
) -> dict[str, Any]:
    """Execute one deterministic 64x64x100m simulation under the chosen strategy."""
    strat = strategy.upper()
    if strat not in SCENARIO_STRATEGIES:
        raise ValueError(f"Unknown strategy '{strategy}'; expected {SCENARIO_STRATEGIES}")

    t0 = perf_counter()
    rates = spread_rates or {0: 0.0, 1: 0.065, 2: 0.048, 3: 0.036, 4: 0.034}
    controller = create_member2_controller(
        env.bundle,
        random_seed=int(seed),
        default_burn_duration_s=3600.0,
        spread_rates=rates,
        fuel_parameters={
            1: {"consumption_rate": 0.0008, "burn_duration": 2400.0},
            2: {"consumption_rate": 0.0007, "burn_duration": 3000.0},
            3: {"consumption_rate": 0.0006, "burn_duration": 3600.0},
            4: {"consumption_rate": 0.0006, "burn_duration": 2400.0},
        },
    )
    accepted_ign = []
    for pt in ignition_points:
        r, c = int(pt[0]), int(pt[1])
        if controller.fire.ignite(r, c, current_time=0.0):
            accepted_ign.append((r, c))
    if not accepted_ign:
        raise ValueError("No valid burnable ignition points supplied")
    controller._update_intensity_and_perimeter()

    units = default_mission01_fleet(env.bundle.grid.shape)
    coordinator = GridAgentCoordinator(units, cell_size_m=MISSION01_CELL_SIZE_M)
    initial_total_resource = sum(u.max_resource for u in units)

    # Static assignment happens once at t=0
    if strat == "STATIC":
        static_targets = [(r, c) for r, c in accepted_ign]
        # Add immediate burnable neighbors if fleet > initial ignitions
        for r, c in list(accepted_ign):
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < 64 and 0 <= nc < 64 and env.bundle.is_burnable[nr, nc]:
                    static_targets.append((nr, nc))
        coordinator.assign_static(static_targets)

    containment_time_min: Optional[float] = None
    timeline: list[dict[str, Any]] = []
    total_suppressed = 0

    for step_idx in range(1, int(steps) + 1):
        # Optional dynamic wind shift (identical across all strategies)
        if wind_shift_step is not None and step_idx == wind_shift_step and wind_shift_direction is not None:
            controller.wind.direction = float(np.mod(wind_shift_direction, 360.0))

        if strat == "OPTIMIZED":
            scored = _extract_scored_targets(controller)
            coordinator.assign_milp(scored, allow_reassign_moving=False)
        elif strat == "ADAPTIVE":
            scored = _extract_scored_targets(controller)
            coordinator.assign_milp(scored, allow_reassign_moving=True)

        if strat != "BASELINE":
            step_agent_info = coordinator.step_units(controller, dt_seconds)
            total_suppressed += int(step_agent_info["suppressed_cells"])

        snap = controller.step(dt_seconds)
        active = int(snap["active_fire_count"])
        sim_min = float(snap["simulation_time"]) / 60.0
        if active == 0 and containment_time_min is None:
            containment_time_min = sim_min

        timeline.append(
            {
                "step": step_idx,
                "time_min": sim_min,
                "active_cells": active,
                "burned_cells": int(snap["burned_area_cells"]),
                "burned_area_ha": float(snap["burned_area_ha"]),
                "perimeter_m": float(snap["perimeter_length_m"]),
                "total_suppressed": total_suppressed,
            }
        )

    final_snap = controller.get_snapshot()
    state = controller.fire.get_state()
    affected_cells = int(np.count_nonzero(state >= 1))
    cell_area_ha = (MISSION01_CELL_SIZE_M * MISSION01_CELL_SIZE_M) / 10000.0
    total_burned_ha = float(affected_cells * cell_area_ha)
    duration_hr = (int(steps) * float(dt_seconds)) / 3600.0
    spread_rate_ha_hr = float(total_burned_ha / max(duration_hr, 1e-6))

    total_consumed = float(sum(u.total_consumed for u in units))
    total_travel_m = float(sum(u.total_distance_m for u in units))
    active_units_used = sum(1 for u in units if u.total_distance_m > 0 or u.total_consumed > 0)
    resource_util_pct = float((total_consumed / max(initial_total_resource, 1e-6)) * 100.0)
    suppression_eff_pct = float(
        (total_suppressed / max(affected_cells + total_suppressed, 1)) * 100.0
    )

    wall_s = perf_counter() - t0
    return {
        "strategy": strat,
        "seed": int(seed),
        "grid_shape": [64, 64],
        "cell_resolution_m": MISSION01_CELL_SIZE_M,
        "dt_seconds": float(dt_seconds),
        "steps": int(steps),
        "total_burned_area_ha": round(total_burned_ha, 4),
        "affected_cells": affected_cells,
        "remaining_active_cells": int(final_snap["active_fire_count"]),
        "containment_time_min": containment_time_min if containment_time_min is not None else float(steps * dt_seconds / 60.0),
        "contained_within_horizon": containment_time_min is not None,
        "total_resource_consumed": round(total_consumed, 2),
        "total_travel_distance_m": round(total_travel_m, 1),
        "active_units_used": active_units_used,
        "total_suppressed_cells": total_suppressed,
        "suppression_effectiveness_pct": round(suppression_eff_pct, 2),
        "fire_spread_rate_ha_hr": round(spread_rate_ha_hr, 4),
        "resource_utilization_pct": round(resource_util_pct, 2),
        "wall_seconds": round(wall_s, 4),
        "timeline": timeline,
        "final_fire_state": state,
        "units": [u.to_dict() for u in units],
    }


def evaluate_strategies(
    *,
    data_dir: str = "output",
    seeds: Sequence[int] = (42, 101, 202),
    steps: int = 12,
    dt_seconds: float = MISSION01_DT_SECONDS,
    ignition_points: Iterable[Sequence[int]] = ((32, 32), (32, 33), (33, 32)),
    wind_shift_step: Optional[int] = 4,
    wind_shift_direction: Optional[float] = 135.0,
) -> dict[str, Any]:
    """Run BASELINE, STATIC, OPTIMIZED, and ADAPTIVE over identical seeds and compare."""
    env = build_mission01_environment(data_dir=data_dir)
    per_strategy_runs: dict[str, list[dict[str, Any]]] = {s: [] for s in SCENARIO_STRATEGIES}

    for seed in seeds:
        for strat in SCENARIO_STRATEGIES:
            run = run_single_strategy(
                env,
                strat,
                ignition_points=ignition_points,
                steps=steps,
                dt_seconds=dt_seconds,
                seed=int(seed),
                wind_shift_step=wind_shift_step,
                wind_shift_direction=wind_shift_direction,
            )
            per_strategy_runs[strat].append(run)

    summary_rows: list[dict[str, Any]] = []
    baseline_means: dict[str, float] = {}

    metric_specs = [
        ("total_burned_area_ha", True),
        ("containment_time_min", True),
        ("total_resource_consumed", True),
        ("total_travel_distance_m", True),
        ("remaining_active_cells", True),
        ("fire_spread_rate_ha_hr", True),
        ("suppression_effectiveness_pct", False),
        ("resource_utilization_pct", True),
    ]

    for strat in SCENARIO_STRATEGIES:
        runs = per_strategy_runs[strat]
        row: dict[str, Any] = {"strategy": strat, "n_seeds": len(runs)}
        for m_key, _lower in metric_specs:
            vals = np.array([float(r[m_key]) for r in runs], dtype=np.float64)
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci95 = float(1.96 * std_v / np.sqrt(len(vals))) if len(vals) > 1 else 0.0
            row[f"{m_key}_mean"] = round(mean_v, 4)
            row[f"{m_key}_std"] = round(std_v, 4)
            row[f"{m_key}_ci95"] = round(ci95, 4)
            if strat == "BASELINE":
                baseline_means[m_key] = mean_v

        # Operational efficiency: ha saved vs baseline per unit resource consumed
        burned_saved = max(0.0, baseline_means.get("total_burned_area_ha", 0.0) - row["total_burned_area_ha_mean"])
        cons = row["total_resource_consumed_mean"]
        row["operational_efficiency_ha_per_unit"] = round(burned_saved / cons, 5) if cons > 0 else 0.0
        row["active_units_mean"] = round(float(np.mean([r["active_units_used"] for r in runs])), 2)

        # Honest % improvement vs BASELINE
        for m_key, lower in metric_specs:
            imp = _safe_pct_improvement(baseline_means[m_key], row[f"{m_key}_mean"], lower_is_better=lower)
            row[f"{m_key}_improvement_pct"] = round(imp, 2) if imp is not None else None
        summary_rows.append(row)

    return {
        "specification": {
            "grid_shape": [64, 64],
            "cell_resolution_m": MISSION01_CELL_SIZE_M,
            "dt_seconds": float(dt_seconds),
            "steps": int(steps),
            "horizon_minutes": float(steps * dt_seconds / 60.0),
            "seeds": [int(s) for s in seeds],
            "ignition_points": [list(pt) for pt in ignition_points],
        },
        "environment_provenance": {
            "source": env.bundle.provenance.source,
            "synthetic": env.bundle.provenance.synthetic,
            "crs": env.bundle.grid.crs,
            "window_origin": list(env.source_window_origin),
            "preprocessing_log": env.preprocessing_log,
        },
        "summary": summary_rows,
        "runs_by_strategy": {
            strat: [
                {k: v for k, v in r.items() if k != "final_fire_state"}
                for r in runs
            ]
            for strat, runs in per_strategy_runs.items()
        },
    }


def evaluate_delayed_ignition_stress_scenario(
    *,
    data_dir: str = "output",
    seeds: Sequence[int] = (42, 101, 202),
    steps: int = 12,
    dt_seconds: float = MISSION01_DT_SECONDS,
    response_delay_steps: int = 2,
    wind_shift_step: int = 2,
    wind_shift_direction: float = 135.0,
    ignition_points: Iterable[Sequence[int]] = ((32, 32), (32, 33), (33, 32)),
) -> dict[str, Any]:
    """Delayed-containment stress test where wind shifts while the fire is actively expanding."""
    env = build_mission01_environment(data_dir=data_dir)
    strategies = ("BASELINE", "OPTIMIZED", "ADAPTIVE")
    runs_out: list[dict[str, Any]] = []

    for seed in seeds:
        for strat in strategies:
            rates = {0: 0.0, 1: 0.085, 2: 0.065, 3: 0.050, 4: 0.045}
            ctrl = create_member2_controller(
                env.bundle,
                random_seed=int(seed),
                default_burn_duration_s=3600.0,
                spread_rates=rates,
                fuel_parameters={
                    1: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                    2: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                    3: {"consumption_rate": 0.0004, "burn_duration": 3600.0},
                    4: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                },
            )
            for pt in ignition_points:
                ctrl.fire.ignite(int(pt[0]), int(pt[1]), current_time=0.0)
            ctrl._update_intensity_and_perimeter()

            units = default_mission01_fleet(env.bundle.grid.shape)
            coord = GridAgentCoordinator(units, cell_size_m=MISSION01_CELL_SIZE_M)
            containment_min: Optional[float] = None
            active_at_wind_shift = 0
            reassignments = 0
            first_post_shift_response_min: Optional[float] = None
            prev_assignments: dict[str, Any] = {}

            for step_idx in range(1, int(steps) + 1):
                if step_idx == wind_shift_step:
                    ctrl.wind.direction = float(np.mod(wind_shift_direction, 360.0))
                    active_at_wind_shift = int(np.count_nonzero(ctrl.fire.get_state() == 1))

                if step_idx >= response_delay_steps and strat in {"OPTIMIZED", "ADAPTIVE"}:
                    scored = _extract_scored_targets(ctrl)
                    coord.assign_milp(scored, allow_reassign_moving=(strat == "ADAPTIVE"))
                    curr_assignments = {u.unit_id: u.assigned_target for u in units}
                    for uid, tgt in curr_assignments.items():
                        if uid in prev_assignments and prev_assignments[uid] != tgt and tgt is not None:
                            reassignments += 1
                    prev_assignments = curr_assignments
                    if step_idx >= wind_shift_step and first_post_shift_response_min is None and scored:
                        first_post_shift_response_min = float((step_idx - wind_shift_step) * dt_seconds / 60.0)
                    coord.step_units(ctrl, dt_seconds)

                snap = ctrl.step(dt_seconds)
                if int(snap["active_fire_count"]) == 0 and containment_min is None:
                    containment_min = float(snap["simulation_time"]) / 60.0

            affected = int(np.count_nonzero(ctrl.fire.get_state() >= 1))
            burned_ha = float(affected * (MISSION01_CELL_SIZE_M * MISSION01_CELL_SIZE_M) / 10000.0)
            runs_out.append(
                {
                    "strategy": strat,
                    "seed": int(seed),
                    "active_cells_at_wind_shift": active_at_wind_shift,
                    "total_burned_area_ha": round(burned_ha, 3),
                    "containment_time_min": containment_min if containment_min is not None else float(steps * dt_seconds / 60.0),
                    "total_resource_consumed": round(float(sum(u.total_consumed for u in units)), 2),
                    "total_travel_distance_m": round(float(sum(u.total_distance_m for u in units)), 1),
                    "response_time_after_wind_shift_min": first_post_shift_response_min,
                    "strategy_reassignments": reassignments,
                }
            )

    summary = []
    base_area = float(np.mean([r["total_burned_area_ha"] for r in runs_out if r["strategy"] == "BASELINE"]))
    for strat in strategies:
        sr = [r for r in runs_out if r["strategy"] == strat]
        mean_area = float(np.mean([r["total_burned_area_ha"] for r in sr]))
        summary.append(
            {
                "strategy": strat,
                "mean_burned_area_ha": round(mean_area, 3),
                "mean_containment_min": round(float(np.mean([r["containment_time_min"] for r in sr])), 2),
                "mean_resource_consumed": round(float(np.mean([r["total_resource_consumed"] for r in sr])), 2),
                "mean_travel_distance_m": round(float(np.mean([r["total_travel_distance_m"] for r in sr])), 1),
                "mean_reassignments": round(float(np.mean([r["strategy_reassignments"] for r in sr])), 2),
                "active_cells_at_wind_shift": int(sr[0]["active_cells_at_wind_shift"]),
                "improvement_vs_baseline_pct": round(((base_area - mean_area) / max(base_area, 1e-6)) * 100.0, 2),
            }
        )

    return {
        "scenario_config": {
            "seeds": list(seeds),
            "steps": steps,
            "response_delay_steps": response_delay_steps,
            "wind_shift_step": wind_shift_step,
            "wind_shift_direction": wind_shift_direction,
        },
        "summary": summary,
        "runs": runs_out,
    }


def evaluate_adaptive_stress_suite(
    *,
    data_dir: str = "output",
    seeds: Sequence[int] = (42, 101, 202),
    steps: int = 12,
    dt_seconds: float = MISSION01_DT_SECONDS,
) -> dict[str, Any]:
    """Compare BASELINE, OPTIMIZED, and ADAPTIVE across multi-front, wind-surge, resource-failure & blocked-route stress scenarios."""
    env = build_mission01_environment(data_dir=data_dir)
    scenarios = [
        {
            "scenario_name": "MULTI_FRONT_SECONDARY_IGNITION",
            "initial_ignitions": [(12, 12), (12, 13)],
            "secondary_step": 2,
            "secondary_ignitions": [(50, 50), (50, 51), (51, 50)],
            "wind_shift_step": 2,
            "wind_shift_dir": 135.0,
            "wind_shift_speed": 12.0,
            "failed_unit_step": None,
            "failed_units": set(),
            "blocked_step": None,
            "blocked_targets": set(),
        },
        {
            "scenario_name": "RESOURCE_FAILURE_AND_WIND_SURGE",
            "initial_ignitions": [(14, 14), (48, 48)],
            "secondary_step": None,
            "secondary_ignitions": [],
            "wind_shift_step": 2,
            "wind_shift_dir": 225.0,
            "wind_shift_speed": 14.0,
            "failed_unit_step": 2,
            "failed_units": {"HELI-01"},
            "blocked_step": None,
            "blocked_targets": set(),
        },
        {
            "scenario_name": "ROUTE_BLOCKED_AND_INFRA_THREAT",
            "initial_ignitions": [(20, 20), (44, 44)],
            "secondary_step": None,
            "secondary_ignitions": [],
            "wind_shift_step": 3,
            "wind_shift_dir": 90.0,
            "wind_shift_speed": 11.0,
            "failed_unit_step": None,
            "failed_units": set(),
            "blocked_step": 2,
            "blocked_targets": {(20, 20)},
        },
    ]

    all_runs: list[dict[str, Any]] = []
    all_audits: list[dict[str, Any]] = []

    for sc in scenarios:
        for seed in seeds:
            for strat in ("BASELINE", "OPTIMIZED", "ADAPTIVE"):
                rates = {0: 0.0, 1: 0.085, 2: 0.065, 3: 0.050, 4: 0.045}
                ctrl = create_member2_controller(
                    env.bundle,
                    random_seed=int(seed),
                    default_burn_duration_s=3600.0,
                    spread_rates=rates,
                    fuel_parameters={
                        1: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                        2: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                        3: {"consumption_rate": 0.0004, "burn_duration": 3600.0},
                        4: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                    },
                )
                for r, c in sc["initial_ignitions"]:
                    ctrl.fire.ignite(r, c, current_time=0.0)
                ctrl._update_intensity_and_perimeter()

                units = default_mission01_fleet(env.bundle.grid.shape)
                coord = GridAgentCoordinator(units, cell_size_m=MISSION01_CELL_SIZE_M)
                blocked: set[tuple[int, int]] = set()
                failed: set[str] = set()
                containment_min: Optional[float] = None

                for step_idx in range(1, int(steps) + 1):
                    events_this_step: list[str] = []
                    if sc["secondary_step"] == step_idx:
                        for sr, s_c in sc["secondary_ignitions"]:
                            ctrl.fire.ignite(sr, s_c, current_time=float((step_idx - 1) * dt_seconds))
                        events_this_step.append("SECONDARY_IGNITION")
                    if sc["wind_shift_step"] == step_idx:
                        ctrl.wind.direction = float(sc["wind_shift_dir"])
                        ctrl.wind.speed = float(sc["wind_shift_speed"])
                        events_this_step.append("WIND_SHIFT")
                    if sc["failed_unit_step"] == step_idx:
                        failed.update(sc["failed_units"])
                        events_this_step.append("RESOURCE_FAILURE")
                    if sc["blocked_step"] == step_idx:
                        blocked.update(sc["blocked_targets"])
                        events_this_step.append("ROUTE_BLOCKED")

                    if strat in {"OPTIMIZED", "ADAPTIVE"}:
                        scored = _extract_scored_targets(ctrl)
                        if strat == "OPTIMIZED":
                            for u in units:
                                if u.unit_id in failed:
                                    u.remaining_resource = 0.0
                                    u.assigned_target = None
                            coord.assign_milp([t for t in scored if (t[0], t[1]) not in blocked], allow_reassign_moving=False)
                        else:
                            trig = "+".join(events_this_step) if events_this_step else "PERIODIC_ASSESSMENT"
                            coord.reassess_and_reallocate(
                                scored,
                                trigger_event=trig,
                                event_detail=sc["scenario_name"],
                                blocked_targets=blocked,
                                failed_unit_ids=failed,
                                step_idx=step_idx,
                            )
                        coord.step_units(ctrl, dt_seconds)

                    snap = ctrl.step(dt_seconds)
                    if int(snap["active_fire_count"]) == 0 and containment_min is None:
                        containment_min = float(snap["simulation_time"]) / 60.0

                affected = int(np.count_nonzero(ctrl.fire.get_state() >= 1))
                burned_ha = float(affected * (MISSION01_CELL_SIZE_M * MISSION01_CELL_SIZE_M) / 10000.0)
                exec_re = sum(1 for d in coord.reassignment_audit if d["decision"] == "EXECUTED")
                rej_re = sum(1 for d in coord.reassignment_audit if d["decision"] == "REJECTED")
                all_runs.append(
                    {
                        "scenario_name": sc["scenario_name"],
                        "strategy": strat,
                        "seed": int(seed),
                        "burned_area_ha": round(burned_ha, 3),
                        "containment_time_min": containment_min if containment_min is not None else float(steps * dt_seconds / 60.0),
                        "resource_consumed": round(float(sum(u.total_consumed for u in units)), 2),
                        "travel_distance_m": round(float(sum(u.total_distance_m for u in units)), 1),
                        "executed_reassignments": exec_re,
                        "rejected_reassignments": rej_re,
                    }
                )
                if strat == "ADAPTIVE" and seed == seeds[0]:
                    for d in coord.reassignment_audit:
                        all_audits.append({"scenario_name": sc["scenario_name"], **d})

    summary = []
    for sc in scenarios:
        sname = sc["scenario_name"]
        base_area = float(np.mean([r["burned_area_ha"] for r in all_runs if r["scenario_name"] == sname and r["strategy"] == "BASELINE"]))
        for strat in ("BASELINE", "OPTIMIZED", "ADAPTIVE"):
            sr = [r for r in all_runs if r["scenario_name"] == sname and r["strategy"] == strat]
            m_area = float(np.mean([r["burned_area_ha"] for r in sr]))
            summary.append(
                {
                    "scenario_name": sname,
                    "strategy": strat,
                    "mean_burned_area_ha": round(m_area, 3),
                    "mean_containment_min": round(float(np.mean([r["containment_time_min"] for r in sr])), 2),
                    "mean_resource_consumed": round(float(np.mean([r["resource_consumed"] for r in sr])), 2),
                    "mean_travel_distance_m": round(float(np.mean([r["travel_distance_m"] for r in sr])), 1),
                    "mean_executed_reassignments": round(float(np.mean([r["executed_reassignments"] for r in sr])), 2),
                    "mean_rejected_reassignments": round(float(np.mean([r["rejected_reassignments"] for r in sr])), 2),
                    "improvement_vs_baseline_pct": round(((base_area - m_area) / max(base_area, 1e-6)) * 100.0, 2),
                }
            )

    return {"summary": summary, "runs": all_runs, "decision_audit": all_audits}


def evaluate_operational_realism_suite(
    *,
    data_dir: str = "output",
    seeds: Sequence[int] = (42, 101, 202),
    dt_seconds: float = 120.0,
    steps: int = 25,
    dispatch_scale: float = 1.0,
    setup_scale: float = 1.0,
    max_units: int = 5,
    wind_shift_step: int = 4,
) -> dict[str, Any]:
    """2-minute temporal resolution comparison with dispatch/travel/setup phases & active mid-flight events."""
    env = build_mission01_environment(data_dir=data_dir)
    scenarios = [
        {
            "scenario_name": "CONSTRAINED_MULTI_FRONT_WIND_SHIFT",
            "initial_ignitions": [(10, 10), (10, 11), (11, 10)],
            "secondary_step": wind_shift_step,
            "secondary_ignitions": [(52, 52), (52, 53), (53, 52), (53, 53)],
            "wind_shift_step": wind_shift_step,
            "wind_shift_dir": 135.0,
            "wind_shift_speed": 13.5,
            "failed_unit_step": None,
            "failed_units": set(),
        },
        {
            "scenario_name": "TRANSIT_HELI_FAILURE_SECONDARY",
            "initial_ignitions": [(12, 12), (48, 12)],
            "secondary_step": wind_shift_step + 1,
            "secondary_ignitions": [(50, 50), (50, 51)],
            "wind_shift_step": wind_shift_step,
            "wind_shift_dir": 225.0,
            "wind_shift_speed": 14.0,
            "failed_unit_step": 3,
            "failed_units": {"HELI-01"},
        },
    ]

    runs: list[dict[str, Any]] = []
    event_timeline: list[dict[str, Any]] = []
    for sc in scenarios:
        for seed in seeds:
            for strat in ("BASELINE", "OPTIMIZED", "ADAPTIVE"):
                rates = {0: 0.0, 1: 0.095, 2: 0.075, 3: 0.058, 4: 0.050}
                ctrl = create_member2_controller(
                    env.bundle,
                    random_seed=int(seed),
                    default_burn_duration_s=3600.0,
                    spread_rates=rates,
                    fuel_parameters={
                        1: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                        2: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                        3: {"consumption_rate": 0.0004, "burn_duration": 3600.0},
                        4: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                    },
                )
                for r, c in sc["initial_ignitions"]:
                    ctrl.fire.ignite(r, c, current_time=0.0)
                ctrl._update_intensity_and_perimeter()

                units = default_realistic_mission01_fleet(
                    env.bundle.grid.shape,
                    dispatch_scale=dispatch_scale,
                    setup_scale=setup_scale,
                    max_units=max_units,
                )
                coord = GridAgentCoordinator(units, cell_size_m=MISSION01_CELL_SIZE_M)
                failed: set[str] = set()
                containment_min: Optional[float] = None
                reassessment_checks = 0

                for step_idx in range(1, int(steps) + 1):
                    evs: list[str] = []
                    if sc["secondary_step"] == step_idx:
                        for sr, s_c in sc["secondary_ignitions"]:
                            ctrl.fire.ignite(sr, s_c, current_time=float((step_idx - 1) * dt_seconds))
                        evs.append("SECONDARY_IGNITION")
                    if sc["wind_shift_step"] == step_idx:
                        ctrl.wind.direction = float(sc["wind_shift_dir"])
                        ctrl.wind.speed = float(sc["wind_shift_speed"])
                        evs.append("WIND_SHIFT")
                    if sc["failed_unit_step"] == step_idx:
                        failed.update(sc["failed_units"])
                        evs.append("RESOURCE_FAILURE")

                    if strat in {"OPTIMIZED", "ADAPTIVE"}:
                        scored = _extract_scored_targets(ctrl)
                        if strat == "OPTIMIZED":
                            for u in units:
                                if u.unit_id in failed:
                                    u.remaining_resource = 0.0
                                    u.assigned_target = None
                            coord.assign_milp(scored, allow_reassign_moving=False)
                        else:
                            reassessment_checks += 1
                            coord.reassess_and_reallocate(
                                scored,
                                trigger_event="+".join(evs) if evs else "PERIODIC",
                                event_detail=sc["scenario_name"],
                                reassignment_penalty=4.0,
                                failed_unit_ids=failed,
                                step_idx=step_idx,
                            )
                        coord.step_units(ctrl, dt_seconds)

                    snap = ctrl.step(dt_seconds)
                    if int(snap["active_fire_count"]) == 0 and containment_min is None:
                        containment_min = float(snap["simulation_time"]) / 60.0

                    if seed == seeds[0] and strat == "ADAPTIVE" and (evs or step_idx in {1, 5, 10, 15, steps}):
                        event_timeline.append(
                            {
                                "scenario_name": sc["scenario_name"],
                                "step": step_idx,
                                "time_min": round(float(snap["simulation_time"]) / 60.0, 1),
                                "events": "+".join(evs) if evs else "NONE",
                                "active_fire_cells": int(snap["active_fire_count"]),
                                "burned_area_ha": float(snap["burned_area_ha"]),
                                "unit_phases": {u.unit_id: u.operational_phase for u in units},
                            }
                        )

                affected = int(np.count_nonzero(ctrl.fire.get_state() >= 1))
                burned_ha = float(affected * (MISSION01_CELL_SIZE_M * MISSION01_CELL_SIZE_M) / 10000.0)
                exec_re = sum(1 for d in coord.reassignment_audit if d["decision"] == "EXECUTED")
                rej_re = sum(1 for d in coord.reassignment_audit if d["decision"] == "REJECTED")
                runs.append(
                    {
                        "scenario_name": sc["scenario_name"],
                        "strategy": strat,
                        "seed": int(seed),
                        "burned_area_ha": round(burned_ha, 3),
                        "containment_time_min": containment_min if containment_min is not None else float(steps * dt_seconds / 60.0),
                        "resource_consumed": round(float(sum(u.total_consumed for u in units)), 2),
                        "travel_distance_m": round(float(sum(u.total_distance_m for u in units)), 1),
                        "reassessment_checks": reassessment_checks,
                        "executed_reassignments": exec_re,
                        "rejected_reassignments": rej_re,
                    }
                )

    summary = []
    for sc in scenarios:
        sname = sc["scenario_name"]
        base_area = float(np.mean([r["burned_area_ha"] for r in runs if r["scenario_name"] == sname and r["strategy"] == "BASELINE"]))
        for strat in ("BASELINE", "OPTIMIZED", "ADAPTIVE"):
            sr = [r for r in runs if r["scenario_name"] == sname and r["strategy"] == strat]
            m_area = float(np.mean([r["burned_area_ha"] for r in sr]))
            summary.append(
                {
                    "scenario_name": sname,
                    "strategy": strat,
                    "mean_burned_area_ha": round(m_area, 3),
                    "mean_containment_min": round(float(np.mean([r["containment_time_min"] for r in sr])), 2),
                    "mean_resource_consumed": round(float(np.mean([r["resource_consumed"] for r in sr])), 2),
                    "mean_travel_distance_m": round(float(np.mean([r["travel_distance_m"] for r in sr])), 1),
                    "mean_executed_reassignments": round(float(np.mean([r["executed_reassignments"] for r in sr])), 2),
                    "mean_rejected_reassignments": round(float(np.mean([r["rejected_reassignments"] for r in sr])), 2),
                    "improvement_vs_baseline_pct": round(((base_area - m_area) / max(base_area, 1e-6)) * 100.0, 2),
                }
            )
    return {"summary": summary, "runs": runs, "event_timeline": event_timeline}


def evaluate_operational_sensitivity(*, data_dir: str = "output") -> dict[str, Any]:
    """Measure sensitivity across fleet sizes, dispatch delays, setup delays, and wind-shift timings."""
    configs = [
        ("baseline_realistic_5units", {"max_units": 5, "dispatch_scale": 1.0, "setup_scale": 1.0, "wind_shift_step": 4}),
        ("constrained_fleet_3units", {"max_units": 3, "dispatch_scale": 1.0, "setup_scale": 1.0, "wind_shift_step": 4}),
        ("high_dispatch_delay_2x", {"max_units": 5, "dispatch_scale": 2.0, "setup_scale": 1.0, "wind_shift_step": 4}),
        ("zero_delays_legacy_like", {"max_units": 5, "dispatch_scale": 0.0, "setup_scale": 0.0, "wind_shift_step": 4}),
        ("late_wind_shift_step8", {"max_units": 3, "dispatch_scale": 1.0, "setup_scale": 1.0, "wind_shift_step": 8}),
    ]
    rows: list[dict[str, Any]] = []
    for label, kw in configs:
        res = evaluate_operational_realism_suite(data_dir=data_dir, seeds=(42, 101), **kw)
        for s in res["summary"]:
            rows.append({"config": label, **s})
    return {"sensitivity_rows": rows}


def evaluate_operational_credibility_suite(
    *,
    data_dir: str = "output",
    seeds: Sequence[int] = (42, 101, 202, 303, 404),
    dt_seconds: float = 120.0,
    steps: int = 25,
    road_tortuosity_factor: float = 1.35,
) -> dict[str, Any]:
    """5-seed independent operational credibility audit with road tortuosity, transit & wind-shift validation."""
    env = build_mission01_environment(data_dir=data_dir)
    scenarios = [
        {
            "scenario_name": "CONSTRAINED_MULTI_FRONT_WIND_SHIFT",
            "initial_ignitions": [(10, 10), (10, 11), (11, 10)],
            "secondary_step": 4,
            "secondary_ignitions": [(52, 52), (52, 53), (53, 52), (53, 53)],
            "wind_shift_step": 4,
            "wind_shift_dir": 135.0,
            "wind_shift_speed": 13.5,
            "failed_unit_step": None,
            "failed_units": set(),
        },
        {
            "scenario_name": "TRANSIT_HELI_FAILURE_SECONDARY",
            "initial_ignitions": [(12, 12), (48, 12)],
            "secondary_step": 5,
            "secondary_ignitions": [(50, 50), (50, 51)],
            "wind_shift_step": 4,
            "wind_shift_dir": 225.0,
            "wind_shift_speed": 14.0,
            "failed_unit_step": 3,
            "failed_units": {"HELI-01"},
        },
    ]

    runs: list[dict[str, Any]] = []
    transit_log: list[dict[str, Any]] = []
    wind_shift_log: list[dict[str, Any]] = []
    reallocation_log: list[dict[str, Any]] = []

    for sc in scenarios:
        for seed in seeds:
            for strat in ("BASELINE", "OPTIMIZED", "ADAPTIVE"):
                rates = {0: 0.0, 1: 0.095, 2: 0.075, 3: 0.058, 4: 0.050}
                ctrl = create_member2_controller(
                    env.bundle,
                    random_seed=int(seed),
                    default_burn_duration_s=3600.0,
                    spread_rates=rates,
                    fuel_parameters={
                        1: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                        2: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                        3: {"consumption_rate": 0.0004, "burn_duration": 3600.0},
                        4: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                    },
                )
                for r, c in sc["initial_ignitions"]:
                    ctrl.fire.ignite(r, c, current_time=0.0)
                ctrl._update_intensity_and_perimeter()

                units = default_realistic_mission01_fleet(env.bundle.grid.shape)
                coord = GridAgentCoordinator(
                    units, cell_size_m=MISSION01_CELL_SIZE_M, road_tortuosity_factor=road_tortuosity_factor
                )
                failed: set[str] = set()
                containment_min: Optional[float] = None

                for step_idx in range(1, int(steps) + 1):
                    evs: list[str] = []
                    if sc["secondary_step"] == step_idx:
                        for sr, s_c in sc["secondary_ignitions"]:
                            ctrl.fire.ignite(sr, s_c, current_time=float((step_idx - 1) * dt_seconds))
                        evs.append("SECONDARY_IGNITION")
                    if sc["wind_shift_step"] == step_idx:
                        w_dir_before = float(ctrl.wind.direction)
                        w_spd_before = float(ctrl.wind.speed)
                        ctrl.wind.direction = float(sc["wind_shift_dir"])
                        ctrl.wind.speed = float(sc["wind_shift_speed"])
                        evs.append("WIND_SHIFT")
                        if seed == seeds[0] and strat == "ADAPTIVE":
                            wind_shift_log.append(
                                {
                                    "scenario_name": sc["scenario_name"],
                                    "step": step_idx,
                                    "time_min": round((step_idx - 1) * dt_seconds / 60.0, 1),
                                    "wind_dir_before": round(w_dir_before, 1),
                                    "wind_dir_after": round(float(ctrl.wind.direction), 1),
                                    "wind_speed_before": round(w_spd_before, 2),
                                    "wind_speed_after": round(float(ctrl.wind.speed), 2),
                                    "unit_phases_at_shift": {u.unit_id: u.operational_phase for u in units},
                                }
                            )
                    if sc["failed_unit_step"] == step_idx:
                        failed.update(sc["failed_units"])
                        evs.append("RESOURCE_FAILURE")

                    step_suppressed = 0
                    if strat in {"OPTIMIZED", "ADAPTIVE"}:
                        scored = _extract_scored_targets(ctrl)
                        if strat == "OPTIMIZED":
                            for u in units:
                                if u.unit_id in failed:
                                    u.remaining_resource = 0.0
                                    u.assigned_target = None
                            coord.assign_milp(scored, allow_reassign_moving=False)
                        else:
                            coord.reassess_and_reallocate(
                                scored,
                                trigger_event="+".join(evs) if evs else "PERIODIC",
                                event_detail=sc["scenario_name"],
                                reassignment_penalty=4.0,
                                failed_unit_ids=failed,
                                step_idx=step_idx,
                            )
                        step_res = coord.step_units(ctrl, dt_seconds)
                        step_suppressed = int(step_res["suppressed_cells"])

                    snap = ctrl.step(dt_seconds)
                    if int(snap["active_fire_count"]) == 0 and containment_min is None:
                        containment_min = float(snap["simulation_time"]) / 60.0

                    if seed == seeds[0] and strat == "ADAPTIVE" and step_idx <= 10:
                        transit_log.append(
                            {
                                "scenario_name": sc["scenario_name"],
                                "step": step_idx,
                                "time_min": round(float(snap["simulation_time"]) / 60.0, 1),
                                "burned_area_ha": float(snap["burned_area_ha"]),
                                "active_fire_cells": int(snap["active_fire_count"]),
                                "suppressed_cells_this_step": step_suppressed,
                                "any_unit_suppressing": any(u.operational_phase == "SUPPRESSING" or u.operational_phase == "REPLENISHING" for u in units),
                                "unit_phases": {u.unit_id: u.operational_phase for u in units},
                            }
                        )

                affected = int(np.count_nonzero(ctrl.fire.get_state() >= 1))
                burned_ha = float(affected * (MISSION01_CELL_SIZE_M * MISSION01_CELL_SIZE_M) / 10000.0)
                exec_re = sum(1 for d in coord.reassignment_audit if d["decision"] == "EXECUTED")
                rej_re = sum(1 for d in coord.reassignment_audit if d["decision"] == "REJECTED")
                runs.append(
                    {
                        "scenario_name": sc["scenario_name"],
                        "strategy": strat,
                        "seed": int(seed),
                        "burned_area_ha": round(burned_ha, 3),
                        "containment_time_min": containment_min if containment_min is not None else float(steps * dt_seconds / 60.0),
                        "remaining_active_cells": int(snap["active_fire_count"]),
                        "resource_consumed": round(float(sum(u.total_consumed for u in units)), 2),
                        "travel_distance_m": round(float(sum(u.total_distance_m for u in units)), 1),
                        "executed_reassignments": exec_re,
                        "rejected_reassignments": rej_re,
                    }
                )
                if seed == seeds[0] and strat == "ADAPTIVE":
                    for d in coord.reassignment_audit:
                        reallocation_log.append({"scenario_name": sc["scenario_name"], **d})

    robustness_summary: list[dict[str, Any]] = []
    for sc in scenarios:
        sname = sc["scenario_name"]
        opt_runs = [r for r in runs if r["scenario_name"] == sname and r["strategy"] == "OPTIMIZED"]
        adp_runs = [r for r in runs if r["scenario_name"] == sname and r["strategy"] == "ADAPTIVE"]
        for strat in ("BASELINE", "OPTIMIZED", "ADAPTIVE"):
            sr = [r for r in runs if r["scenario_name"] == sname and r["strategy"] == strat]
            areas = np.array([r["burned_area_ha"] for r in sr], dtype=np.float64)
            conts = np.array([r["containment_time_min"] for r in sr], dtype=np.float64)
            std_a = float(np.std(areas, ddof=1)) if len(areas) > 1 else 0.0
            ci95_a = float(1.96 * std_a / np.sqrt(len(areas))) if len(areas) > 1 else 0.0
            paired_delta = (
                round(float(np.mean([a["burned_area_ha"] - o["burned_area_ha"] for a, o in zip(adp_runs, opt_runs)])), 3)
                if strat == "ADAPTIVE"
                else 0.0
            )
            robustness_summary.append(
                {
                    "scenario_name": sname,
                    "strategy": strat,
                    "n_seeds": len(sr),
                    "mean_burned_ha": round(float(np.mean(areas)), 3),
                    "std_burned_ha": round(std_a, 3),
                    "median_burned_ha": round(float(np.median(areas)), 3),
                    "min_burned_ha": round(float(np.min(areas)), 3),
                    "max_burned_ha": round(float(np.max(areas)), 3),
                    "ci95_burned_ha": round(ci95_a, 3),
                    "mean_containment_min": round(float(np.mean(conts)), 2),
                    "paired_delta_vs_optimized_ha": paired_delta,
                    "mean_executed_reassignments": round(float(np.mean([r["executed_reassignments"] for r in sr])), 2),
                    "mean_rejected_reassignments": round(float(np.mean([r["rejected_reassignments"] for r in sr])), 2),
                }
            )
    return {
        "road_tortuosity_factor": road_tortuosity_factor,
        "robustness_summary": robustness_summary,
        "runs": runs,
        "transit_validation": transit_log,
        "wind_shift_validation": wind_shift_log,
        "reallocation_audit": reallocation_log,
    }
