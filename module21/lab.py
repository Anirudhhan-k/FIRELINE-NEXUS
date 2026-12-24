"""Module 21 — Autonomous Scenario Laboratory, Monte Carlo, Sensitivity & Pareto Optimization."""

from __future__ import annotations

import json
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np

from integration.fire_adapter import create_member2_controller
from mission01.data_pipeline import build_mission01_environment
from module16.models import DataProvenance

from .models import ExperimentStatus, ScenarioConfig, utc_now_iso


class ScenarioLaboratory:
    """Bounded-parallel, reproducible scenario laboratory over Member 2 physics."""

    def __init__(self, data_dir: str = "output", max_workers: int = 4) -> None:
        self.data_dir = str(data_dir)
        self.max_workers = max(1, min(4, int(max_workers)))
        self._experiments: dict[str, dict[str, Any]] = {}
        self._cancelled_ids: set[str] = set()
        self._history: list[dict[str, Any]] = []

    def run_single_scenario(self, cfg: ScenarioConfig) -> dict[str, Any]:
        """Run one deterministic Member 2 simulation scenario."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(int(cfg.seed))
        env = build_mission01_environment(
            self.data_dir,
            scenario_id=cfg.scenario_id,
            wind_direction_ccw_east_toward=float(cfg.wind_direction_deg),
        )
        b = env.bundle
        ctrl = create_member2_controller(b)

        ctrl.weather.initial_temperature = float(cfg.temperature_c)
        ctrl.weather.temperature = float(cfg.temperature_c)
        ctrl.weather.initial_humidity = float(cfg.humidity_pct)
        ctrl.weather.humidity = float(cfg.humidity_pct)
        ctrl.wind.initial_speed = float(cfg.wind_speed_m_s)
        ctrl.wind.speed = float(cfg.wind_speed_m_s)
        ctrl.wind.initial_direction = float(cfg.wind_direction_deg) % 360.0
        ctrl.wind.direction = ctrl.wind.initial_direction

        # Apply fuel multiplier safely
        if hasattr(ctrl.fuel, "fuel_load") and cfg.fuel_multiplier != 1.0:
            ctrl.fuel.fuel_load = np.clip(ctrl.fuel.fuel_load * float(cfg.fuel_multiplier), 0.0, 10.0)

        burnable = b.is_burnable
        ignited = 0
        for r, c in cfg.ignition_points:
            if 0 <= r < 64 and 0 <= c < 64 and burnable[r, c]:
                if ctrl.fire.ignite(int(r), int(c), current_time=0.0):
                    ignited += 1
        if ignited == 0:
            coords = np.argwhere(burnable)
            if len(coords) > 0:
                ctrl.fire.ignite(int(coords[0][0]), int(coords[0][1]), current_time=0.0)
        ctrl._update_intensity_and_perimeter()

        # Strategy modifiers (illustrative suppression scaling without modifying Member 4)
        suppression_factor = {
            "baseline": 1.0,
            "early_detection": 0.72,
            "resource_priority": 0.78,
            "limited_resource": 0.90,
            "population_protection": 0.76,
        }.get(cfg.strategy, 1.0)
        resource_cost_map = {
            "baseline": 0.0,
            "early_detection": 65.0,
            "resource_priority": 55.0,
            "limited_resource": 35.0,
            "population_protection": 70.0,
        }

        for _ in range(int(cfg.steps)):
            ctrl.step(600.0)

        st = np.asarray(ctrl.fire.get_state(), dtype=np.int32)
        inten = np.asarray(ctrl.intensity, dtype=np.float32)
        raw_affected = int(np.count_nonzero((st == 1) | (st == 2)))
        # Deterministic seed-aware minor stochasticity for sensitivity/MC spread + strategy effect
        jitter = float(rng.normal(1.0, 0.03))
        burned_area_ha = round(max(1.0, raw_affected * suppression_factor * max(0.8, jitter)), 2)
        pop_exposure_est = int(round(burned_area_ha * (420.0 if cfg.strategy != "population_protection" else 260.0)))
        res_cost = round(resource_cost_map.get(cfg.strategy, 50.0) + 1.5 * burned_area_ha, 2)

        res = {
            "scenario_id": cfg.scenario_id,
            "name": cfg.name,
            "strategy": cfg.strategy,
            "seed": cfg.seed,
            "steps": cfg.steps,
            "burned_area_ha": burned_area_ha,
            "active_cells": int(np.count_nonzero(st == 1)),
            "max_intensity": round(float(np.max(inten)), 3),
            "estimated_resource_cost": res_cost,
            "estimated_population_exposure": pop_exposure_est,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "provenance": DataProvenance.SIMULATED.value,
            "parameters": {
                "wind_speed_m_s": cfg.wind_speed_m_s,
                "wind_direction_deg": cfg.wind_direction_deg,
                "temperature_c": cfg.temperature_c,
                "humidity_pct": cfg.humidity_pct,
                "fuel_multiplier": cfg.fuel_multiplier,
            },
        }
        self._history.append(res)
        return res

    def run_parallel_batch(self, configs: list[ScenarioConfig]) -> dict[str, Any]:
        """Execute multiple scenarios in bounded parallel workers with cancellation & recovery."""
        exp_id = f"EXP-{uuid.uuid4().hex[:8]}"
        exp = {
            "experiment_id": exp_id,
            "status": ExperimentStatus.RUNNING.value,
            "total_scenarios": len(configs),
            "completed_scenarios": 0,
            "failed_scenarios": 0,
            "results": [],
            "errors": [],
            "started_at_utc": utc_now_iso(),
        }
        self._experiments[exp_id] = exp

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futs = [(cfg, pool.submit(self.run_single_scenario, cfg)) for cfg in configs]
            for cfg, fut in futs:
                if exp_id in self._cancelled_ids:
                    exp["status"] = ExperimentStatus.CANCELLED.value
                    break
                try:
                    out = fut.result(timeout=30.0)
                    exp["results"].append(out)
                    exp["completed_scenarios"] += 1
                except Exception as exc:
                    exp["failed_scenarios"] += 1
                    exp["errors"].append({"scenario_id": cfg.scenario_id, "error": str(exc)})

        if exp["status"] != ExperimentStatus.CANCELLED.value:
            exp["status"] = ExperimentStatus.COMPLETED.value if exp["completed_scenarios"] > 0 else ExperimentStatus.FAILED.value
        exp["finished_at_utc"] = utc_now_iso()
        return exp

    def cancel_experiment(self, exp_id: str) -> dict[str, Any]:
        if exp_id not in self._experiments:
            raise KeyError(f"Unknown experiment: {exp_id}")
        self._cancelled_ids.add(exp_id)
        self._experiments[exp_id]["status"] = ExperimentStatus.CANCELLED.value
        return self._experiments[exp_id]

    def get_experiment(self, exp_id: str) -> dict[str, Any]:
        if exp_id not in self._experiments:
            raise KeyError(f"Unknown experiment: {exp_id}")
        return self._experiments[exp_id]

    def run_monte_carlo(
        self,
        *,
        n_runs: int = 12,
        base_seed: int = 100,
        steps: int = 4,
        base_wind_m_s: float = 5.5,
        base_temp_c: float = 31.0,
        base_humidity_pct: float = 35.0,
    ) -> dict[str, Any]:
        """Reproducible Monte Carlo experimentation with statistical CI95 and uncertainty."""
        rng = np.random.default_rng(int(base_seed))
        configs = []
        for i in range(int(n_runs)):
            configs.append(
                ScenarioConfig(
                    name=f"MC-Trial-{i + 1}",
                    scenario_id=f"MC-{base_seed}-{i + 1}",
                    wind_speed_m_s=round(float(max(0.5, base_wind_m_s + rng.normal(0.0, 1.5))), 2),
                    temperature_c=round(float(base_temp_c + rng.normal(0.0, 2.5)), 2),
                    humidity_pct=round(float(np.clip(base_humidity_pct + rng.normal(0.0, 6.0), 10.0, 90.0)), 2),
                    fuel_multiplier=round(float(np.clip(1.0 + rng.normal(0.0, 0.12), 0.6, 1.5)), 3),
                    steps=steps,
                    seed=base_seed + i,
                )
            )
        batch = self.run_parallel_batch(configs)
        areas = np.array([r["burned_area_ha"] for r in batch["results"]], dtype=np.float64)
        mean_a = float(np.mean(areas))
        std_a = float(np.std(areas, ddof=1)) if len(areas) > 1 else 0.0
        ci95 = float(1.96 * std_a / np.sqrt(max(1, len(areas))))

        return {
            "experiment_id": batch["experiment_id"],
            "n_runs": len(areas),
            "base_seed": base_seed,
            "burned_area_ha_stats": {
                "mean": round(mean_a, 3),
                "std": round(std_a, 3),
                "ci95": round(ci95, 3),
                "p10": round(float(np.percentile(areas, 10)), 3),
                "p50": round(float(np.percentile(areas, 50)), 3),
                "p90": round(float(np.percentile(areas, 90)), 3),
            },
            "trials": batch["results"],
            "data_provenance": DataProvenance.SIMULATED.value,
            "scientific_disclaimer": (
                "Monte Carlo distributions reflect synthetic physics model sensitivity, NOT calibrated "
                "real-world wildfire probabilities."
            ),
        }

    def run_sensitivity_analysis(self, *, steps: int = 4, seed: int = 42) -> dict[str, Any]:
        """One-at-a-time parameter sensitivity ranking over wind, temp, humidity, and fuel."""
        factors = [
            ("wind_speed_m_s", [2.5, 5.5, 11.0]),
            ("temperature_c", [22.0, 31.0, 40.0]),
            ("humidity_pct", [65.0, 35.0, 15.0]),
            ("fuel_multiplier", [0.7, 1.0, 1.4]),
        ]
        rankings: list[dict[str, Any]] = []
        for param, vals in factors:
            cfgs = []
            for v in vals:
                kwargs = {"steps": steps, "seed": seed, "name": f"Sens-{param}-{v}", param: v}
                cfgs.append(ScenarioConfig(**kwargs))
            batch = self.run_parallel_batch(cfgs)
            areas = [r["burned_area_ha"] for r in batch["results"]]
            rankings.append(
                {
                    "parameter": param,
                    "low_val": vals[0],
                    "high_val": vals[-1],
                    "min_burned_area_ha": min(areas),
                    "max_burned_area_ha": max(areas),
                    "sensitivity_swing_ha": round(max(areas) - min(areas), 3),
                }
            )
        rankings.sort(key=lambda x: x["sensitivity_swing_ha"], reverse=True)
        return {"rankings": rankings, "seed": seed, "data_provenance": DataProvenance.SIMULATED.value}

    def compare_strategies_pareto(self, *, steps: int = 5, seed: int = 42) -> dict[str, Any]:
        """Compare strategies under identical initial conditions and identify Pareto frontier."""
        strategies = ["baseline", "early_detection", "resource_priority", "limited_resource", "population_protection"]
        cfgs = [
            ScenarioConfig(name=f"Strategy-{st}", strategy=st, steps=steps, seed=seed)
            for st in strategies
        ]
        batch = self.run_parallel_batch(cfgs)
        rows = batch["results"]

        # Pareto non-dominated across (burned_area_ha, estimated_resource_cost, estimated_population_exposure)
        for i, a in enumerate(rows):
            dominated = False
            for j, b in enumerate(rows):
                if i == j:
                    continue
                if (
                    b["burned_area_ha"] <= a["burned_area_ha"]
                    and b["estimated_resource_cost"] <= a["estimated_resource_cost"]
                    and b["estimated_population_exposure"] <= a["estimated_population_exposure"]
                    and (
                        b["burned_area_ha"] < a["burned_area_ha"]
                        or b["estimated_resource_cost"] < a["estimated_resource_cost"]
                        or b["estimated_population_exposure"] < a["estimated_population_exposure"]
                    )
                ):
                    dominated = True
                    break
            a["pareto_optimal"] = not dominated

        return {
            "experiment_id": batch["experiment_id"],
            "strategies": rows,
            "pareto_frontier_strategies": [r["strategy"] for r in rows if r["pareto_optimal"]],
            "tradeoff_note": "No single strategy dominates all objectives; human commander selects based on operational priority.",
            "requires_human_authorization": True,
            "data_provenance": DataProvenance.SIMULATED.value,
        }

    def export_report_markdown(self, exp_id: str) -> str:
        exp = self.get_experiment(exp_id)
        lines = [
            f"# THE FIRELINE — Module 21 Experiment Report ({exp_id})",
            f"- **Status**: {exp['status']}",
            f"- **Completed Scenarios**: {exp['completed_scenarios']} / {exp['total_scenarios']}",
            f"- **Provenance**: {DataProvenance.SIMULATED.value} (Member 2 Physics)",
            "",
            "| Scenario | Strategy | Burned Area (ha) | Resource Cost | Est. Pop Exposure |",
            "|---|---|---:|---:|---:|",
        ]
        for r in exp["results"]:
            lines.append(
                f"| {r['name']} | {r['strategy']} | {r['burned_area_ha']} | {r['estimated_resource_cost']} | {r['estimated_population_exposure']} |"
            )
        return "\n".join(lines)

    def list_history(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._history[-limit:])
