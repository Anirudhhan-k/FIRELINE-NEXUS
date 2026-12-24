"""Central closed-loop orchestrator for THE FIRELINE."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np

from .contracts import (
    EnvironmentBundle,
    FireStateSnapshot,
    PredictionOutput,
    ResponseCoordination,
    SuppressionIntervention,
)
from .coordination_adapter import CoordinationAdapter
from .data_adapter import load_member1_environment
from .fire_adapter import FireAdapter
from .prediction_adapter import PredictionAdapter
from predictive_ai.sample_training import SampleRandomForest, train_sample_random_forest


class FirelineOrchestrator:
    """Coordinate the four pillars while keeping Member 2 authoritative."""

    def __init__(
        self,
        environment_dir: str | Path,
        *,
        scenario_id: str = "fireline-scenario",
        random_seed: int = 42,
        member4_dir: str | Path | None = None,
        sample_training_dir: str | Path | None = None,
    ) -> None:
        self.environment_dir = Path(environment_dir)
        self.scenario_id = scenario_id
        self.random_seed = int(random_seed)
        self.sample_training_dir = (
            Path(sample_training_dir)
            if sample_training_dir is not None
            else Path(__file__).parents[1] / "data" / "nilgiris_sample"
        )
        self.member4 = CoordinationAdapter(member4_dir)
        self.prediction_adapter = PredictionAdapter()
        self.environment: Optional[EnvironmentBundle] = None
        self.fire: Optional[FireAdapter] = None
        self.prediction: Optional[PredictionOutput] = None
        self.coordination: Optional[ResponseCoordination] = None
        self.coordination_simulator: Any = None
        self._prediction_key: Optional[tuple[float, int]] = None
        self._incident_cells: dict[str, tuple[int, int]] = {}
        self._incidents: list[dict[str, Any]] = []
        self.intervention_history: list[dict[str, Any]] = []
        self.commander_history: list[dict[str, Any]] = []
        self.reference_model: Optional[SampleRandomForest] = None
        self.reference_model_status: dict[str, Any] = {
            "status": "NOT_REQUESTED",
            "model_used_for_live_risk": False,
        }

    def load_environment(self) -> EnvironmentBundle:
        self.environment = load_member1_environment(
            self.environment_dir,
            scenario_id=self.scenario_id,
        )
        self.validate_environment()
        return self.environment

    def validate_environment(self) -> None:
        if self.environment is None:
            raise RuntimeError("environment has not been loaded")
        self.environment.validate()

    def get_environment_metadata(self) -> dict[str, Any]:
        if self.environment is None:
            raise RuntimeError("environment has not been loaded")
        grid = self.environment.grid
        return {
            "scenario_id": self.environment.provenance.scenario_id,
            "source": self.environment.provenance.source,
            "synthetic": self.environment.provenance.synthetic,
            "grid": {
                "rows": grid.rows,
                "cols": grid.cols,
                "resolution_m": grid.resolution_m,
                "crs": grid.crs,
                "bounds": grid.bounds,
            },
            "warnings": list(self.environment.provenance.warnings),
            "assumptions": list(self.environment.provenance.assumptions),
        }

    def initialize_simulation(self, ignition_points: Iterable[Sequence[int]]) -> FireStateSnapshot:
        if self.environment is None:
            self.load_environment()
        assert self.environment is not None
        self.fire = FireAdapter(self.environment, random_seed=self.random_seed)
        accepted = self.fire.ignite(ignition_points)
        if not accepted:
            raise ValueError("no ignition point was accepted on the burnable grid")
        self.prediction = None
        self.coordination = None
        self.coordination_simulator = None
        self._prediction_key = None
        self._incident_cells = {}
        self._incidents = []
        self.intervention_history = []
        self.commander_history = []
        return self.fire.export_snapshot()

    def get_current_fire_state(self) -> FireStateSnapshot:
        if self.fire is None:
            raise RuntimeError("simulation has not been initialized")
        return self.fire.export_snapshot()

    def get_fire_history(self) -> list[dict[str, Any]]:
        if self.fire is None:
            raise RuntimeError("simulation has not been initialized")
        return list(self.fire.controller.history)

    def advance_simulation(self, steps: int = 1, dt: float = 300.0) -> FireStateSnapshot:
        if self.fire is None:
            raise RuntimeError("simulation has not been initialized")
        if isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a positive integer")
        snapshot = self.fire.export_snapshot()
        for _ in range(int(steps)):
            snapshot = self.fire.step(float(dt))
        self.prediction = None
        self.coordination = None
        self._prediction_key = None
        return snapshot

    def predict(self, *, monte_carlo_runs: int = 10) -> PredictionOutput:
        if self.environment is None or self.fire is None:
            raise RuntimeError("simulation must be initialized before prediction")
        snapshot = self.fire.export_snapshot()
        key = (snapshot.simulation_time_s, int(monte_carlo_runs))
        if self.prediction is None or self._prediction_key != key:
            self._ensure_reference_model()
            self.prediction = self.prediction_adapter.run(
                self.environment,
                snapshot,
                monte_carlo_runs=monte_carlo_runs,
                seed=self.random_seed,
            )
            if self.reference_model is not None:
                self.prediction.random_forest_status = self.reference_model.status()
            self._prediction_key = key
        return self.prediction

    def _ensure_reference_model(self) -> None:
        """Train the supplied synthetic sample model once per orchestrator."""
        if self.reference_model is not None or self.reference_model_status.get("status") == "UNAVAILABLE":
            return
        sample_csv = self.sample_training_dir / "nilgiris_environmental_grid_sample.csv"
        if not sample_csv.exists():
            self.reference_model_status = {
                "status": "UNAVAILABLE",
                "reason": f"Sample training file not found: {sample_csv}",
                "model_used_for_live_risk": False,
            }
            return
        try:
            self.reference_model = train_sample_random_forest(sample_csv, seed=self.random_seed)
            self.reference_model_status = self.reference_model.status()
        except (OSError, ValueError) as exc:
            self.reference_model_status = {
                "status": "UNAVAILABLE",
                "reason": str(exc),
                "model_used_for_live_risk": False,
            }

    def predict_fire_spread(self, horizon: int = 60) -> dict[int, np.ndarray]:
        prediction = self.predict()
        return {
            minute: grid
            for minute, grid in prediction.predicted_fire.items()
            if minute <= int(horizon)
        }

    def predict_fire_risk(self) -> np.ndarray:
        return self.predict().risk_map.copy()

    def get_prediction_uncertainty(self) -> np.ndarray:
        return self.predict().uncertainty_map.copy()

    def _incident_records(self, snapshot: FireStateSnapshot, prediction: PredictionOutput) -> list[dict[str, Any]]:
        assert self.environment is not None
        burning = np.argwhere(snapshot.fire_state_m2 == 1)
        if burning.size == 0:
            finite_risk = np.where(np.isfinite(prediction.risk_map), prediction.risk_map, -1.0)
            row, col = map(int, np.unravel_index(int(np.argmax(finite_risk)), finite_risk.shape))
            candidates = np.asarray([[row, col]]) if finite_risk[row, col] >= 0 else np.empty((0, 2), dtype=int)
        else:
            scores = snapshot.intensity_norm[burning[:, 0], burning[:, 1]]
            order = np.argsort(scores)[::-1][:25]
            candidates = burning[order]

        records: list[dict[str, Any]] = []
        self._incident_cells = {}
        for index, (row, col) in enumerate(candidates):
            row, col = int(row), int(col)
            lat, lon = self.environment.grid.cell_center_wgs84(row, col)
            risk = float(np.clip(prediction.risk_map[row, col], 0.0, 1.0))
            intensity = float(np.clip(snapshot.intensity_norm[row, col] * 100.0, 0.0, 100.0))
            records.append({
                "fire_id": f"{self.scenario_id}-F{index + 1:03d}",
                "latitude": lat,
                "longitude": lon,
                "severity": "critical" if risk >= 0.8 else "high" if risk >= 0.6 else "moderate",
                "fire_intensity": intensity,
                "fire_area": float(self.environment.grid.resolution_m**2 / 10000.0),
                "risk_score": risk,
                "predicted_spread": float(np.count_nonzero(prediction.predicted_fire[max(prediction.predicted_fire)])),
                "spread_rate": float(snapshot.spread_rate_m2_s * 3600.0 / 10000.0),
                "wind_speed": float(snapshot.wind_speed_m_s * 3.6),
                "wind_direction": "SIMULATED",
                "terrain_type": "grid_cell",
                "notes": "Simulated incident derived from Member 2 state and Member 3 risk output.",
            })
            self._incident_cells[records[-1]["fire_id"]] = (row, col)
        return records

    def coordinate_response(self, *, strategy: str = "optimized") -> ResponseCoordination:
        snapshot = self.get_current_fire_state()
        prediction = self.predict()
        incidents = self._incident_records(snapshot, prediction)
        self._incidents = incidents
        self.coordination_simulator = self.member4.create_simulator(
            incidents,
            strategy=strategy,
            seed=self.random_seed,
        )
        self.coordination = self.member4.dispatch(self.coordination_simulator, strategy=strategy)
        return self.coordination

    def approve_mission(self, mission_id: str, operator_note: str = "") -> dict[str, Any]:
        """Approve a pending Member 4 mission and apply its authorized effect once."""
        if self.coordination_simulator is None:
            raise RuntimeError("coordination has not been generated")
        if any(entry.get("mission_id") == mission_id for entry in self.commander_history):
            raise ValueError(f"mission '{mission_id}' has already been decided")
        ok, message = self.member4.approve(
            self.coordination_simulator,
            mission_id,
            operator_note=operator_note,
        )
        entry = {
            "mission_id": mission_id,
            "status": "approved" if ok else "approval_failed",
            "message": message,
            "operator_note": operator_note,
        }
        self.commander_history.append(entry)
        if not ok:
            return entry

        decision = next(
            (d for d in self.coordination_simulator.get_snapshot().get("decisions", [])
             if d.get("decision_id") == mission_id),
            None,
        )
        fire_id = decision.get("fire_id") if decision else None
        cell = self._incident_cells.get(str(fire_id))
        if cell is not None:
            intervention = SuppressionIntervention(
                scenario_id=self.scenario_id,
                cells=[cell],
                approved=True,
                intervention_id=f"INT-{mission_id}",
                approved_by=operator_note or "incident_commander",
                rationale=f"Authorized Member 4 mission {mission_id}",
            )
            applied = self.apply_suppression_intervention(intervention)
            entry["intervention"] = applied
        return entry

    def reject_mission(self, mission_id: str, reason: str = "Rejected by commander") -> dict[str, Any]:
        """Reject a pending mission without changing the physics state."""
        if self.coordination_simulator is None:
            raise RuntimeError("coordination has not been generated")
        if any(entry.get("mission_id") == mission_id for entry in self.commander_history):
            raise ValueError(f"mission '{mission_id}' has already been decided")
        ok, message = self.member4.reject(self.coordination_simulator, mission_id, reason)
        entry = {
            "mission_id": mission_id,
            "status": "rejected" if ok else "rejection_failed",
            "message": message,
            "reason": reason,
        }
        self.commander_history.append(entry)
        return entry

    def get_coordination_state(self) -> dict[str, Any]:
        if self.coordination_simulator is None:
            return {}
        return self.member4.snapshot(self.coordination_simulator)

    def get_resource_state(self) -> dict[str, Any]:
        snapshot = self.get_coordination_state()
        return {
            "metrics": snapshot.get("metrics", {}),
            "agents": snapshot.get("agents", []),
            "alerts": snapshot.get("alerts", []),
        }

    def get_integrated_state(self) -> dict[str, Any]:
        fire = self.get_current_fire_state()
        prediction = self.prediction
        return {
            "status": "ready",
            "simulation": {
                "scenario_id": self.scenario_id,
                "simulation_time_s": fire.simulation_time_s,
                "step": len(self.get_fire_history()),
            },
            "environment": self.get_environment_metadata(),
            "fire_state": {
                "active_fire_count": fire.active_fire_count,
                "burned_area_ha": fire.burned_area_ha,
                "perimeter_length_m": fire.perimeter_length_m,
                "spread_rate_m2_s": fire.spread_rate_m2_s,
                "fire_state_m2": fire.fire_state_m2.tolist(),
                "intensity_norm": fire.intensity_norm.tolist(),
            },
            "prediction": None if prediction is None else {
                "scenario_id": prediction.scenario_id,
                "window_origin": prediction.window_origin,
                "risk_map": prediction.risk_map.tolist(),
                "risk_class": prediction.risk_class.tolist(),
                "uncertainty_map": prediction.uncertainty_map.tolist(),
                "warnings": prediction.warnings,
                "data_status": prediction.data_status,
                "random_forest_status": prediction.random_forest_status,
            },
            "reference_model_status": self.reference_model_status,
            "coordination": self.get_coordination_state(),
            "resources": self.get_resource_state(),
            "commander_history": list(self.commander_history),
            "intervention_history": list(self.intervention_history),
        }

    def apply_suppression_intervention(self, intervention: SuppressionIntervention) -> dict[str, object]:
        if self.fire is None:
            raise RuntimeError("simulation has not been initialized")
        if any(
            item.get("intervention_id") == intervention.intervention_id
            for item in self.intervention_history
        ):
            raise ValueError(f"intervention '{intervention.intervention_id}' has already been applied")
        result = self.fire.apply_suppression_intervention(intervention)
        self.intervention_history.append({
            **result,
            "intervention_id": intervention.intervention_id,
            "scenario_id": intervention.scenario_id,
            "cells": [list(cell) for cell in intervention.cells],
        })
        self.prediction = None
        self.coordination = None
        self._prediction_key = None
        return result

    def run_cycle(
        self,
        *,
        steps: int = 0,
        dt: float = 300.0,
        strategy: str = "optimized",
        monte_carlo_runs: int = 10,
    ) -> dict[str, Any]:
        if steps:
            self.advance_simulation(steps=steps, dt=dt)
        prediction = self.predict(monte_carlo_runs=monte_carlo_runs)
        coordination = self.coordinate_response(strategy=strategy)
        return {
            "environment": self.get_environment_metadata(),
            "fire_state": self.get_current_fire_state(),
            "prediction": prediction,
            "coordination": coordination,
        }
