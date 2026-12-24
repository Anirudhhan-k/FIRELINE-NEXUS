"""Module 35 — Fire Spread Uncertainty Quantification & Scientific Validation Engine."""

from __future__ import annotations

import platform
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from integration.fire_adapter import create_member2_controller
from mission01.data_pipeline import build_mission01_environment
from module16.models import DataProvenance
from module21 import ScenarioConfig, get_module21_lab
from module22 import compute_spatial_fire_metrics, get_module22_engine, list_registered_models
from module33 import get_module33_engine


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class UncertaintyValidationEngine:
    """Ensemble simulation, spatial UQ, OAT sensitivity, validation, benchmarking & XAI."""

    def __init__(self, data_dir: str = "output") -> None:
        self.data_dir = str(data_dir)
        self.m21 = get_module21_lab()
        self.m22 = get_module22_engine()
        self.m33 = get_module33_engine()
        self._experiments: dict[str, dict[str, Any]] = {}
        self._validation_history: list[dict[str, Any]] = []

    def run_ensemble_simulation(
        self,
        *,
        n_runs: int = 6,
        base_seed: int = 42,
        wind_std_m_s: float = 1.5,
        temp_std_c: float = 2.0,
        humidity_std_pct: float = 5.0,
        steps: int = 6,
    ) -> dict[str, Any]:
        runs = max(2, min(20, int(n_runs)))
        rng = np.random.default_rng(int(base_seed))
        env = build_mission01_environment(self.data_dir)
        b = env.bundle

        burn_counts = np.zeros((64, 64), dtype=np.float64)
        areas_ha: list[float] = []
        member_summaries: list[dict[str, Any]] = []

        for idx in range(runs):
            d_wind = float(rng.normal(0.0, wind_std_m_s)) if idx > 0 else 0.0
            d_temp = float(rng.normal(0.0, temp_std_c)) if idx > 0 else 0.0
            d_hum = float(rng.normal(0.0, humidity_std_pct)) if idx > 0 else 0.0

            ctrl = create_member2_controller(b)
            # Perturb uniform weather offsets on the controller bundle copy if supported
            if hasattr(ctrl, "weather") and hasattr(ctrl.weather, "temperature_c"):
                ctrl.weather.temperature_c = np.clip(ctrl.weather.temperature_c + d_temp, 5.0, 50.0)
            if hasattr(ctrl, "weather") and hasattr(ctrl.weather, "humidity_pct"):
                ctrl.weather.humidity_pct = np.clip(ctrl.weather.humidity_pct + d_hum, 5.0, 98.0)
            if hasattr(ctrl, "wind") and hasattr(ctrl.wind, "speed_m_s"):
                ctrl.wind.speed_m_s = np.clip(ctrl.wind.speed_m_s + d_wind, 0.2, 25.0)

            ign_r, ign_c = 30, 30
            if not b.is_burnable[ign_r, ign_c]:
                ys, xs = np.where(b.is_burnable)
                ign_r, ign_c = int(ys[0]), int(xs[0])
            ctrl.fire.ignite(ign_r, ign_c, current_time=0.0)
            for _ in range(max(1, int(steps))):
                ctrl.step(600.0)

            grid = np.asarray(ctrl.fire.get_state())
            burned_mask = (grid == 1) | (grid == 2)
            burn_counts += burned_mask.astype(np.float64)
            area_ha = float(np.count_nonzero(burned_mask))
            areas_ha.append(area_ha)
            member_summaries.append(
                {
                    "member_index": idx,
                    "is_deterministic_baseline": idx == 0,
                    "delta_wind_m_s": round(d_wind, 2),
                    "delta_temp_c": round(d_temp, 2),
                    "delta_humidity_pct": round(d_hum, 2),
                    "burned_area_ha": round(area_ha, 2),
                }
            )

        freq_grid = burn_counts / float(runs)
        # Spatial Bernoulli variance (0 = full agreement, 0.25 = maximum disagreement)
        var_grid = freq_grid * (1.0 - freq_grid)
        arr = np.array(areas_ha, dtype=np.float64)
        exp_id = f"ENS-{uuid.uuid4().hex[:8].upper()}"

        result = {
            "experiment_id": exp_id,
            "model_version": "Member2-CA-v1",
            "base_seed": int(base_seed),
            "n_runs": runs,
            "steps": int(steps),
            "executed_at_utc": _utc_now_iso(),
            "software_env": {"python": platform.python_version(), "numpy": np.__version__},
            "data_provenance": DataProvenance.SIMULATED.value,
            "burned_area_summary": {
                "baseline_ha": round(float(arr[0]), 2),
                "mean_ha": round(float(np.mean(arr)), 2),
                "std_ha": round(float(np.std(arr)), 2),
                "interval_90_ha": [round(float(np.percentile(arr, 5)), 2), round(float(np.percentile(arr, 95)), 2)],
            },
            "mean_spatial_variance": round(float(np.mean(var_grid)), 4),
            "burn_frequency_grid": np.round(freq_grid, 3).tolist(),
            "spatial_uncertainty_grid": np.round(var_grid, 4).tolist(),
            "members": member_summaries,
            "scientific_disclaimer": (
                "Scenario ensemble burn frequencies reflect model sensitivity to input perturbations; "
                "they are NOT calibrated real-world wildfire probabilities or guaranteed accuracy."
            ),
        }
        self._experiments[exp_id] = result
        return result

    def validate_prediction_masks(
        self,
        *,
        pred_mask: list[list[bool]] | np.ndarray,
        obs_mask: list[list[bool]] | np.ndarray,
        model_version: str = "Member2-CA-v1",
        reference_dataset: str = "CAL01_OR_USER_SUPPLIED",
        prediction_timestamp_utc: str | None = None,
        observation_timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        p = np.asarray(pred_mask, dtype=bool)
        t = np.asarray(obs_mask, dtype=bool)
        if p.shape != t.shape:
            raise ValueError(f"Shape mismatch: pred {p.shape} vs obs {t.shape}.")

        base_metrics = compute_spatial_fire_metrics(p, t)
        tp = int(np.count_nonzero(p & t))
        fp = int(np.count_nonzero(p & ~t))
        fn = int(np.count_nonzero(~p & t))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        rec_out = {
            "validation_id": f"VAL-{len(self._validation_history) + 1:04d}",
            "model_version": model_version,
            "reference_dataset": reference_dataset,
            "prediction_timestamp_utc": prediction_timestamp_utc or _utc_now_iso(),
            "observation_timestamp_utc": observation_timestamp_utc or _utc_now_iso(),
            "recorded_at_utc": _utc_now_iso(),
            "metrics": {
                **base_metrics,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
            },
        }
        self._validation_history.append(rec_out)
        return rec_out

    def run_sensitivity_analysis(
        self,
        *,
        base_wind_m_s: float = 5.5,
        base_temp_c: float = 31.0,
        base_humidity_pct: float = 45.0,
        steps: int = 6,
        seed: int = 42,
    ) -> dict[str, Any]:
        """One-at-a-time (OAT) parameter sensitivity using Module 21 ScenarioLaboratory."""
        base_cfg = ScenarioConfig(
            name="OAT_Baseline",
            seed=seed,
            wind_speed_m_s=base_wind_m_s,
            temperature_c=base_temp_c,
            humidity_pct=base_humidity_pct,
            steps=steps,
        )
        base_res = self.m21.run_single_scenario(base_cfg)
        base_area = float(base_res["burned_area_ha"])

        perturbations = [
            ("wind_speed_m_s", "Wind +25%", base_wind_m_s * 1.25, base_temp_c, base_humidity_pct),
            ("wind_speed_m_s", "Wind -25%", max(0.5, base_wind_m_s * 0.75), base_temp_c, base_humidity_pct),
            ("temperature_c", "Temp +15%", base_wind_m_s, min(48.0, base_temp_c * 1.15), base_humidity_pct),
            ("humidity_pct", "Humidity -25%", base_wind_m_s, base_temp_c, max(10.0, base_humidity_pct * 0.75)),
            ("humidity_pct", "Humidity +25%", base_wind_m_s, base_temp_c, min(95.0, base_humidity_pct * 1.25)),
        ]
        rows: list[dict[str, Any]] = []
        for var, label, w, t, h in perturbations:
            res = self.m21.run_single_scenario(
                ScenarioConfig(name=label, seed=seed, wind_speed_m_s=w, temperature_c=t, humidity_pct=h, steps=steps)
            )
            area = float(res["burned_area_ha"])
            rows.append(
                {
                    "variable": var,
                    "perturbation": label,
                    "burned_area_ha": round(area, 2),
                    "delta_area_ha": round(area - base_area, 2),
                }
            )
        return {
            "seed": seed,
            "baseline_burned_area_ha": round(base_area, 2),
            "oat_results": rows,
            "disclaimer": "OAT sensitivity measures model output response to parameter perturbations, not causal proof.",
        }

    def run_benchmark_and_explainability(self, *, seed: int = 42) -> dict[str, Any]:
        sci = self.m22.generate_scientific_report(seed=seed)
        terr_diag = self.m33.analyze_terrain_fire_influence(row=30, col=30, wind_dir_deg=225.0)
        return {
            "generated_at_utc": _utc_now_iso(),
            "registered_models": list_registered_models(),
            "scientific_report": sci,
            "terrain_explainability": terr_diag,
            "validation_history": list(self._validation_history),
        }

    def get_reproducibility_manifest(self, experiment_id: str) -> dict[str, Any]:
        if experiment_id not in self._experiments:
            raise KeyError(f"Experiment '{experiment_id}' not found.")
        exp = self._experiments[experiment_id]
        return {
            "experiment_id": exp["experiment_id"],
            "model_version": exp["model_version"],
            "base_seed": exp["base_seed"],
            "n_runs": exp["n_runs"],
            "steps": exp["steps"],
            "executed_at_utc": exp["executed_at_utc"],
            "software_env": exp["software_env"],
            "data_provenance": exp["data_provenance"],
            "burned_area_summary": exp["burned_area_summary"],
        }
