"""Module 27 — FIRELINE PREDICTIVE INTELLIGENCE unified prediction, forecasting & provenance engine."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from module16 import DataProvenance, get_module16_engine
from module21 import ScenarioConfig, get_module21_lab
from module22 import get_module22_engine, list_registered_models
from synthetic_firms import BlackoutIntelligencePipeline

SCENARIO_PRESETS: dict[str, dict[str, float]] = {
    "baseline": {"temp_offset_c": 0.0, "humidity_offset_pct": 0.0, "wind_multiplier": 1.0},
    "dry_conditions": {"temp_offset_c": 5.0, "humidity_offset_pct": -18.0, "wind_multiplier": 1.2},
    "high_wind": {"temp_offset_c": 2.0, "humidity_offset_pct": -8.0, "wind_multiplier": 1.9},
    "heavy_fuel": {"temp_offset_c": 3.0, "humidity_offset_pct": -10.0, "wind_multiplier": 1.3},
    "rainfall_damping": {"temp_offset_c": -4.0, "humidity_offset_pct": 20.0, "wind_multiplier": 0.7},
}

SUPPORTED_HORIZONS = ("30m", "60m", "24h", "48h", "72h")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PredictiveIntelligenceEngine:
    """Unified prediction, temporal forecasting, scenario comparison & provenance tracker."""

    def __init__(self) -> None:
        self._history: list[dict[str, Any]] = []

    def get_model_inventory(self) -> list[dict[str, Any]]:
        return list_registered_models()

    def run_unified_prediction(
        self,
        *,
        horizon: str = "24h",
        scenario_preset: str = "baseline",
        checkpoint_step: int = 6,
    ) -> dict[str, Any]:
        if horizon not in SUPPORTED_HORIZONS:
            raise ValueError(f"Unsupported horizon '{horizon}'. Choose from {SUPPORTED_HORIZONS}.")
        if scenario_preset not in SCENARIO_PRESETS:
            raise ValueError(f"Unknown scenario preset '{scenario_preset}'.")

        params = SCENARIO_PRESETS[scenario_preset]
        m16 = get_module16_engine()
        ass = m16.assess_risk(**params)
        pred_id = f"PRD-{uuid.uuid4().hex[:8]}"

        if horizon in {"30m", "60m"}:
            # Use CAL01 strictly (never tune/predict on blind labels)
            out = BlackoutIntelligencePipeline().run_checkpoint("CAL01", int(checkpoint_step))
            prob_grid = out["forecast_30m_prob"] if horizon == "30m" else out["forecast_60m_prob"]
            unc_grid = out["uncertainty_grid"]
            mean_risk = round(float(prob_grid.mean()), 4)
            max_risk = round(float(prob_grid.max()), 4)
            mean_unc = round(float(unc_grid.mean()), 4)
            model_id = "blackout_reconstruction_forecaster"
            prov = DataProvenance.SIMULATED.value
        else:
            fc = m16.forecast_horizons(**params)
            h_obj = fc["horizons"][horizon]
            prob_grid = h_obj["risk_grid"]
            unc_grid = h_obj["uncertainty_grid"]
            mean_risk = h_obj["mean_risk"]
            max_risk = h_obj["max_risk"]
            mean_unc = h_obj["mean_uncertainty"]
            model_id = "m16_risk_random_forest"
            prov = fc["data_provenance"]

        record = {
            "prediction_id": pred_id,
            "model_id": model_id,
            "model_version": "1.0.0",
            "forecast_horizon": horizon,
            "scenario_preset": scenario_preset,
            "is_hypothetical_scenario": scenario_preset != "baseline",
            "mean_risk_probability": mean_risk,
            "max_risk_probability": max_risk,
            "mean_uncertainty": mean_unc,
            "high_risk_zones": ass["high_risk_zones"][:5],
            "geographic_extent": "Nilgiris 64x64x100m (EPSG:32643)",
            "generated_at_utc": _utc_now_iso(),
            "data_provenance": prov,
            "requires_human_authorization": True,
            "limitations": [
                "Predictions are model-generated estimates, NOT confirmed wildfire incidents.",
                "Short-term 30m/60m forecasts use CAL01 synthetic packet streams; 24h-72h use persistence-diffusion.",
            ],
        }
        self._history.append(record)
        return {**record, "probability_grid": prob_grid, "uncertainty_grid": unc_grid}

    def compare_prediction_scenarios(self, *, horizon: str = "24h") -> dict[str, Any]:
        rows = []
        for preset in SCENARIO_PRESETS:
            res = self.run_unified_prediction(horizon=horizon, scenario_preset=preset)
            rows.append(
                {
                    "scenario_preset": preset,
                    "is_hypothetical": res["is_hypothetical_scenario"],
                    "mean_risk_probability": res["mean_risk_probability"],
                    "max_risk_probability": res["max_risk_probability"],
                    "mean_uncertainty": res["mean_uncertainty"],
                    "data_provenance": res["data_provenance"],
                }
            )
        return {
            "horizon": horizon,
            "scenarios": rows,
            "note": "Hypothetical presets are explicitly flagged; baseline uses cached environmental grid.",
        }

    def run_nilgiris_predictive_demo(self) -> dict[str, Any]:
        occ = self.run_unified_prediction(horizon="24h", scenario_preset="baseline")
        spread = self.run_unified_prediction(horizon="60m", scenario_preset="baseline")
        comp = self.compare_prediction_scenarios(horizon="24h")
        val = get_module22_engine().evaluate_probabilistic_model(seed=42)
        sim = get_module21_lab().run_single_scenario(ScenarioConfig(name="M27-Predictive-Demo", steps=4, seed=42))
        return {
            "demo_id": "M27-NILGIRIS-PREDICTIVE-DEMO",
            "classification": "DEMONSTRATION_SIMULATED_AND_ESTIMATED",
            "occurrence_24h": {k: v for k, v in occ.items() if k not in {"probability_grid", "uncertainty_grid"}},
            "spread_60m": {k: v for k, v in spread.items() if k not in {"probability_grid", "uncertainty_grid"}},
            "scenario_comparison": comp,
            "validation_summary": {
                "available": val.get("available", False),
                "calibrated_roc_auc": val.get("calibrated_rf", {}).get("roc_auc") if val.get("available") else None,
            },
            "compatible_simulation": sim,
        }

    def list_history(self, limit: int = 50) -> list[dict[str, Any]]:
        return list(self._history[-limit:])
