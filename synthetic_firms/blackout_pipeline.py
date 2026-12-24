"""BLACKOUT-compatible partial-observability loader, reconstruction, forecasting & blind evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, maximum_filter
from sklearn.metrics import brier_score_loss, confusion_matrix, f1_score, log_loss, precision_score, recall_score, roc_auc_score

from mission01.agent_coordinator import GridAgentCoordinator, default_mission01_fleet

from .config import PROVENANCE_LABEL, SYNTHETIC_GRID_SIZE


class SyntheticDatasetLoader:
    """Load model-accessible synthetic observations without ever reading blind ground truth."""

    def __init__(self, root_dir: str | Path = "data/blackout_synthetic") -> None:
        self.root = Path(root_dir)

    def load_scenario_inputs(self, scenario_id: str) -> dict[str, pd.DataFrame]:
        scen_dir = self.root / scenario_id
        if not scen_dir.is_dir():
            raise FileNotFoundError(f"Synthetic scenario directory not found: {scen_dir}")
        packets = pd.read_csv(scen_dir / "packets.csv")
        env = pd.read_csv(scen_dir / "environmental.csv")
        coverage = pd.read_csv(scen_dir / "coverage.csv")
        return {
            "packets": packets,
            "environmental": env,
            "coverage": coverage,
        }

    def load_at_checkpoint(self, scenario_id: str, checkpoint_step: int) -> dict[str, pd.DataFrame]:
        """Strict temporal availability filter: NEVER expose packets with available_step > T."""
        inputs = self.load_scenario_inputs(scenario_id)
        t = int(checkpoint_step)
        pkts = inputs["packets"]
        env = inputs["environmental"]
        cov = inputs["coverage"]
        return {
            "packets": pkts[pkts["available_step"] <= t].copy(),
            "environmental": env[env["available_step"] <= t].copy(),
            "coverage": cov[cov["event_step"] <= t].copy(),
        }


def _conf_to_weight(conf: Any) -> float:
    s = str(conf).strip().lower()
    if s == "h":
        return 0.92
    if s == "n":
        return 0.68
    if s == "l":
        return 0.38
    try:
        return float(np.clip(float(s) / 100.0, 0.1, 0.98))
    except ValueError:
        return 0.50


class BlackoutIntelligencePipeline:
    """Run partial-observability reconstruction, 30m/60m forecasting & containment at checkpoint T."""

    def run_checkpoint(
        self,
        scenario_id: str,
        checkpoint_step: int,
        *,
        root_dir: str | Path = "data/blackout_synthetic",
    ) -> dict[str, Any]:
        loader = SyntheticDatasetLoader(root_dir)
        data = loader.load_at_checkpoint(scenario_id, checkpoint_step)
        pkts = data["packets"]
        cov = data["coverage"]
        env_df = data["environmental"]
        shape = (SYNTHETIC_GRID_SIZE, SYNTHETIC_GRID_SIZE)

        # 1. Dynamic sensor reliability per source up to checkpoint T
        reliability_by_source: dict[str, float] = {}
        if not cov.empty:
            for src_id, grp in cov.groupby("source_id"):
                reliability_by_source[str(src_id)] = float(grp.sort_values("event_step").iloc[-1]["sensor_reliability"])

        # 2. Deduplicate arrived packets by observation_id
        if not pkts.empty:
            pkts = pkts.sort_values("available_step").drop_duplicates(subset=["observation_id"], keep="last")

        # 3. Observed grid + reliability-weighted temporal-spatial hidden-state reconstruction
        observed_grid = np.zeros(shape, dtype=np.uint8)
        raw_evidence = np.zeros(shape, dtype=np.float64)
        sensor_coverage_grid = np.zeros(shape, dtype=np.float64)

        for _, row in pkts.iterrows():
            r, c = int(row["row"]), int(row["col"])
            if not (0 <= r < SYNTHETIC_GRID_SIZE and 0 <= c < SYNTHETIC_GRID_SIZE):
                continue
            src_id = str(row["source_id"])
            rel = reliability_by_source.get(src_id, 0.65)
            conf_w = _conf_to_weight(row["confidence"])
            age = max(0, int(checkpoint_step) - int(row["event_step"]))
            recency_w = float(np.exp(-0.22 * age))
            w = float(np.clip(rel * conf_w * recency_w, 0.05, 0.99))
            raw_evidence[r, c] = max(raw_evidence[r, c], w)
            sensor_coverage_grid[r, c] = max(sensor_coverage_grid[r, c], rel)
            if int(row["event_step"]) == int(checkpoint_step):
                observed_grid[r, c] = 1

        # Spatial smoothing over 375m footprint (~1.4 cells sigma) to reconstruct hidden cells
        smoothed = gaussian_filter(raw_evidence, sigma=1.35, mode="constant")
        reconstructed_prob = np.clip(np.maximum(raw_evidence, 1.35 * smoothed), 0.0, 0.98)
        uncertainty_grid = reconstructed_prob * (1.0 - reconstructed_prob)

        # 4. Wind-aware 30-min (3 steps) and 60-min (6 steps) spread probability forecasts
        valid_env = env_df.dropna(subset=["wind_speed", "wind_direction"]) if not env_df.empty else pd.DataFrame()
        if not valid_env.empty:
            wdir_deg = float(valid_env.iloc[-1]["wind_direction"])
            wspd = float(valid_env.iloc[-1]["wind_speed"])
        else:
            wdir_deg = 45.0
            wspd = 6.0

        def _horizon_forecast(steps_ahead: int) -> np.ndarray:
            # Propagate fire-front envelope without over-diluting perimeter probability
            footprint = 3 if steps_ahead <= 3 else 5
            front_env = maximum_filter(reconstructed_prob, size=footprint, mode="constant")
            sigma = 0.85 + 0.18 * steps_ahead * (1.0 + wspd / 25.0)
            spread = gaussian_filter(front_env, sigma=sigma, mode="constant")
            # Directional wind advection shift (1-2 cells downwind)
            dx = int(round(np.cos(np.radians(wdir_deg)) * min(2.0, 0.25 * steps_ahead * (wspd / 8.0))))
            dy = int(round(-np.sin(np.radians(wdir_deg)) * min(2.0, 0.25 * steps_ahead * (wspd / 8.0))))
            shifted = np.roll(spread, shift=(dy, dx), axis=(0, 1))
            if dy > 0:
                shifted[:dy, :] = 0.0
            elif dy < 0:
                shifted[dy:, :] = 0.0
            if dx > 0:
                shifted[:, :dx] = 0.0
            elif dx < 0:
                shifted[:, dx:] = 0.0
            comb = np.clip(0.35 * front_env + 0.65 * np.maximum(spread, shifted), 0.0, 0.98)
            return comb

        forecast_30m = _horizon_forecast(3)
        forecast_60m = _horizon_forecast(6)
        new_spread_30m = np.clip(forecast_30m * (1.0 - reconstructed_prob), 0.0, 1.0)
        new_spread_60m = np.clip(forecast_60m * (1.0 - reconstructed_prob), 0.0, 1.0)
        cumulative_prob = np.clip(np.maximum(raw_evidence, reconstructed_prob), 0.0, 0.98)

        # 5. Uncertainty-aware containment optimization (risk + uncertainty weighted)
        priority_grid = forecast_30m + 0.25 * uncertainty_grid
        top_idx = np.argsort(priority_grid.ravel())[::-1][:15]
        scored_targets = [
            (int(idx // SYNTHETIC_GRID_SIZE), int(idx % SYNTHETIC_GRID_SIZE), float(priority_grid.ravel()[idx]))
            for idx in top_idx
            if priority_grid.ravel()[idx] > 0.05
        ]
        fleet = default_mission01_fleet(shape)
        coordinator = GridAgentCoordinator(fleet, cell_size_m=100.0)
        containment = coordinator.assign_milp(scored_targets)

        return {
            "scenario_id": scenario_id,
            "checkpoint_step": int(checkpoint_step),
            "data_provenance": PROVENANCE_LABEL,
            "available_packet_count": int(len(pkts)),
            "reliability_by_source": reliability_by_source,
            "observed_grid": observed_grid,
            "reconstructed_prob_grid": reconstructed_prob,
            "uncertainty_grid": uncertainty_grid,
            "sensor_coverage_grid": sensor_coverage_grid,
            "forecast_30m_prob": forecast_30m,
            "forecast_60m_prob": forecast_60m,
            "new_spread_30m_prob": new_spread_30m,
            "new_spread_60m_prob": new_spread_60m,
            "cumulative_affected_prob": cumulative_prob,
            "containment_recommendations": containment,
        }


class BlindEvaluationManager:
    """Evaluator-only scoring against ground_truth.csv (CAL01) or evaluator_only/ground_truth.csv."""

    def __init__(self, root_dir: str | Path = "data/blackout_synthetic") -> None:
        self.root = Path(root_dir)

    def _gt_path(self, scenario_id: str) -> Path:
        if scenario_id == "CAL01":
            return self.root / "CAL01" / "ground_truth.csv"
        return self.root / scenario_id / "evaluator_only" / "ground_truth.csv"

    def evaluate_checkpoint(
        self,
        pipeline_output: dict[str, Any],
        *,
        threshold: float = 0.25,
    ) -> dict[str, Any]:
        scen_id = str(pipeline_output["scenario_id"])
        step = int(pipeline_output["checkpoint_step"])
        gt = pd.read_csv(self._gt_path(scen_id))
        sub = gt[gt["checkpoint_step"] == step].sort_values(["row", "col"])
        if len(sub) != SYNTHETIC_GRID_SIZE * SYNTHETIC_GRID_SIZE:
            raise ValueError(f"Expected 4096 ground-truth cells for {scen_id} step={step}, got {len(sub)}")

        def _score_binary(probs_2d: np.ndarray, truth_col: str) -> dict[str, Any]:
            y_true = sub[truth_col].to_numpy()
            valid = np.isfinite(y_true)
            if not np.any(valid):
                return {"available": False, "reason": "horizon_beyond_simulation_end"}
            yt = y_true[valid].astype(np.uint8)
            yp = probs_2d.ravel()[valid]
            pred = (yp >= threshold).astype(np.uint8)
            cm = confusion_matrix(yt, pred, labels=[0, 1]).tolist()
            auc = float(roc_auc_score(yt, yp)) if np.unique(yt).size == 2 else None
            yp_clipped = np.clip(yp, 1e-6, 1.0 - 1e-6)
            ll = float(log_loss(yt, yp_clipped, labels=[0, 1]))
            mean_pred = float(np.mean(yp))
            obs_rate = float(np.mean(yt))
            inter = int(np.count_nonzero((pred == 1) & (yt == 1)))
            union = int(np.count_nonzero((pred == 1) | (yt == 1)))
            iou = (inter / union) if union > 0 else 1.0
            denom = int(np.count_nonzero(pred == 1)) + int(np.count_nonzero(yt == 1))
            dice = (2.0 * inter / denom) if denom > 0 else 1.0
            pred_ha = float(np.count_nonzero(pred == 1))
            true_ha = float(np.count_nonzero(yt == 1))
            return {
                "available": True,
                "precision": round(float(precision_score(yt, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(yt, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(yt, pred, zero_division=0)), 4),
                "iou": round(iou, 4),
                "dice": round(dice, 4),
                "predicted_area_ha": pred_ha,
                "true_area_ha": true_ha,
                "burned_area_error_ha": round(abs(pred_ha - true_ha), 2),
                "roc_auc": round(auc, 4) if auc is not None else None,
                "brier_score": round(float(brier_score_loss(yt, np.clip(yp, 0.0, 1.0))), 5),
                "log_loss": round(ll, 5),
                "calibration_error": round(abs(mean_pred - obs_rate), 5),
                "confusion_matrix": cm,
            }

        cum_prob = pipeline_output.get("cumulative_affected_prob", pipeline_output["reconstructed_prob_grid"])
        return {
            "scenario_id": scen_id,
            "checkpoint_step": step,
            "reconstruction_active": _score_binary(pipeline_output["reconstructed_prob_grid"], "active_burning_truth"),
            "cumulative_affected": _score_binary(cum_prob, "cumulative_affected_truth") if "cumulative_affected_truth" in sub.columns else {"available": False, "reason": "column_absent"},
            "forecast_30m_new_spread": _score_binary(pipeline_output["new_spread_30m_prob"], "new_spread_30m_truth"),
            "forecast_60m_new_spread": _score_binary(pipeline_output["new_spread_60m_prob"], "new_spread_60m_truth"),
        }
