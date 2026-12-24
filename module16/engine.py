"""Module 16 — Predictive Risk Intelligence Engine.

Reuses Mission 01's 64x64x100m Nilgiris environmental pipeline and FIRMS ObservationStore,
providing multi-factor susceptibility, 24h/48h/72h risk forecasts, uncertainty estimation,
and leak-free spatial/temporal holdout validation against baseline models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from firms.storage import ObservationStore
from mission01.data_pipeline import build_mission01_environment
from synthetic_firms.wildfire_truth import grid_cell_lat_lon

from .models import DataProvenance, RiskClass, classify_risk_score


def _norm01(arr: np.ndarray, lo: float, hi: float) -> np.ndarray:
    return np.clip((arr.astype(np.float64) - lo) / max(1e-6, hi - lo), 0.0, 1.0)


class Module16RiskEngine:
    """Multi-factor predictive wildfire risk, horizon forecasting, and backtesting."""

    def __init__(
        self,
        data_dir: str | Path = "output",
        firms_db_path: str | Path = "data/firms_observations.sqlite3",
        cal01_gt_path: str | Path = "data/blackout_synthetic/CAL01/ground_truth.csv",
    ) -> None:
        self.data_dir = str(data_dir)
        self.firms_db_path = Path(firms_db_path)
        self.cal01_gt_path = Path(cal01_gt_path)

    def _load_env_factors(
        self,
        *,
        temp_offset_c: float = 0.0,
        humidity_offset_pct: float = 0.0,
        wind_multiplier: float = 1.0,
    ) -> dict[str, Any]:
        env = build_mission01_environment(self.data_dir)
        b = env.bundle

        temp = b.temperature_c + float(temp_offset_c)
        hum = np.clip(b.humidity_pct + float(humidity_offset_pct), 5.0, 98.0)
        wspd = np.clip(b.wind_speed_m_s * float(wind_multiplier), 0.0, 40.0)

        fuel_norm = _norm01(b.fuel_density_norm, 0.0, 1.0)
        moist_dryness = 1.0 - _norm01(b.fuel_moisture, 0.05, 0.50)
        fuel_load_index = np.clip(0.60 * fuel_norm + 0.40 * moist_dryness, 0.0, 1.0)

        temp_norm = _norm01(temp, 15.0, 45.0)
        hum_dryness = 1.0 - _norm01(hum, 15.0, 90.0)
        wind_norm = _norm01(wspd, 0.0, 20.0)
        weather_danger_index = np.clip(0.35 * temp_norm + 0.40 * hum_dryness + 0.25 * wind_norm, 0.0, 1.0)

        slope_norm = _norm01(b.slope_deg, 0.0, 45.0)
        elev_norm = _norm01(b.elevation_m, 500.0, 2600.0)
        aspect_rad = np.radians(b.aspect_deg.astype(np.float64))
        # South/West sun-exposed slopes carry slightly higher drying factor
        aspect_exposure = 0.5 * (1.0 - np.cos(aspect_rad - np.radians(215.0)))
        terrain_index = np.clip(0.60 * slope_norm + 0.25 * aspect_exposure + 0.15 * elev_norm, 0.0, 1.0)

        # Optional cached FIRMS historical ignition density
        hist_grid = np.zeros_like(fuel_norm)
        hist_count = 0
        hist_prov = DataProvenance.UNAVAILABLE.value
        if self.firms_db_path.is_file():
            store = ObservationStore(self.firms_db_path)
            try:
                rows = store.list_recent(limit=2000)
                hist_count = len(rows)
                if rows:
                    hist_prov = DataProvenance.CACHED.value
                    for r in rows:
                        lat, lon = float(r["latitude"]), float(r["longitude"])
                        if 11.30 <= lat <= 11.50 and 76.60 <= lon <= 76.85:
                            rr = int(np.clip((11.50 - lat) / 0.20 * 63.0, 0, 63))
                            cc = int(np.clip((lon - 76.60) / 0.25 * 63.0, 0, 63))
                            hist_grid[rr, cc] = min(1.0, hist_grid[rr, cc] + 0.4)
                    if np.any(hist_grid > 0):
                        hist_grid = np.clip(gaussian_filter(hist_grid, sigma=1.8), 0.0, 1.0)
            finally:
                store.close()

        return {
            "fuel_load_index": fuel_load_index,
            "weather_danger_index": weather_danger_index,
            "terrain_index": terrain_index,
            "historical_ignition_grid": hist_grid,
            "historical_count": hist_count,
            "historical_provenance": hist_prov,
            "env_confidence": np.clip(b.confidence_grid.astype(np.float64), 0.1, 0.99),
            "validity_mask": b.validity_mask,
        }

    def assess_risk(
        self,
        *,
        temp_offset_c: float = 0.0,
        humidity_offset_pct: float = 0.0,
        wind_multiplier: float = 1.0,
    ) -> dict[str, Any]:
        f = self._load_env_factors(
            temp_offset_c=temp_offset_c,
            humidity_offset_pct=humidity_offset_pct,
            wind_multiplier=wind_multiplier,
        )
        # Weighted multi-factor wildfire susceptibility
        susceptibility = np.clip(
            0.38 * f["fuel_load_index"]
            + 0.34 * f["weather_danger_index"]
            + 0.20 * f["terrain_index"]
            + 0.08 * f["historical_ignition_grid"],
            0.0,
            1.0,
        )
        uncertainty = np.clip(1.0 - f["env_confidence"] + 0.08 * (1.0 - (1.0 if f["historical_count"] > 0 else 0.0)), 0.05, 0.95)
        confidence = np.clip(1.0 - uncertainty, 0.05, 0.95)

        class_counts = {rc.value: 0 for rc in RiskClass}
        class_grid = np.empty(susceptibility.shape, dtype=object)
        for r in range(susceptibility.shape[0]):
            for c in range(susceptibility.shape[1]):
                rc = classify_risk_score(float(susceptibility[r, c])).value
                class_grid[r, c] = rc
                class_counts[rc] += 1

        # Top high-risk zones
        flat_idx = np.argsort(susceptibility.ravel())[::-1][:8]
        high_risk_zones: list[dict[str, Any]] = []
        for idx in flat_idx:
            rr, cc = int(idx // 64), int(idx % 64)
            score = round(float(susceptibility[rr, cc]), 4)
            lat, lon = grid_cell_lat_lon(rr, cc)
            drivers = {
                "Fuel & Moisture": float(f["fuel_load_index"][rr, cc]),
                "Weather Danger": float(f["weather_danger_index"][rr, cc]),
                "Terrain": float(f["terrain_index"][rr, cc]),
            }
            dominant = max(drivers, key=drivers.get)
            high_risk_zones.append(
                {
                    "row": rr,
                    "col": cc,
                    "latitude": lat,
                    "longitude": lon,
                    "risk_score": score,
                    "risk_class": classify_risk_score(score).value,
                    "dominant_driver": dominant,
                    "confidence": round(float(confidence[rr, cc]), 3),
                }
            )

        recs = []
        if class_counts["EXTREME"] + class_counts["VERY_HIGH"] > 0:
            recs.append("Prioritize 24h satellite & drone watch over VERY_HIGH/EXTREME cells.")
        if float(np.mean(f["weather_danger_index"])) >= 0.55:
            recs.append("Elevated weather fire-danger index; verify local wind/humidity stations.")
        if f["historical_count"] == 0:
            recs.append("No cached FIRMS historical detections in DB; historical weight defaults to 0 (UNAVAILABLE).")

        return {
            "grid_shape": [64, 64],
            "mean_risk_score": round(float(np.mean(susceptibility)), 4),
            "max_risk_score": round(float(np.max(susceptibility)), 4),
            "mean_uncertainty": round(float(np.mean(uncertainty)), 4),
            "risk_class_distribution": class_counts,
            "high_risk_zones": high_risk_zones,
            "monitoring_recommendations": recs,
            "factor_means": {
                "fuel_load_index": round(float(np.mean(f["fuel_load_index"])), 4),
                "weather_danger_index": round(float(np.mean(f["weather_danger_index"])), 4),
                "terrain_index": round(float(np.mean(f["terrain_index"])), 4),
                "historical_ignition_index": round(float(np.mean(f["historical_ignition_grid"])), 4),
            },
            "provenance": {
                "terrain_and_fuel": DataProvenance.CACHED.value,
                "weather_inputs": DataProvenance.ESTIMATED.value if (temp_offset_c or humidity_offset_pct or wind_multiplier != 1.0) else DataProvenance.CACHED.value,
                "historical_firms": f["historical_provenance"],
                "risk_scores": DataProvenance.ESTIMATED.value,
            },
            "susceptibility_grid": susceptibility,
            "uncertainty_grid": uncertainty,
            "risk_class_grid": class_grid,
        }

    def forecast_horizons(
        self,
        *,
        temp_offset_c: float = 0.0,
        humidity_offset_pct: float = 0.0,
        wind_multiplier: float = 1.0,
    ) -> dict[str, Any]:
        """Generate 24h, 48h, and 72h risk forecasts with horizon-growing uncertainty."""
        base = self.assess_risk(
            temp_offset_c=temp_offset_c,
            humidity_offset_pct=humidity_offset_pct,
            wind_multiplier=wind_multiplier,
        )
        base_grid = base["susceptibility_grid"]
        base_unc = base["uncertainty_grid"]

        horizons: dict[str, Any] = {}
        for label, hours, dry_drift, unc_boost in [
            ("24h", 24, 0.02, 0.06),
            ("48h", 48, 0.04, 0.14),
            ("72h", 72, 0.06, 0.22),
        ]:
            # Spatial diffusion + cumulative drying drift
            smooth = gaussian_filter(base_grid, sigma=0.6 + hours / 72.0)
            pred_grid = np.clip(0.75 * base_grid + 0.25 * smooth + dry_drift, 0.0, 1.0)
            unc_grid = np.clip(base_unc + unc_boost, 0.05, 0.98)
            dist = {rc.value: 0 for rc in RiskClass}
            for val in pred_grid.ravel():
                dist[classify_risk_score(float(val)).value] += 1
            horizons[label] = {
                "horizon_hours": hours,
                "mean_risk": round(float(np.mean(pred_grid)), 4),
                "max_risk": round(float(np.max(pred_grid)), 4),
                "mean_uncertainty": round(float(np.mean(unc_grid)), 4),
                "risk_class_distribution": dist,
                "risk_grid": pred_grid,
                "uncertainty_grid": unc_grid,
            }

        return {
            "horizons": horizons,
            "data_provenance": DataProvenance.ESTIMATED.value,
            "limitations": [
                "24h/48h/72h forecasts use persistence-diffusion extrapolation without live NWP weather feeds.",
                "Uncertainty increases monotonically with forecast horizon.",
            ],
        }

    def run_backtest_validation(self, *, seed: int = 42) -> dict[str, Any]:
        """Reproducible spatial & temporal holdout validation against CAL01 ground truth."""
        if not self.cal01_gt_path.is_file():
            return {
                "available": False,
                "reason": "CAL01 ground_truth.csv not found; cannot run historical backtest.",
                "data_provenance": DataProvenance.UNAVAILABLE.value,
            }

        f = self._load_env_factors()
        gt = pd.read_csv(self.cal01_gt_path)
        rows_idx = gt["row"].to_numpy(dtype=int)
        cols_idx = gt["col"].to_numpy(dtype=int)
        steps = gt["checkpoint_step"].to_numpy(dtype=int)
        y = gt["cumulative_affected_truth"].to_numpy(dtype=int)

        X = np.column_stack(
            [
                f["fuel_load_index"][rows_idx, cols_idx],
                f["weather_danger_index"][rows_idx, cols_idx],
                f["terrain_index"][rows_idx, cols_idx],
            ]
        )
        # Baseline heuristic: mean of fuel + weather
        baseline_prob = np.clip(0.5 * X[:, 0] + 0.5 * X[:, 1], 0.0, 1.0)

        def _eval_split(train_mask: np.ndarray, test_mask: np.ndarray, split_name: str) -> dict[str, Any]:
            yt_tr, yt_te = y[train_mask], y[test_mask]
            if np.unique(yt_tr).size < 2 or np.unique(yt_te).size < 2:
                return {"split": split_name, "available": False, "reason": "single_class_in_split"}
            clf = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=seed)
            clf.fit(X[train_mask], yt_tr)
            yp = clf.predict_proba(X[test_mask])[:, 1]
            yb = baseline_prob[test_mask]

            def _metrics(probs: np.ndarray) -> dict[str, float]:
                pred = (probs >= 0.25).astype(int)
                return {
                    "precision": round(float(precision_score(yt_te, pred, zero_division=0)), 4),
                    "recall": round(float(recall_score(yt_te, pred, zero_division=0)), 4),
                    "f1": round(float(f1_score(yt_te, pred, zero_division=0)), 4),
                    "roc_auc": round(float(roc_auc_score(yt_te, probs)), 4),
                    "pr_auc": round(float(average_precision_score(yt_te, probs)), 4),
                    "brier_score": round(float(brier_score_loss(yt_te, probs)), 5),
                    "calibration_error": round(float(abs(np.mean(probs) - np.mean(yt_te))), 5),
                }

            return {
                "split": split_name,
                "available": True,
                "train_samples": int(np.sum(train_mask)),
                "test_samples": int(np.sum(test_mask)),
                "random_forest_model": _metrics(yp),
                "baseline_heuristic": _metrics(yb),
            }

        # 1. Temporal holdout: train steps <= 6, test steps > 6
        temporal = _eval_split(steps <= 6, steps > 6, "temporal_holdout_step_gt_6")
        # 2. Spatial holdout: train West half col < 32, test East half col >= 32 (or vice versa if single-class)
        spatial_mask = cols_idx < 32
        if np.unique(y[spatial_mask]).size < 2 or np.unique(y[~spatial_mask]).size < 2:
            spatial_mask = rows_idx < 32
        spatial = _eval_split(spatial_mask, ~spatial_mask, "spatial_holdout")

        return {
            "available": True,
            "seed": seed,
            "dataset": "CAL01 synthetic benchmark ground_truth.csv",
            "data_provenance": DataProvenance.SIMULATED.value,
            "temporal_holdout": temporal,
            "spatial_holdout": spatial,
            "limitations": [
                "Validated on CAL01 synthetic ground truth; real multi-year Nilgiris perimeter archives are not bundled."
            ],
        }
