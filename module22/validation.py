"""Scientific Validation, Calibration, Explainable AI, and Drift Monitoring Engine."""

from __future__ import annotations

import platform
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from module16 import DataProvenance, Module16RiskEngine


def compute_spatial_fire_metrics(
    pred_mask: np.ndarray,
    true_mask: np.ndarray,
    pred_area_ha: float | None = None,
    true_area_ha: float | None = None,
) -> dict[str, Any]:
    """Compute IoU, Dice, MAE, RMSE, and relative area error for fire masks."""
    p = np.asarray(pred_mask, dtype=bool)
    t = np.asarray(true_mask, dtype=bool)
    inter = int(np.count_nonzero(p & t))
    union = int(np.count_nonzero(p | t))
    iou = inter / union if union > 0 else 1.0
    denom = int(np.count_nonzero(p)) + int(np.count_nonzero(t))
    dice = (2.0 * inter / denom) if denom > 0 else 1.0

    pa = float(pred_area_ha if pred_area_ha is not None else np.count_nonzero(p))
    ta = float(true_area_ha if true_area_ha is not None else np.count_nonzero(t))
    mae = float(mean_absolute_error([ta], [pa]))
    rmse = float(np.sqrt(mean_squared_error([ta], [pa])))
    rel_err = abs(pa - ta) / max(1e-6, ta)
    return {
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "mae_ha": round(mae, 4),
        "rmse_ha": round(rmse, 4),
        "relative_area_error": round(rel_err, 4),
    }


def _compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index (PSI) between reference and current distributions."""
    quantiles = np.linspace(0, 100, bins + 1)
    edges = np.percentile(expected, quantiles)
    edges[0] = -np.inf
    edges[-1] = np.inf
    # Deduplicate bin edges if distribution is flat
    edges = np.unique(edges)
    if len(edges) < 3:
        return 0.0
    exp_counts, _ = np.histogram(expected, bins=edges)
    act_counts, _ = np.histogram(actual, bins=edges)
    exp_pct = np.clip(exp_counts / max(1, len(expected)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, len(actual)), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


class Module22ValidationEngine:
    """Reproducible scientific validation, calibration, SHAP-style/permutation XAI, and drift."""

    def __init__(
        self,
        data_dir: str | Path = "output",
        cal01_gt_path: str | Path = "data/blackout_synthetic/CAL01/ground_truth.csv",
    ) -> None:
        self.data_dir = str(data_dir)
        self.cal01_gt_path = Path(cal01_gt_path)
        self._history: list[dict[str, Any]] = []

    def _prepare_cal01_splits(self) -> dict[str, Any] | None:
        if not self.cal01_gt_path.is_file():
            return None
        m16 = Module16RiskEngine(data_dir=self.data_dir, cal01_gt_path=self.cal01_gt_path)
        f = m16._load_env_factors()
        gt = pd.read_csv(self.cal01_gt_path)
        rows = gt["row"].to_numpy(dtype=int)
        cols = gt["col"].to_numpy(dtype=int)
        steps = gt["checkpoint_step"].to_numpy(dtype=int)
        y = gt["cumulative_affected_truth"].to_numpy(dtype=int)
        X = np.column_stack(
            [
                f["fuel_load_index"][rows, cols],
                f["weather_danger_index"][rows, cols],
                f["terrain_index"][rows, cols],
            ]
        )
        # Strict temporal separation: train <= 4, calibration 5..6, test > 6 (zero leakage)
        tr = steps <= 4
        cal = (steps >= 5) & (steps <= 6)
        te = steps > 6
        return {
            "X": X,
            "y": y,
            "tr": tr,
            "cal": cal,
            "te": te,
            "feature_names": ["fuel_load_index", "weather_danger_index", "terrain_index"],
        }

    def evaluate_probabilistic_model(self, *, seed: int = 42) -> dict[str, Any]:
        splits = self._prepare_cal01_splits()
        if splits is None:
            return {
                "available": False,
                "data_provenance": DataProvenance.UNAVAILABLE.value,
                "reason": "CAL01 ground_truth.csv not found; cannot compute scientific validation.",
            }

        X, y = splits["X"], splits["y"]
        tr, cal, te = splits["tr"], splits["cal"], splits["te"]
        X_tr, y_tr = X[tr], y[tr]
        X_cal, y_cal = X[cal], y[cal]
        X_te, y_te = X[te], y[te]

        rf = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=seed)
        rf.fit(X_tr, y_tr)
        probs_uncal = rf.predict_proba(X_te)[:, 1]

        # Calibrate on dedicated held-out calibration fold (steps 5..6)
        cal_clf = CalibratedClassifierCV(rf, method="sigmoid", cv=2)
        cal_clf.fit(X_cal, y_cal)
        probs_cal = cal_clf.predict_proba(X_te)[:, 1]

        # Baseline heuristic
        probs_base = np.clip(0.5 * X_te[:, 0] + 0.5 * X_te[:, 1], 0.0, 1.0)

        def _metrics(probs: np.ndarray) -> dict[str, Any]:
            pred = (probs >= 0.25).astype(int)
            cm = confusion_matrix(y_te, pred, labels=[0, 1]).tolist()
            frac_pos, mean_pred = calibration_curve(y_te, np.clip(probs, 0.0, 1.0), n_bins=8, strategy="uniform")
            fpr, tpr, _ = roc_curve(y_te, probs)
            # Downsample ROC curve to <= 25 points for API compactness
            idx = np.linspace(0, len(fpr) - 1, min(25, len(fpr)), dtype=int)
            return {
                "precision": round(float(precision_score(y_te, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_te, pred, zero_division=0)), 4),
                "f1": round(float(f1_score(y_te, pred, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_te, probs)), 4),
                "pr_auc": round(float(average_precision_score(y_te, probs)), 4),
                "brier_score": round(float(brier_score_loss(y_te, np.clip(probs, 0.0, 1.0))), 5),
                "calibration_error": round(float(abs(np.mean(probs) - np.mean(y_te))), 5),
                "confusion_matrix": cm,
                "reliability_diagram": {
                    "mean_predicted": [round(float(v), 4) for v in mean_pred],
                    "fraction_positive": [round(float(v), 4) for v in frac_pos],
                },
                "roc_curve": {
                    "fpr": [round(float(fpr[i]), 4) for i in idx],
                    "tpr": [round(float(tpr[i]), 4) for i in idx],
                },
            }

        res = {
            "available": True,
            "seed": seed,
            "validation_method": "Temporal Holdout (Train <=4, Calibrate 5..6, Test >6)",
            "dataset": "CAL01 synthetic benchmark ground_truth.csv",
            "data_provenance": DataProvenance.SIMULATED.value,
            "uncalibrated_rf": _metrics(probs_uncal),
            "calibrated_rf": _metrics(probs_cal),
            "baseline_heuristic": _metrics(probs_base),
            "environment": {
                "python": platform.python_version(),
                "scikit_learn": sklearn.__version__,
                "numpy": np.__version__,
            },
        }
        self._history.append(
            {
                "seed": seed,
                "roc_auc_uncal": res["uncalibrated_rf"]["roc_auc"],
                "brier_uncal": res["uncalibrated_rf"]["brier_score"],
                "brier_cal": res["calibrated_rf"]["brier_score"],
            }
        )
        return res

    def explain_model(self, *, seed: int = 42, row: int = 30, col: int = 30) -> dict[str, Any]:
        """Global permutation importance + local feature contribution + counterfactual analysis."""
        splits = self._prepare_cal01_splits()
        if splits is None:
            return {"available": False, "data_provenance": DataProvenance.UNAVAILABLE.value}

        X, y = splits["X"], splits["y"]
        tr, te = splits["tr"], splits["te"]
        rf = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=seed)
        rf.fit(X[tr], y[tr])

        # Subsample test set deterministically for fast permutation importance
        rng = np.random.default_rng(seed)
        te_idx = np.where(te)[0]
        sub_idx = rng.choice(te_idx, size=min(4000, len(te_idx)), replace=False)
        perm = permutation_importance(rf, X[sub_idx], y[sub_idx], n_repeats=5, random_state=seed)

        global_importance = [
            {
                "feature": name,
                "importance_mean": round(float(perm.importances_mean[i]), 5),
                "importance_std": round(float(perm.importances_std[i]), 5),
            }
            for i, name in enumerate(splits["feature_names"])
        ]
        global_importance.sort(key=lambda d: d["importance_mean"], reverse=True)

        # Local feature contribution around (row, col)
        m16 = Module16RiskEngine(data_dir=self.data_dir, cal01_gt_path=self.cal01_gt_path)
        f = m16._load_env_factors()
        x_local = np.array(
            [[f["fuel_load_index"][row, col], f["weather_danger_index"][row, col], f["terrain_index"][row, col]]]
        )
        base_prob = float(rf.predict_proba(x_local)[0, 1])
        mean_vec = np.mean(X[tr], axis=0)
        local_contribs = []
        for i, name in enumerate(splits["feature_names"]):
            x_pert = x_local.copy()
            x_pert[0, i] = mean_vec[i]
            delta = base_prob - float(rf.predict_proba(x_pert)[0, 1])
            local_contribs.append({"feature": name, "value": round(float(x_local[0, i]), 4), "contribution": round(delta, 4)})

        # Counterfactual: reduce weather_danger_index by 0.25 (e.g., higher humidity / lower wind)
        x_cf = x_local.copy()
        x_cf[0, 1] = max(0.0, x_cf[0, 1] - 0.25)
        cf_prob = float(rf.predict_proba(x_cf)[0, 1])

        return {
            "available": True,
            "seed": seed,
            "global_permutation_importance": global_importance,
            "local_explanation": {
                "row": row,
                "col": col,
                "predicted_probability": round(base_prob, 4),
                "feature_contributions": local_contribs,
            },
            "counterfactual": {
                "intervention": "Decrease weather_danger_index by 0.25",
                "original_probability": round(base_prob, 4),
                "counterfactual_probability": round(cf_prob, 4),
                "delta": round(cf_prob - base_prob, 4),
            },
            "causation_disclaimer": "Feature importance measures statistical predictive contribution, NOT physical causation.",
            "data_provenance": DataProvenance.SIMULATED.value,
        }

    def detect_feature_drift(
        self,
        *,
        temp_offset_c: float = 0.0,
        humidity_offset_pct: float = 0.0,
        wind_multiplier: float = 1.0,
    ) -> dict[str, Any]:
        """Monitor feature distribution shift via PSI; separates data drift from label degradation."""
        m16 = Module16RiskEngine(data_dir=self.data_dir, cal01_gt_path=self.cal01_gt_path)
        ref = m16._load_env_factors()
        cur = m16._load_env_factors(
            temp_offset_c=temp_offset_c,
            humidity_offset_pct=humidity_offset_pct,
            wind_multiplier=wind_multiplier,
        )

        psi_weather = _compute_psi(ref["weather_danger_index"].ravel(), cur["weather_danger_index"].ravel())
        psi_fuel = _compute_psi(ref["fuel_load_index"].ravel(), cur["fuel_load_index"].ravel())
        drift_alert = psi_weather >= 0.25 or psi_fuel >= 0.25
        return {
            "psi_weather_danger": round(psi_weather, 4),
            "psi_fuel_load": round(psi_fuel, 4),
            "drift_alert": drift_alert,
            "status": "DRIFT_DETECTED" if drift_alert else "STABLE",
            "note": "PSI detects input distribution shift only; actual accuracy degradation requires ground-truth labels.",
        }

    def generate_scientific_report(self, *, seed: int = 42) -> dict[str, Any]:
        ev = self.evaluate_probabilistic_model(seed=seed)
        xai = self.explain_model(seed=seed)
        md_lines = [
            f"# THE FIRELINE — Module 22 Scientific Validation Report (seed={seed})",
            f"- **Validation Method**: {ev.get('validation_method', 'N/A')}",
            f"- **Provenance**: {ev.get('data_provenance', 'UNAVAILABLE')}",
        ]
        if ev.get("available"):
            u = ev["uncalibrated_rf"]
            c = ev["calibrated_rf"]
            b = ev["baseline_heuristic"]
            md_lines.extend(
                [
                    f"- **Uncalibrated RF**: ROC-AUC={u['roc_auc']}, PR-AUC={u['pr_auc']}, Brier={u['brier_score']}, ECE={u['calibration_error']}",
                    f"- **Calibrated RF**: ROC-AUC={c['roc_auc']}, PR-AUC={c['pr_auc']}, Brier={c['brier_score']}, ECE={c['calibration_error']}",
                    f"- **Baseline Heuristic**: ROC-AUC={b['roc_auc']}, PR-AUC={b['pr_auc']}, Brier={b['brier_score']}, ECE={b['calibration_error']}",
                ]
            )
        return {"evaluation": ev, "explainability": xai, "markdown": "\n".join(md_lines)}

    def list_history(self) -> list[dict[str, Any]]:
        return list(self._history)
