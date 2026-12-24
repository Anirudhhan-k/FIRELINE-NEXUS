from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np

try:
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )
except ImportError:  # pragma: no cover
    average_precision_score = brier_score_loss = log_loss = None
    precision_score = recall_score = f1_score = roc_auc_score = None

from .feature_extractor import FeatureExtractor
from .fire_prediction_model import FirePredictionModel
from .input_processor import InputProcessor
from .risk_classifier import RiskClassifier
from .threat_detector import ThreatDetector


class EvaluationEngine:
    """Orchestrate synthetic/experimental wildfire spread and risk evaluation."""

    def __init__(
        self,
        random_seed: Optional[int] = None,
        high_risk_threshold: float = 0.65,
        risk_classifier: Optional[RiskClassifier] = None,
        model_type: str = "random_forest",
    ) -> None:
        if isinstance(high_risk_threshold, bool) or not np.isscalar(
            high_risk_threshold
        ):
            raise ValueError("high_risk_threshold must be between 0 and 1")
        high_risk_threshold = float(high_risk_threshold)
        if not np.isfinite(high_risk_threshold) or not (
            0 <= high_risk_threshold <= 1
        ):
            raise ValueError("high_risk_threshold must be between 0 and 1")

        self.random_seed = random_seed
        self.high_risk_threshold = high_risk_threshold
        self.input_processor = InputProcessor()
        self.feature_extractor = FeatureExtractor()
        self.prediction_model = FirePredictionModel(
            random_seed=random_seed,
            model_type=model_type,
        )
        self.risk_classifier = risk_classifier or RiskClassifier()
        self.threat_detector = ThreatDetector()
        self.last_ground_truth_evaluation: dict[str, float] = {}
        self.last_probability_grid: Optional[np.ndarray] = None
        self.last_high_risk_mask: Optional[np.ndarray] = None

    def train(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ) -> "EvaluationEngine":
        self.prediction_model.fit(features, targets, feature_names)
        return self

    def evaluate(self, inputs: Mapping[str, object]) -> dict[str, object]:
        """Return a JSON-safe synthetic risk and spread prediction."""
        processed = self.input_processor.process(inputs)
        feature_matrix, eligible_flat = self.feature_extractor.extract(processed)
        probabilities_flat = self.prediction_model.predict_spread_probability(
            feature_matrix
        )

        shape = processed["current_fire_grid"].shape
        probabilities = np.zeros(shape, dtype=np.float64)
        probabilities_flat = np.clip(probabilities_flat, 0.0, 1.0)
        probabilities.reshape(-1)[eligible_flat] = probabilities_flat[eligible_flat]
        self.last_probability_grid = probabilities.copy()

        high_risk_mask = (probabilities >= self.high_risk_threshold) & (
            processed["current_fire_grid"] == 0
        )
        self.last_high_risk_mask = high_risk_mask.copy()

        unburned_probability_mask = (
            processed["current_fire_grid"] == 0
        )
        if np.any(high_risk_mask):
            mean_probability = float(np.mean(probabilities[high_risk_mask]))
        elif np.any(unburned_probability_mask):
            mean_probability = float(
                np.mean(probabilities[unburned_probability_mask])
            )
        else:
            mean_probability = 0.0
        predicted_burned_area = (
            int(np.count_nonzero(processed["current_fire_grid"] == 2))
            + int(np.count_nonzero(probabilities >= 0.5))
        )
        cell_size_m = float(processed.get("cell_size_m", 30.0))
        threat = self.threat_detector.detect(
            high_risk_mask,
            processed["current_fire_grid"],
            processed["settlements"],
            processed["infrastructure"],
            cell_size_m=cell_size_m,
        )
        # Transparent weather fire-danger proxy (0-1) from temperature, RH, wind, rainfall.
        temp = float(processed["temperature"])
        rh = float(processed["humidity"])
        wind_spd = float(processed["wind_speed"])
        rain = float(processed["rainfall"])
        weather_danger = float(
            np.clip(
                (
                    0.35 * np.clip((temp - 10.0) / 35.0, 0.0, 1.0)
                    + 0.35 * np.clip((100.0 - rh) / 100.0, 0.0, 1.0)
                    + 0.30 * np.clip(wind_spd / 20.0, 0.0, 1.0)
                )
                / (1.0 + 0.05 * rain),
                0.0,
                1.0,
            )
        )
        pop_exposed = sum(
            int(s.get("population_exposed", 0)) for s in threat["settlements"]
        )
        max_intensity = float(np.max(processed["fire_intensity"]))
        breakdown = self.risk_classifier.calculate_score_with_breakdown(
            probabilities.reshape(-1),
            processed["current_fire_grid"],
            high_risk_mask,
            threatened_asset_count=(
                len(threat["settlements"])
                + len(threat["infrastructure"])
            ),
            weather_danger=weather_danger,
            max_intensity=max_intensity,
            population_exposed=pop_exposed,
        )
        current_risk_score = float(breakdown["score"])
        risk_classification = str(breakdown["classification"])

        rows, cols = np.where(high_risk_mask)
        high_risk_coordinates = [
            {
                "row": int(row),
                "col": int(col),
                "spread_probability": float(probabilities[row, col]),
            }
            for row, col in zip(rows, cols)
        ]
        high_risk_coordinates.sort(
            key=lambda item: item["spread_probability"],
            reverse=True,
        )

        if self.prediction_model.is_fitted:
            confidence = float(
                np.clip(
                    0.60
                    + 0.25 * float(np.mean(probabilities))
                    + 0.15 * float(np.mean(high_risk_mask)),
                    0.0,
                    1.0,
                )
            )
            model_status = "trained_synthetic_model"
        else:
            confidence = float(
                np.clip(
                    0.35
                    + 0.25 * mean_probability
                    + 0.10 * float(np.mean(high_risk_mask)),
                    0.0,
                    0.75,
                )
            )
            model_status = "transparent_heuristic_not_trained"

        explanation = self._build_explanation(processed)
        result = {
            "current_risk_score": round(current_risk_score, 2),
            "risk_classification": risk_classification,
            "risk_score_breakdown": breakdown,
            "predicted_spread_probability": mean_probability,
            "predicted_burned_area": predicted_burned_area,
            "high_risk_coordinates": high_risk_coordinates,
            "threatened_settlements": threat["settlements"],
            "threatened_infrastructure": threat["infrastructure"],
            "population_exposed": pop_exposed,
            "confidence_level": confidence,
            "explanation": explanation,
            "model_status": model_status,
            "prediction_latency_ms": round(
                float(getattr(self.prediction_model, "last_inference_latency_ms", 0.0)),
                3,
            ),
            "prediction_disclaimer": (
                "Synthetic/prototype prediction only; not operational wildfire forecasting."
            ),
        }
        return result

    @staticmethod
    def evaluate_burned_area_regression(
        predicted_area: np.ndarray,
        ground_truth_area: np.ndarray,
    ) -> dict[str, float]:
        """Return MAE and RMSE for burned-area regression validation."""
        pred = np.asarray(predicted_area, dtype=np.float64).reshape(-1)
        truth = np.asarray(ground_truth_area, dtype=np.float64).reshape(-1)
        if pred.shape != truth.shape or pred.size == 0:
            raise ValueError("prediction and truth arrays must match and be non-empty")
        if not np.isfinite(pred).all() or not np.isfinite(truth).all():
            raise ValueError("arrays must contain finite values")
        err = pred - truth
        return {
            "mae": float(np.mean(np.abs(err))),
            "rmse": float(np.sqrt(np.mean(err ** 2))),
        }

    def _build_explanation(
        self,
        inputs: Mapping[str, object],
    ) -> list[str]:
        fire = np.asarray(inputs["current_fire_grid"])
        moisture = np.asarray(inputs["fuel_moisture"])
        slope = np.asarray(inputs["terrain_slope"])
        vegetation = np.asarray(inputs["vegetation_density"])
        explanations = [
            f"Active burning cells: {int(np.count_nonzero(fire == 1))}",
            f"Wind: {float(inputs['wind_speed']):.2f} m/s at "
            f"{float(inputs['wind_direction']):.1f} degrees "
            "(0=East, 90=North)",
            f"Temperature: {float(inputs['temperature']):.1f} C",
            f"Relative humidity: {float(inputs['humidity']):.1f}%",
            f"Mean fuel moisture: {float(np.mean(moisture)):.3f}",
            f"Mean vegetation density: {float(np.mean(vegetation)):.3f}",
            f"Maximum terrain slope: {float(np.max(slope)):.1f} degrees",
        ]
        importance = self.prediction_model.get_feature_importance()
        if importance:
            leading = sorted(
                importance.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:3]
            explanations.append(
                "Leading trained features: "
                + ", ".join(
                    f"{name} ({value:.3f})"
                    for name, value in leading
                )
            )
        return explanations

    def evaluate_ground_truth(
        self,
        predicted_probability: np.ndarray,
        ground_truth: np.ndarray,
        threshold: float = 0.5,
    ) -> dict[str, float | None]:
        """Return precision, recall, F1 and ROC-AUC for validation data."""
        probability = np.asarray(predicted_probability, dtype=np.float64).reshape(-1)
        truth = np.asarray(ground_truth).reshape(-1)
        if probability.shape != truth.shape:
            raise ValueError("prediction and ground_truth shapes must match")
        if probability.size == 0:
            raise ValueError("evaluation arrays cannot be empty")
        if np.any(~np.isfinite(probability)):
            raise ValueError("predicted probabilities must be finite")
        if np.any((probability < 0) | (probability > 1)):
            raise ValueError("predicted probabilities must be between 0 and 1")
        if np.any(~np.isin(truth, (0, 1))):
            raise ValueError("ground_truth must contain binary 0/1 values")
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("threshold must be between 0 and 1")

        predicted = (probability >= threshold).astype(np.uint8)
        true_positive = np.count_nonzero((predicted == 1) & (truth == 1))
        false_positive = np.count_nonzero((predicted == 1) & (truth == 0))
        false_negative = np.count_nonzero((predicted == 0) & (truth == 1))
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0.0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        roc_auc: float | None = None
        if (
            roc_auc_score is not None
            and np.unique(truth).size == 2
        ):
            roc_auc = float(roc_auc_score(truth, probability))

        metrics = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": roc_auc,
        }
        self.last_ground_truth_evaluation = metrics
        return metrics

    def evaluate_ground_truth_extended(
        self,
        predicted_probability: np.ndarray,
        ground_truth: np.ndarray,
        threshold: float = 0.5,
    ) -> dict[str, float | None]:
        """Return precision, recall, F1, ROC-AUC, PR-AUC, Brier score, and log loss."""
        base = self.evaluate_ground_truth(predicted_probability, ground_truth, threshold=threshold)
        probability = np.asarray(predicted_probability, dtype=np.float64).reshape(-1)
        truth = np.asarray(ground_truth).reshape(-1)
        pr_auc: float | None = None
        logloss: float | None = None
        brier: float | None = None
        if np.unique(truth).size == 2:
            if average_precision_score is not None:
                pr_auc = float(average_precision_score(truth, probability))
            if log_loss is not None:
                logloss = float(log_loss(truth, np.clip(probability, 1e-7, 1.0 - 1e-7)))
        if brier_score_loss is not None:
            brier = float(brier_score_loss(truth, probability))
        return {
            **base,
            "pr_auc": pr_auc,
            "brier_score": brier,
            "log_loss": logloss,
        }
