from __future__ import annotations

from time import perf_counter
from typing import Optional

import numpy as np

try:
    from sklearn.ensemble import (
        GradientBoostingClassifier,
        RandomForestClassifier,
    )
except ImportError:  # pragma: no cover - handled as a documented fallback
    GradientBoostingClassifier = None
    RandomForestClassifier = None


class FirePredictionModel:
    """Baseline Random Forest / Gradient Boosting spread classifier with heuristic fallback."""

    SUPPORTED_MODEL_TYPES = ("random_forest", "gradient_boosting")

    def __init__(
        self,
        random_seed: Optional[int] = None,
        n_estimators: int = 150,
        max_depth: Optional[int] = 12,
        model_type: str = "random_forest",
        **legacy_options: object,
    ) -> None:
        if "random_state" in legacy_options:
            if random_seed is not None:
                raise ValueError("provide only one random seed argument")
            random_seed = legacy_options["random_state"]  # type: ignore[assignment]
        unknown = set(legacy_options) - {"random_state"}
        if unknown:
            raise ValueError(f"unknown model option(s): {sorted(unknown)}")
        if random_seed is not None:
            if isinstance(random_seed, bool) or not isinstance(
                random_seed, (int, np.integer)
            ):
                raise ValueError("random_seed must be an integer or None")
            if random_seed < 0:
                raise ValueError("random_seed must be non-negative")
        if n_estimators <= 0:
            raise ValueError("n_estimators must be positive")
        if max_depth is not None and max_depth <= 0:
            raise ValueError("max_depth must be positive")
        if model_type not in self.SUPPORTED_MODEL_TYPES:
            raise ValueError(
                f"model_type must be one of {self.SUPPORTED_MODEL_TYPES}"
            )

        self.random_seed = None if random_seed is None else int(random_seed)
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.model_type = str(model_type)
        self.model = None
        self.is_fitted = False
        self.feature_names: list[str] = []
        self.feature_count: Optional[int] = None
        self.last_inference_latency_ms: float = 0.0

    def fit(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        feature_names: Optional[list[str]] = None,
    ) -> "FirePredictionModel":
        features = np.asarray(features, dtype=np.float64)
        targets = np.asarray(targets)
        if features.ndim != 2:
            raise ValueError("features must be a 2D matrix")
        if targets.ndim != 1 or targets.shape[0] != features.shape[0]:
            raise ValueError("targets must have one value per feature row")
        if not np.isfinite(features).all():
            raise ValueError("features contain NaN or infinite values")
        if self.feature_count is not None and features.shape[1] != self.feature_count:
            raise ValueError("prediction features do not match fitted feature count")
        if np.any(~np.isin(targets, (0, 1))):
            raise ValueError("targets must contain binary 0/1 values")
        if np.unique(targets).size < 2:
            raise ValueError("training targets must contain both classes")
        if feature_names is not None and len(feature_names) != features.shape[1]:
            raise ValueError("feature_names length must match feature matrix width")
        if self.model_type == "gradient_boosting":
            if GradientBoostingClassifier is None:
                raise RuntimeError(
                    "scikit-learn is required for Gradient Boosting prediction"
                )
            self.model = GradientBoostingClassifier(
                n_estimators=self.n_estimators,
                max_depth=min(self.max_depth or 4, 6),
                learning_rate=0.08,
                random_state=self.random_seed,
            )
            # Balance positive/negative classes via sample weights (matches RF balanced mode).
            n_pos = int(np.count_nonzero(targets == 1))
            n_neg = int(np.count_nonzero(targets == 0))
            if n_pos > 0 and n_neg > 0:
                w_pos = len(targets) / (2.0 * n_pos)
                w_neg = len(targets) / (2.0 * n_neg)
                sample_weight = np.where(targets == 1, w_pos, w_neg)
            else:
                sample_weight = None
            self.model.fit(features, targets, sample_weight=sample_weight)
        else:
            if RandomForestClassifier is None:
                raise RuntimeError(
                    "scikit-learn is required for fitted Random Forest prediction"
                )
            self.model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_seed,
                class_weight="balanced",
            )
            self.model.fit(features, targets)
        self.is_fitted = True
        self.feature_count = features.shape[1]
        self.feature_names = list(feature_names or [])
        return self

    def predict_spread_probability(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        started = perf_counter()
        features = np.asarray(features, dtype=np.float64)
        if features.ndim != 2:
            raise ValueError("features must be a 2D matrix")
        if not np.isfinite(features).all():
            raise ValueError("features contain NaN or infinite values")

        if self.model is not None and self.is_fitted:
            result = np.asarray(
                self.model.predict_proba(features)[:, 1],
                dtype=np.float64,
            )
            self.last_inference_latency_ms = (perf_counter() - started) * 1000.0
            return result

        if features.shape[1] < 17:
            raise ValueError("feature matrix is missing required feature columns")

        burning_neighbors = features[:, 1]
        vegetation = features[:, 3]
        remaining = features[:, 4]
        moisture = features[:, 5]
        slope = features[:, 6]
        wind_speed = features[:, 12]
        wind_alignment = features[:, 13]
        temperature = features[:, 14]
        humidity = features[:, 15]
        rainfall = features[:, 16]

        probability = (
            0.42 * np.clip(burning_neighbors / 0.125, 0, 1)
            + 0.22 * np.clip(vegetation, 0, 1)
            + 0.14 * np.clip(remaining, 0, 1)
            + 0.10 * np.clip(1.0 - moisture, 0, 1)
            + 0.05 * np.clip(temperature / 50.0, 0, 1)
            + 0.04 * np.clip(wind_speed / 20.0, 0, 1)
            + 0.03 * np.clip((wind_alignment + 1) / 2, 0, 1)
            - 0.18 * humidity
            - 0.08 * np.clip(rainfall / 50.0, 0, 1)
            + 0.03 * np.clip(slope / 45.0, 0, 1)
        )
        probability = np.clip(probability, 0.0, 1.0)
        self.last_inference_latency_ms = (perf_counter() - started) * 1000.0
        return probability

    def get_feature_importance(self) -> dict[str, float]:
        if self.model is None or not hasattr(self.model, "feature_importances_"):
            return {}
        names = self.feature_names
        if not names:
            names = [f"feature_{index}" for index in range(
                len(self.model.feature_importances_)
            )]
        return {
            name: float(value)
            for name, value in zip(names, self.model.feature_importances_)
        }
