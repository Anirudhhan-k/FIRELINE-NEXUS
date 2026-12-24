from __future__ import annotations

import numpy as np


class RiskClassifier:
    """Normalize and classify synthetic wildfire risk."""

    def __init__(
        self,
        thresholds: tuple[float, float, float, float] = (20, 40, 60, 80),
    ) -> None:
        if len(thresholds) != 4:
            raise ValueError("risk thresholds must contain four values")
        thresholds_array = np.asarray(thresholds, dtype=np.float64)
        if (
            np.any(~np.isfinite(thresholds_array))
            or np.any(thresholds_array < 0)
            or np.any(thresholds_array > 100)
            or np.any(thresholds_array[1:] <= thresholds_array[:-1])
        ):
            raise ValueError(
                "risk thresholds must be increasing values between 0 and 100"
            )
        self.thresholds = tuple(float(value) for value in thresholds)

    def classify_score(self, score: float) -> str:
        score = float(score)
        if not np.isfinite(score) or score < 0 or score > 100:
            raise ValueError("risk score must be between 0 and 100")
        low, moderate, high, critical = self.thresholds
        if score < low:
            return "Very Low"
        if score < moderate:
            return "Low"
        if score < high:
            return "Moderate"
        if score < critical:
            return "High"
        return "Critical"

    def calculate_score_with_breakdown(
        self,
        spread_probability: np.ndarray,
        fire_grid: np.ndarray,
        high_risk_mask: np.ndarray,
        threatened_asset_count: int = 0,
        *,
        weather_danger: float | None = None,
        max_intensity: float | None = None,
        population_exposed: int = 0,
    ) -> dict[str, object]:
        """Compute an explainable wildfire risk score (0-100) with component breakdown.

        Weights when environmental context is supplied:
          - Spread hazard (max/p95 predicted probability): 0.30
          - Active fire intensity & scale (log-scaled active cells + peak intensity): 0.25
          - Weather fire-danger index (T, RH, wind, rain proxy): 0.25
          - Asset & population exposure (conservative High floor if threatened): 0.20
        """
        if (
            isinstance(threatened_asset_count, (bool, np.bool_))
            or not isinstance(threatened_asset_count, (int, np.integer))
            or threatened_asset_count < 0
        ):
            raise ValueError("threatened_asset_count must be a non-negative integer")
        probability = np.asarray(
            spread_probability, dtype=np.float64
        ).reshape(-1)
        fire = np.asarray(fire_grid)
        high_risk = np.asarray(high_risk_mask, dtype=bool)
        if probability.size == 0:
            return {
                "score": 0.0,
                "classification": self.classify_score(0.0),
                "components": {},
                "reasoning": ["Empty grid; risk score is 0."],
            }
        if (
            probability.shape != fire.reshape(-1).shape
            or high_risk.shape != fire.shape
        ):
            raise ValueError("probability and fire-grid shapes must match")
        if np.any(~np.isfinite(probability)):
            raise ValueError("spread probabilities must be finite")
        if np.any((probability < 0) | (probability > 1)):
            raise ValueError("spread probabilities must be between 0 and 1")

        active_count = int(np.count_nonzero(fire == 1))
        burning_fraction = float(np.mean(fire == 1))
        predicted_mean = float(np.mean(probability))
        high_fraction = float(np.mean(high_risk))
        max_prob = float(np.max(probability))

        # Avoid grid-dilution: combine mean probability with active-front peak probability.
        positive_probs = probability[probability > 0]
        p95_prob = float(np.percentile(positive_probs, 95)) if positive_probs.size else 0.0
        spread_component = 0.55 * p95_prob + 0.45 * max_prob

        # Log-scaled active fire severity: 1 cell ~ 0.14, 10 cells ~ 0.48, 50+ cells ~ 0.80+
        active_scale = float(np.clip(np.log1p(active_count) / np.log1p(100.0), 0.0, 1.0))
        peak_int = float(np.clip(max_intensity, 0.0, 1.0)) if max_intensity is not None else active_scale
        intensity_component = 0.60 * active_scale + 0.40 * peak_int if active_count > 0 else 0.0

        weather_component = (
            float(np.clip(weather_danger, 0.0, 1.0))
            if weather_danger is not None
            else 0.0
        )

        exposure_component = float(
            np.clip(
                0.35 * min(threatened_asset_count, 3) / 3.0
                + 0.45 * (1.0 if threatened_asset_count > 0 else 0.0)
                + 0.20 * min(population_exposed / 5000.0, 1.0),
                0.0,
                1.0,
            )
        )

        if weather_danger is not None or max_intensity is not None:
            raw_score = 100.0 * (
                0.30 * spread_component
                + 0.25 * intensity_component
                + 0.25 * weather_component
                + 0.20 * exposure_component
            )
            weights_used = {
                "spread_hazard": 0.30,
                "active_fire_intensity": 0.25,
                "weather_danger": 0.25,
                "asset_exposure": 0.20,
            }
        else:
            raw_score = 100.0 * (
                0.45 * predicted_mean
                + 0.35 * burning_fraction
                + 0.20 * high_fraction
            )
            weights_used = {
                "predicted_mean_fraction": 0.45,
                "burning_fraction": 0.35,
                "high_risk_fraction": 0.20,
            }

        floor_applied = False
        score = raw_score
        if threatened_asset_count > 0 and score < self.thresholds[2]:
            score = self.thresholds[2]
            floor_applied = True
        score = float(np.clip(score, 0.0, 100.0))

        reasoning = [
            f"Active burning cells: {active_count} (peak spread prob={max_prob:.2f}, p95={p95_prob:.2f})",
        ]
        if weather_danger is not None:
            reasoning.append(f"Weather fire-danger index: {weather_component:.2f}/1.00")
        if threatened_asset_count > 0:
            reasoning.append(
                f"Asset exposure: {threatened_asset_count} asset(s) threatened"
                + (f", est. population={population_exposed}" if population_exposed > 0 else "")
            )
        if floor_applied:
            reasoning.append(
                f"Conservative High-risk triage floor ({self.thresholds[2]:.0f}) applied due to threatened asset."
            )

        return {
            "score": round(score, 2),
            "classification": self.classify_score(score),
            "raw_score": round(raw_score, 2),
            "high_risk_floor_applied": floor_applied,
            "weights": weights_used,
            "components": {
                "spread_hazard": round(spread_component * 100.0, 2),
                "active_fire_intensity": round(intensity_component * 100.0, 2),
                "weather_danger": round(weather_component * 100.0, 2),
                "asset_exposure": round(exposure_component * 100.0, 2),
            },
            "reasoning": reasoning,
        }

    def calculate_current_score(
        self,
        spread_probability: np.ndarray,
        fire_grid: np.ndarray,
        high_risk_mask: np.ndarray,
        threatened_asset_count: int = 0,
        *,
        weather_danger: float | None = None,
        max_intensity: float | None = None,
        population_exposed: int = 0,
    ) -> float:
        result = self.calculate_score_with_breakdown(
            spread_probability,
            fire_grid,
            high_risk_mask,
            threatened_asset_count=threatened_asset_count,
            weather_danger=weather_danger,
            max_intensity=max_intensity,
            population_exposed=population_exposed,
        )
        return float(result["score"])
