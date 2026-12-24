from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np


class FirePriorityAnalyzer:
    """Convert AI and physics outputs into zone-level response priorities."""

    def __init__(
        self,
        risk_weight: float = 0.45,
        intensity_weight: float = 0.20,
        velocity_weight: float = 0.15,
        expansion_weight: float = 0.10,
        threat_weight: float = 0.10,
    ) -> None:
        weights = (
            risk_weight,
            intensity_weight,
            velocity_weight,
            expansion_weight,
            threat_weight,
        )
        if any(not np.isfinite(value) or value < 0 for value in weights):
            raise ValueError("priority weights must be finite and non-negative")
        if not np.isclose(sum(weights), 1.0):
            raise ValueError("priority weights must sum to 1.0")
        self.weights = {
            "risk": risk_weight,
            "intensity": intensity_weight,
            "velocity": velocity_weight,
            "expansion": expansion_weight,
            "threat": threat_weight,
        }

    @staticmethod
    def _finite(value: object, name: str, minimum: float = 0.0) -> float:
        if isinstance(value, bool):
            raise ValueError(f"{name} must be numeric")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be numeric") from exc
        if not np.isfinite(number) or number < minimum:
            raise ValueError(f"{name} must be finite and at least {minimum}")
        return number

    def analyze(
        self,
        prediction: Mapping[str, object],
        fire_grid: object | None = None,
        intensity_grid: object | None = None,
        velocity_grid: object | None = None,
        risk_coordinates: Iterable[Mapping[str, object]] | None = None,
    ) -> list[dict[str, object]]:
        if not isinstance(prediction, Mapping):
            raise ValueError("prediction must be a mapping")
        risk = self._finite(prediction.get("current_risk_score", 0), "risk")
        risk = min(risk, 100.0)
        spread = self._finite(
            prediction.get("predicted_spread_probability", 0),
            "predicted_spread_probability",
        )
        spread = min(spread, 1.0)
        threatened = (
            list(prediction.get("threatened_settlements", []))
            + list(prediction.get("threatened_infrastructure", []))
        )

        coordinates = (
            list(risk_coordinates)
            if risk_coordinates is not None
            else list(prediction.get("high_risk_coordinates", []))
        )
        if not coordinates:
            if threatened:
                coordinates = [{"row": 0, "col": 0, "spread_probability": spread}]
            else:
                coordinates = [{"row": 0, "col": 0, "spread_probability": spread * 0.5}]

        zones: dict[tuple[int, int], dict[str, object]] = {}
        intensity_map = (
            np.asarray(intensity_grid, dtype=np.float64)
            if intensity_grid is not None
            else None
        )
        velocity_map = (
            np.asarray(velocity_grid, dtype=np.float64)
            if velocity_grid is not None
            else None
        )
        for coordinate in coordinates:
            if not isinstance(coordinate, Mapping):
                raise ValueError("risk coordinate must be a mapping")
            row = coordinate.get("row")
            col = coordinate.get("col")
            if (
                isinstance(row, bool)
                or isinstance(col, bool)
                or not isinstance(row, (int, np.integer))
                or not isinstance(col, (int, np.integer))
            ):
                raise ValueError("zone row and col must be integers")
            row, col = int(row), int(col)
            probability = self._finite(
                coordinate.get("spread_probability", spread),
                "zone spread_probability",
            )
            probability = min(probability, 1.0)
            intensity = (
                float(intensity_map[row, col])
                if intensity_map is not None
                and 0 <= row < intensity_map.shape[0]
                and 0 <= col < intensity_map.shape[1]
                else probability
            )
            velocity = (
                float(velocity_map[row, col])
                if velocity_map is not None
                and 0 <= row < velocity_map.shape[0]
                and 0 <= col < velocity_map.shape[1]
                else spread
            )
            intensity = float(np.clip(intensity, 0.0, 1.0))
            velocity = float(np.clip(velocity, 0.0, 1.0))
            threat_score = min(
                1.0,
                sum(
                    1
                    for threat in threatened
                    if isinstance(threat, Mapping)
                    and isinstance(threat.get("row"), (int, np.integer))
                    and isinstance(threat.get("col"), (int, np.integer))
                    and abs(int(threat["row"]) - row) <= 3
                    and abs(int(threat["col"]) - col) <= 3
                )
                / max(len(threatened), 1),
            )
            zone_id = f"zone_{row}_{col}"
            score = 100 * (
                self.weights["risk"] * (risk / 100)
                + self.weights["intensity"] * intensity
                + self.weights["velocity"] * velocity
                + self.weights["expansion"] * probability
                + self.weights["threat"] * threat_score
            )
            zones[(row, col)] = {
                "zone_id": zone_id,
                "row": row,
                "col": col,
                "risk_score": float(np.clip(risk, 0, 100)),
                "spread_probability": probability,
                "intensity": intensity,
                "velocity": velocity,
                "threat_score": threat_score,
                "response_priority": float(np.clip(score, 0, 100)),
                "explanation": (
                    f"Risk={risk:.1f}/100, spread={probability:.2f}, "
                    f"intensity={intensity:.2f}, velocity={velocity:.2f}, "
                    f"nearby_threats={len(threatened)}"
                ),
            }
        return sorted(
            zones.values(),
            key=lambda zone: (
                -float(zone["response_priority"]),
                int(zone["row"]),
                int(zone["col"]),
            ),
        )
