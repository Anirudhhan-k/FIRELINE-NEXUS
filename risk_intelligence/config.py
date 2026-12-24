from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


DEFAULT_WEIGHTS = {
    "temperature": 0.12,
    "humidity": 0.14,
    "wind": 0.10,
    "fuel_load": 0.14,
    "drought": 0.14,
    "rainfall": 0.10,
    "terrain": 0.08,
    "vegetation": 0.08,
    "interaction": 0.10,
}

DEFAULT_RANGES = {
    "air_temperature_c": (-10.0, 50.0),
    "relative_humidity_pct": (0.0, 100.0),
    "wind_speed_m_s": (0.0, 30.0),
    "rainfall_24h_mm": (0.0, 100.0),
    "drought_index_0_100": (0.0, 100.0),
    "elevation_m": (0.0, 3000.0),
    "slope_deg": (0.0, 60.0),
    "fuel_load_kg_m2": (0.0, 5.0),
}


@dataclass(frozen=True)
class RiskModelConfig:
    """Configurable experimental coefficients and classification thresholds.

    These are transparent engineering defaults, not scientifically calibrated
    ignition probabilities. A deployment must replace them after independent
    validation against observations.
    """

    weights: Mapping[str, float] = field(default_factory=lambda: dict(DEFAULT_WEIGHTS))
    ranges: Mapping[str, tuple[float, float]] = field(default_factory=lambda: dict(DEFAULT_RANGES))
    thresholds: Mapping[str, float] = field(default_factory=lambda: {
        "Very Low": 20.0, "Low": 40.0, "Moderate": 60.0, "High": 80.0,
    })
    vegetation_factors: Mapping[str, float] = field(default_factory=lambda: {
        "shola_forest": 0.45,
        "moist_deciduous": 0.65,
        "montane_grassland": 0.80,
        "scrub": 1.00,
        "plantation": 0.90,
        "sparse_ridge": 0.55,
        "unknown": 0.50,
    })
    satellite_tolerance_km: float = 2.0
    satellite_freshness_hours: float = 72.0
    missing_numeric_fallback: float = 0.5

    def __post_init__(self) -> None:
        if set(self.weights) != set(DEFAULT_WEIGHTS):
            raise ValueError(f"weights must contain exactly {sorted(DEFAULT_WEIGHTS)}")
        if any(value < 0 for value in self.weights.values()) or abs(sum(self.weights.values()) - 1.0) > 1e-9:
            raise ValueError("risk weights must be non-negative and sum to 1")
        if set(self.thresholds) != {"Very Low", "Low", "Moderate", "High"}:
            raise ValueError("thresholds must define Very Low, Low, Moderate, High")
        ordered = [self.thresholds[name] for name in ("Very Low", "Low", "Moderate", "High")]
        if ordered != sorted(ordered) or ordered[0] < 0 or ordered[-1] >= 100:
            raise ValueError("classification thresholds must be ordered in [0, 100)")
        if self.satellite_tolerance_km <= 0 or self.satellite_freshness_hours < 0:
            raise ValueError("satellite tolerance must be positive and freshness non-negative")
        if not 0 <= self.missing_numeric_fallback <= 1:
            raise ValueError("missing numeric fallback must be in [0, 1]")
        for name, bounds in self.ranges.items():
            if len(bounds) != 2 or bounds[0] >= bounds[1]:
                raise ValueError(f"invalid normalization range for {name}")

    def classify(self, score: float) -> str:
        if score < self.thresholds["Very Low"]:
            return "Very Low"
        if score < self.thresholds["Low"]:
            return "Low"
        if score < self.thresholds["Moderate"]:
            return "Moderate"
        if score < self.thresholds["High"]:
            return "High"
        return "Critical"
