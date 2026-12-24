from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .config import RiskModelConfig


NUMERIC_FIELDS = tuple(
    name for name in RiskModelConfig().ranges if name != "elevation_m"
)


@dataclass(frozen=True)
class FeatureEngineeringResult:
    features: pd.DataFrame
    quality: pd.DataFrame


def _normalized(series: pd.Series, bounds: tuple[float, float], fallback: float) -> tuple[pd.Series, pd.Series]:
    values = pd.to_numeric(series, errors="coerce")
    missing = values.isna()
    lo, hi = bounds
    normalized = ((values - lo) / (hi - lo)).clip(0.0, 1.0).fillna(fallback)
    return normalized.astype(float), missing


def engineer_features(grid: pd.DataFrame, config: RiskModelConfig) -> FeatureEngineeringResult:
    required = {
        "grid_row", "grid_col", "latitude", "longitude", "vegetation_type",
        "fire_state", *config.ranges.keys(),
    }
    missing = sorted(required - set(grid.columns))
    if missing:
        raise ValueError(f"environment grid missing required columns: {missing}")
    if grid.empty:
        raise ValueError("environment grid must contain at least one cell")
    result = grid.copy()
    feature = pd.DataFrame(index=result.index)
    quality = pd.DataFrame(index=result.index)
    quality["missing_field_count"] = 0
    quality["clipped_value_count"] = 0
    for field, bounds in config.ranges.items():
        raw = pd.to_numeric(result[field], errors="coerce")
        below_or_above = raw.notna() & ((raw < bounds[0]) | (raw > bounds[1]))
        normalized, missing_mask = _normalized(raw, bounds, config.missing_numeric_fallback)
        feature[field] = normalized
        quality[f"missing_{field}"] = missing_mask
        quality["missing_field_count"] += missing_mask.astype(int)
        quality["clipped_value_count"] += below_or_above.astype(int)
    # Higher humidity and rainfall reduce the relative danger contribution.
    feature["humidity_dryness"] = 1.0 - feature["relative_humidity_pct"]
    feature["rainfall_dryness"] = 1.0 - feature["rainfall_24h_mm"]
    vegetation = result["vegetation_type"].fillna("unknown").astype(str).str.lower()
    vegetation_score = vegetation.map(config.vegetation_factors).fillna(config.vegetation_factors["unknown"])
    feature["vegetation"] = vegetation_score.clip(0.0, 1.0)
    quality["missing_vegetation_type"] = result["vegetation_type"].isna() | vegetation.eq("nan")
    quality["missing_field_count"] += quality["missing_vegetation_type"].astype(int)
    # Slope is the dominant terrain proxy; elevation is retained as a smaller,
    # explicitly configurable contextual component, not asserted causal science.
    feature["terrain"] = (0.8 * feature["slope_deg"] + 0.2 * feature["elevation_m"]).clip(0.0, 1.0)
    feature["fuel_load"] = (feature["fuel_load_kg_m2"] * (0.5 + 0.5 * feature["vegetation"])).clip(0.0, 1.0)
    feature["interaction"] = (
        feature["wind_speed_m_s"]
        * (0.5 + 0.5 * feature["humidity_dryness"])
        * (0.5 + 0.5 * feature["drought_index_0_100"])
        * (0.5 + 0.5 * feature["fuel_load"])
    ).clip(0.0, 1.0)
    quality["data_quality"] = np.where(
        quality["missing_field_count"].eq(0) & quality["clipped_value_count"].eq(0),
        "complete_in_configured_ranges", "imputed_or_clipped",
    )
    return FeatureEngineeringResult(features=feature, quality=quality)
