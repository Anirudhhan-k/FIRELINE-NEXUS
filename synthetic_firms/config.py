"""Configuration & deterministic scenario specs for Synthetic Multi-Source Satellite Generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from firms.geography import NILGIRIS_BOUNDS

SYNTHETIC_GRID_SIZE = 64
SYNTHETIC_CELL_SIZE_M = 100.0
SYNTHETIC_DT_SECONDS = 600.0  # 10 minutes
VIIRS_FOOTPRINT_M = 375.0
MODIS_FOOTPRINT_M = 1000.0
DATASET_VERSION = "14.1.0-synthetic"
PROVENANCE_LABEL = "SYNTHETIC DATA — NOT LIVE NASA OBSERVATIONS"


@dataclass(frozen=True)
class SyntheticSourceSpec:
    source_id: str
    satellite: str
    instrument: str
    footprint_m: float
    overpass_interval_steps: int
    base_detection_prob: float
    false_positive_rate: float
    mean_delay_steps: float
    duplicate_rate: float
    version_tag: str = "2.0SYN"


DEFAULT_SYNTHETIC_SOURCES: tuple[SyntheticSourceSpec, ...] = (
    SyntheticSourceSpec("SYN_VIIRS_SNPP", "Suomi-NPP (SYN)", "VIIRS", 375.0, 1, 0.88, 0.02, 0.5, 0.04),
    SyntheticSourceSpec("SYN_VIIRS_NOAA20", "NOAA-20 (SYN)", "VIIRS", 375.0, 1, 0.86, 0.02, 0.7, 0.05),
    SyntheticSourceSpec("SYN_VIIRS_NOAA21", "NOAA-21 (SYN)", "VIIRS", 375.0, 2, 0.84, 0.03, 0.9, 0.03),
    SyntheticSourceSpec("SYN_MODIS", "Terra/Aqua (SYN)", "MODIS", 1000.0, 2, 0.72, 0.04, 1.2, 0.03),
)


@dataclass(frozen=True)
class SyntheticScenarioSpec:
    scenario_id: str
    role: str  # "calibration" | "blind_evaluation" | "adversarial_evaluation"
    seed: int
    steps: int
    ignition_points: tuple[tuple[int, int], ...]
    wind_speed_m_s: float
    wind_direction_deg: float
    wind_shift_step: int | None
    wind_shift_deg: float | None
    temperature_c: float
    humidity_pct: float
    outage_windows: dict[str, tuple[int, int]] = field(default_factory=dict)
    degradation_factor: float = 1.0  # >1 increases noise, delays, and false positives
    description: str = ""


SCENARIO_SPECS: dict[str, SyntheticScenarioSpec] = {
    "CAL01": SyntheticScenarioSpec(
        scenario_id="CAL01",
        role="calibration",
        seed=4201,
        steps=12,
        ignition_points=((30, 30), (31, 30), (30, 31)),
        wind_speed_m_s=7.5,
        wind_direction_deg=45.0,
        wind_shift_step=None,
        wind_shift_deg=None,
        temperature_c=33.0,
        humidity_pct=28.0,
        outage_windows={"SYN_VIIRS_NOAA21": (4, 6)},
        degradation_factor=1.0,
        description="Development & calibration scenario with multi-source observations, mild outages, and full ground truth.",
    ),
    "BLIND01": SyntheticScenarioSpec(
        scenario_id="BLIND01",
        role="blind_evaluation",
        seed=7101,
        steps=12,
        ignition_points=((20, 42), (21, 42), (44, 22)),
        wind_speed_m_s=9.5,
        wind_direction_deg=120.0,
        wind_shift_step=6,
        wind_shift_deg=165.0,
        temperature_c=36.0,
        humidity_pct=22.0,
        outage_windows={"SYN_VIIRS_SNPP": (3, 5), "SYN_MODIS": (7, 9)},
        degradation_factor=1.25,
        description="Independent blind evaluation scenario with multi-ignition spread and evaluator-only ground truth.",
    ),
    "BLIND02": SyntheticScenarioSpec(
        scenario_id="BLIND02",
        role="adversarial_evaluation",
        seed=9202,
        steps=12,
        ignition_points=((24, 24), (25, 25), (38, 36), (39, 36)),
        wind_speed_m_s=12.5,
        wind_direction_deg=25.0,
        wind_shift_step=4,
        wind_shift_deg=210.0,
        temperature_c=39.0,
        humidity_pct=16.0,
        outage_windows={"SYN_VIIRS_SNPP": (2, 5), "SYN_VIIRS_NOAA20": (6, 9), "SYN_MODIS": (3, 7)},
        degradation_factor=2.0,
        description="Adversarial blind scenario with rapid wind reversal, severe multi-sensor outages, conflicts, and false positives.",
    ),
}


def nilgiris_grid_geo_metadata() -> dict[str, Any]:
    return {
        "region": "Nilgiris District Reference",
        "bounds_wgs84": dict(NILGIRIS_BOUNDS),
        "crs": "EPSG:32643",
        "grid_shape": [SYNTHETIC_GRID_SIZE, SYNTHETIC_GRID_SIZE],
        "cell_resolution_m": SYNTHETIC_CELL_SIZE_M,
        "area_km2": round((SYNTHETIC_GRID_SIZE * SYNTHETIC_CELL_SIZE_M) ** 2 / 1e6, 2),
        "dt_seconds": SYNTHETIC_DT_SECONDS,
        "provenance": PROVENANCE_LABEL,
    }
