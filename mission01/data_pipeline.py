"""Unified 64x64 (100m resolution) preprocessing & integration pipeline for Mission 01."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

from integration.contracts import EnvironmentBundle, GridSpec, ProvenanceInfo
from integration.data_adapter import DataAdapter

MISSION01_GRID_SIZE = 64
MISSION01_CELL_SIZE_M = 100.0
MISSION01_DT_SECONDS = 600.0  # 10 minutes


@dataclass
class Mission01Environment:
    """Validated 64x64x100m environmental bundle with preprocessing audit log."""

    bundle: EnvironmentBundle
    preprocessing_log: list[str] = field(default_factory=list)
    outliers_flagged: dict[str, int] = field(default_factory=dict)
    source_window_origin: tuple[int, int] = (0, 0)

    def validate(self) -> None:
        self.bundle.validate()
        if self.bundle.grid.shape != (MISSION01_GRID_SIZE, MISSION01_GRID_SIZE):
            raise ValueError(
                f"Mission 01 requires 64x64 grid, got {self.bundle.grid.shape}"
            )
        if not np.isclose(self.bundle.grid.resolution_m, MISSION01_CELL_SIZE_M):
            raise ValueError(
                f"Mission 01 requires 100m resolution, got {self.bundle.grid.resolution_m}m"
            )


def _flag_and_winsorize_outliers(
    arr: np.ndarray,
    *,
    low: float,
    high: float,
    name: str,
    log: list[str],
    outlier_counts: dict[str, int],
) -> np.ndarray:
    out = arr.astype(np.float32).copy()
    mask = (out < low) | (out > high)
    count = int(np.count_nonzero(mask))
    outlier_counts[name] = count
    if count > 0:
        out = np.clip(out, low, high)
        log.append(f"Clamped {count} physical outlier(s) in {name} to [{low}, {high}].")
    return out


def build_mission01_environment(
    data_dir: str | Path = "output",
    *,
    scenario_id: str = "mission01-nilgiris-64x64",
    wind_direction_ccw_east_toward: float = 45.0,
    window_origin: Optional[tuple[int, int]] = None,
) -> Mission01Environment:
    """Load Member 1 exports and slice an exact aligned 64x64x100m grid.

    Preserves CRS (EPSG:32643), resolution (100m), provenance, validity masks,
    and physical units without resampling or fabricating observations.
    """
    raw_bundle = DataAdapter().load(
        data_dir,
        scenario_id=scenario_id,
        wind_direction_ccw_east_toward=wind_direction_ccw_east_toward,
    )
    rows, cols = raw_bundle.grid.shape
    if rows < MISSION01_GRID_SIZE or cols < MISSION01_GRID_SIZE:
        raise ValueError(
            f"Source grid {raw_bundle.grid.shape} is smaller than required 64x64"
        )
    if not np.isclose(raw_bundle.grid.resolution_m, MISSION01_CELL_SIZE_M):
        raise ValueError(
            f"Source resolution {raw_bundle.grid.resolution_m}m != required 100m"
        )

    r0, c0 = (
        window_origin
        if window_origin is not None
        else ((rows - MISSION01_GRID_SIZE) // 2, (cols - MISSION01_GRID_SIZE) // 2)
    )
    if r0 < 0 or c0 < 0 or r0 + MISSION01_GRID_SIZE > rows or c0 + MISSION01_GRID_SIZE > cols:
        raise ValueError(f"window_origin {(r0, c0)} exceeds source grid {raw_bundle.grid.shape}")
    r1, c1 = r0 + MISSION01_GRID_SIZE, c0 + MISSION01_GRID_SIZE

    log: list[str] = [
        f"Loaded Member 1 export ({rows}x{cols}, {raw_bundle.grid.resolution_m}m, {raw_bundle.grid.crs}).",
        f"Extracted exact 64x64 sub-grid at origin=({r0}, {c0}) without resampling.",
    ]
    outliers: dict[str, int] = {}

    temp = _flag_and_winsorize_outliers(
        raw_bundle.temperature_c[r0:r1, c0:c1],
        low=-20.0,
        high=60.0,
        name="temperature_c",
        log=log,
        outlier_counts=outliers,
    )
    rh = _flag_and_winsorize_outliers(
        raw_bundle.humidity_pct[r0:r1, c0:c1],
        low=0.0,
        high=100.0,
        name="humidity_pct",
        log=log,
        outlier_counts=outliers,
    )
    wspd = _flag_and_winsorize_outliers(
        raw_bundle.wind_speed_m_s[r0:r1, c0:c1],
        low=0.0,
        high=60.0,
        name="wind_speed_m_s",
        log=log,
        outlier_counts=outliers,
    )

    validity = raw_bundle.validity_mask[r0:r1, c0:c1].copy()
    invalid_cells = int(np.count_nonzero(~validity))
    if invalid_cells > 0:
        log.append(
            f"Preserved validity_mask: {invalid_cells}/4096 cell(s) flagged as imputed/invalid."
        )

    cropped_grid: GridSpec = raw_bundle.grid.crop(
        r0, c0, MISSION01_GRID_SIZE, MISSION01_GRID_SIZE
    )
    provenance = ProvenanceInfo(
        scenario_id=scenario_id,
        source=raw_bundle.provenance.source,
        synthetic=raw_bundle.provenance.synthetic,
        timestamp_utc=raw_bundle.provenance.timestamp_utc,
        age_hours=raw_bundle.provenance.age_hours,
        outdated=raw_bundle.provenance.outdated,
        warnings=list(raw_bundle.provenance.warnings),
        assumptions=list(raw_bundle.provenance.assumptions) + log,
    )

    bundle = EnvironmentBundle(
        grid=cropped_grid,
        provenance=provenance,
        elevation_m=raw_bundle.elevation_m[r0:r1, c0:c1].copy(),
        slope_deg=raw_bundle.slope_deg[r0:r1, c0:c1].copy(),
        aspect_deg=raw_bundle.aspect_deg[r0:r1, c0:c1].copy(),
        veg_code_m1=raw_bundle.veg_code_m1[r0:r1, c0:c1].copy(),
        fuel_type_m2=raw_bundle.fuel_type_m2[r0:r1, c0:c1].copy(),
        is_burnable=raw_bundle.is_burnable[r0:r1, c0:c1].copy(),
        fuel_load_kg_m2=raw_bundle.fuel_load_kg_m2[r0:r1, c0:c1].copy(),
        fuel_density_norm=raw_bundle.fuel_density_norm[r0:r1, c0:c1].copy(),
        fuel_moisture=raw_bundle.fuel_moisture[r0:r1, c0:c1].copy(),
        temperature_c=temp,
        humidity_pct=rh,
        wind_speed_m_s=wspd,
        wind_direction_ccw_east_toward=raw_bundle.wind_direction_ccw_east_toward[r0:r1, c0:c1].copy(),
        wind_direction_source=raw_bundle.wind_direction_source,
        validity_mask=validity,
        confidence_grid=raw_bundle.confidence_grid[r0:r1, c0:c1].copy(),
        historical_fire=(
            raw_bundle.historical_fire[r0:r1, c0:c1].copy()
            if raw_bundle.historical_fire is not None
            else None
        ),
    )
    env = Mission01Environment(
        bundle=bundle,
        preprocessing_log=log,
        outliers_flagged=outliers,
        source_window_origin=(r0, c0),
    )
    env.validate()
    return env
