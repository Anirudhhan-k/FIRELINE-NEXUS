"""Member 1 (Data Engineering) -> Shared EnvironmentBundle adapter.

Reads real exported arrays and provenance JSON from Member 1's output
directory (default ``output/``), validates CRS, resolution, dimensions,
units, dtypes, and missing/invalid flags, and converts semantics to the
shared integration contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np

from core.terrain import TerrainEngine

from .contracts import (
    DEFAULT_WIND_DIRECTION_NOTE,
    MEMBER1_VEG_TO_MEMBER2_FUEL,
    MEMBER2_FUEL_TYPE_DEFAULT_MOISTURE,
    MEMBER2_FUEL_TYPE_TO_LOAD_KG_M2,
    EnvironmentBundle,
    GridSpec,
    ProvenanceInfo,
    kmh_to_ms,
)


class DataAdapter:
    """Validate and adapt Member 1 Data Engineering exports."""

    REQUIRED_FILES = (
        "metadata.json",
        "weather.json",
        "terrain.npy",
        "fuel.npy",
        "weather.npy",
        "validity_mask.npy",
        "confidence_grid.npy",
    )

    def load(
        self,
        data_dir: Union[str, Path] = "output",
        *,
        scenario_id: str = "member1_export",
        wind_direction_ccw_east_toward: Optional[float] = None,
        require_fresh: bool = False,
        require_all_valid: bool = False,
        fuel_moisture_override: Optional[np.ndarray] = None,
    ) -> EnvironmentBundle:
        """Load and validate Member 1 exported environmental arrays.

        Parameters
        ----------
        data_dir:
            Directory containing Member 1's exported ``metadata.json``,
            ``weather.json``, ``terrain.npy``, ``fuel.npy``, ``weather.npy``,
            ``validity_mask.npy``, and ``confidence_grid.npy``.
        scenario_id:
            Identifier shared across Members 1, 2, and 3 for this run.
        wind_direction_ccw_east_toward:
            Optional explicit wind direction in Member 2's convention
            (degrees CCW from East, direction wind blows TOWARD). Required
            for operational runs because Member 1 omits wind direction.
        require_fresh:
            If True, raise ``ValueError`` when metadata marks data outdated.
        require_all_valid:
            If True, raise ``ValueError`` when any cell has ``validity_mask == 0``.
        fuel_moisture_override:
            Optional 2D array (0-1) when a separate fuel-moisture layer is available.
        """
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(f"Member 1 data directory not found: {root}")
        missing_files = [name for name in self.REQUIRED_FILES if not (root / name).exists()]
        if missing_files:
            raise FileNotFoundError(
                f"Member 1 data directory '{root}' missing required file(s): {missing_files}"
            )

        with (root / "metadata.json").open("r", encoding="utf-8") as fh:
            meta = json.load(fh)
        with (root / "weather.json").open("r", encoding="utf-8") as fh:
            weather_meta = json.load(fh)

        grid_meta = meta.get("grid")
        if not isinstance(grid_meta, Mapping):
            raise ValueError("Member 1 metadata.json missing 'grid' section")

        rows = int(grid_meta["height"])
        cols = int(grid_meta["width"])
        resolution_m = float(grid_meta["resolution_m"])
        crs = str(grid_meta["crs"])
        bounds = tuple(float(v) for v in grid_meta["bounds"])
        affine = tuple(float(v) for v in grid_meta["affine_transform"])
        grid = GridSpec(
            rows=rows,
            cols=cols,
            resolution_m=resolution_m,
            crs=crs,
            bounds=bounds,  # type: ignore[arg-type]
            affine_transform=affine,  # type: ignore[arg-type]
        )
        grid.validate()

        # Verify weather.json units & channel order explicitly.
        channels = weather_meta.get("channels", [])
        expected_channels = [
            ("temperature", "degree_C"),
            ("humidity", "percent"),
            ("wind_speed", "km/h"),
        ]
        if len(channels) != 3:
            raise ValueError(f"Member 1 weather.json must declare 3 channels, got {len(channels)}")
        for idx, (exp_name, exp_unit) in enumerate(expected_channels):
            ch = channels[idx]
            if ch.get("name") != exp_name or ch.get("units") != exp_unit:
                raise ValueError(
                    f"Member 1 weather.json channel {idx} mismatch: expected "
                    f"({exp_name}, {exp_unit}), got ({ch.get('name')}, {ch.get('units')})"
                )

        # Load raw NumPy arrays.
        terrain = np.load(root / "terrain.npy")
        fuel_m1 = np.load(root / "fuel.npy")
        weather = np.load(root / "weather.npy")
        validity_raw = np.load(root / "validity_mask.npy")
        confidence = np.load(root / "confidence_grid.npy")

        hist_path = root / "historical_fire.npy"
        historical_fire = np.load(hist_path) if hist_path.exists() else None

        # Strict shape & finite checks before conversion.
        if terrain.shape != (rows, cols):
            raise ValueError(f"terrain.npy shape {terrain.shape} != grid {(rows, cols)}")
        if fuel_m1.shape != (rows, cols):
            raise ValueError(f"fuel.npy shape {fuel_m1.shape} != grid {(rows, cols)}")
        if weather.shape != (3, rows, cols):
            raise ValueError(f"weather.npy shape {weather.shape} != expected {(3, rows, cols)}")
        if validity_raw.shape != (rows, cols):
            raise ValueError(f"validity_mask.npy shape {validity_raw.shape} != grid {(rows, cols)}")
        if confidence.shape != (rows, cols):
            raise ValueError(f"confidence_grid.npy shape {confidence.shape} != grid {(rows, cols)}")
        if not np.isfinite(terrain).all():
            raise ValueError("terrain.npy contains NaN or infinite values")
        if not np.isfinite(weather).all():
            raise ValueError("weather.npy contains NaN or infinite values")
        if not np.isfinite(confidence).all():
            raise ValueError("confidence_grid.npy contains NaN or infinite values")

        if fuel_m1.dtype.kind not in ("u", "i"):
            raise ValueError(f"fuel.npy must be integer codes, got dtype {fuel_m1.dtype}")
        if np.any(fuel_m1 < 0) or np.any(fuel_m1 > 4):
            raise ValueError("fuel.npy contains vegetation codes outside [0, 4]")

        validity_mask = validity_raw.astype(bool)
        invalid_count = int(np.count_nonzero(~validity_mask))
        if require_all_valid and invalid_count > 0:
            raise ValueError(f"Member 1 validity_mask flags {invalid_count} invalid cell(s)")

        # Remap Member 1 vegetation codes -> Member 2 fuel codes explicitly.
        veg_code_m1 = fuel_m1.astype(np.uint8)
        fuel_type_m2 = np.zeros((rows, cols), dtype=np.uint8)
        for m1_code, m2_code in MEMBER1_VEG_TO_MEMBER2_FUEL.items():
            fuel_type_m2[veg_code_m1 == m1_code] = m2_code
        is_burnable = fuel_type_m2 != 0

        # Derive Member 2 fuel loads (kg/m^2) & normalized 0-1 density for Member 3.
        fuel_load = np.zeros((rows, cols), dtype=np.float32)
        for m2_code, load in MEMBER2_FUEL_TYPE_TO_LOAD_KG_M2.items():
            fuel_load[fuel_type_m2 == m2_code] = load
        max_load = max(MEMBER2_FUEL_TYPE_TO_LOAD_KG_M2.values())
        fuel_density_norm = np.clip(fuel_load / max_load, 0.0, 1.0).astype(np.float32)

        # Fuel moisture: separate physical state from atmospheric RH.
        warnings: list[str] = []
        assumptions: list[str] = [
            "Remapped Member 1 vegetation codes (0=sparse, 4=water) to Member 2 fuel codes (0=Non-fuel, 4=Sparse).",
            "Converted Member 1 weather.npy wind speed from km/h to m/s (divided by 3.6).",
        ]
        if fuel_moisture_override is not None:
            moisture = np.asarray(fuel_moisture_override, dtype=np.float32)
            if moisture.shape != (rows, cols):
                raise ValueError(
                    f"fuel_moisture_override shape {moisture.shape} != {(rows, cols)}"
                )
            moisture = moisture.copy()
            moisture[~is_burnable] = 0.0
        else:
            moisture = np.zeros((rows, cols), dtype=np.float32)
            for m2_code, m_val in MEMBER2_FUEL_TYPE_DEFAULT_MOISTURE.items():
                moisture[fuel_type_m2 == m2_code] = m_val
            # Subtle RH adjustment so dry cells reflect Member 1 atmospheric conditions.
            rh_frac = np.clip(weather[1].astype(np.float32) / 100.0, 0.0, 1.0)
            moisture[is_burnable] = np.clip(
                0.5 * moisture[is_burnable] + 0.5 * (0.08 + 0.55 * rh_frac[is_burnable]),
                0.02,
                0.95,
            )
            assumptions.append(
                "Member 1 does not export fuel moisture; initialized from fuel-class baseline blended with atmospheric RH (prototype approximation)."
            )

        # Terrain derivatives via Member 2's TerrainEngine (single source of truth).
        elevation_m = terrain.astype(np.float32)
        te = TerrainEngine(elevation_m, cell_size=resolution_m)
        te.calculate_gradient()
        slope_deg = te.calculate_slope().astype(np.float32)
        aspect_deg = te.calculate_aspect().astype(np.float32)

        # Weather arrays with strict unit normalization.
        temperature_c = weather[0].astype(np.float32)
        humidity_pct = weather[1].astype(np.float32)
        wind_speed_m_s = np.asarray(kmh_to_ms(weather[2]), dtype=np.float32)

        # Wind direction provenance.
        if wind_direction_ccw_east_toward is not None:
            if not np.isfinite(wind_direction_ccw_east_toward):
                raise ValueError("wind_direction_ccw_east_toward must be finite")
            dir_val = float(np.mod(wind_direction_ccw_east_toward, 360.0))
            wind_direction_arr = np.full((rows, cols), dir_val, dtype=np.float32)
            wind_dir_source = "entered_scenario"
            assumptions.append(
                f"Wind direction supplied explicitly by scenario ({dir_val:.1f} deg CCW from East, toward); {DEFAULT_WIND_DIRECTION_NOTE}"
            )
        else:
            wind_direction_arr = np.full((rows, cols), 0.0, dtype=np.float32)
            wind_dir_source = "missing_default"
            warnings.append(
                "Missing wind direction in Member 1 export; defaulted to 0.0 deg (East, toward). Supply explicitly for scenario runs."
            )

        # Freshness & validity warnings.
        freshness = meta.get("freshness", {})
        age_hours = float(freshness["age_hours"]) if "age_hours" in freshness else None
        outdated = bool(freshness.get("outdated", False))
        if outdated:
            warnings.append(
                f"Member 1 data is marked outdated (age_hours={age_hours})."
            )
            if require_fresh:
                raise ValueError(f"Member 1 data is outdated (age_hours={age_hours})")
        if invalid_count > 0:
            warnings.append(
                f"Member 1 validity_mask flags {invalid_count}/{rows * cols} imputed/invalid cell(s)."
            )

        provenance = ProvenanceInfo(
            scenario_id=scenario_id,
            source=str(meta.get("source", "unknown")),
            synthetic=bool(meta.get("synthetic", True)),
            timestamp_utc=str(meta.get("source_timestamp_utc", "unknown")),
            age_hours=age_hours,
            outdated=outdated,
            warnings=warnings,
            assumptions=assumptions,
        )

        bundle = EnvironmentBundle(
            grid=grid,
            provenance=provenance,
            elevation_m=elevation_m,
            slope_deg=slope_deg,
            aspect_deg=aspect_deg,
            veg_code_m1=veg_code_m1,
            fuel_type_m2=fuel_type_m2,
            is_burnable=is_burnable,
            fuel_load_kg_m2=fuel_load,
            fuel_density_norm=fuel_density_norm,
            fuel_moisture=moisture,
            temperature_c=temperature_c,
            humidity_pct=humidity_pct,
            wind_speed_m_s=wind_speed_m_s,
            wind_direction_ccw_east_toward=wind_direction_arr,
            wind_direction_source=wind_dir_source,
            validity_mask=validity_mask,
            confidence_grid=confidence.astype(np.float32),
            historical_fire=historical_fire.astype(np.uint8) if historical_fire is not None else None,
        )
        bundle.validate()
        return bundle


def load_member1_environment(
    data_dir: Union[str, Path] = "output",
    *,
    scenario_id: str = "member1_export",
    wind_direction_ccw_east_toward: Optional[float] = None,
) -> EnvironmentBundle:
    """Convenience helper wrapping ``DataAdapter().load(...)``."""
    return DataAdapter().load(
        data_dir=data_dir,
        scenario_id=scenario_id,
        wind_direction_ccw_east_toward=wind_direction_ccw_east_toward,
    )
