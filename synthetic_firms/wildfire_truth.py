"""Wildfire progression & cell-level ground-truth generator reusing Member 2 physics."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from firms.geography import NILGIRIS_BOUNDS
from integration.fire_adapter import create_member2_controller
from mission01.data_pipeline import build_mission01_environment

from .config import (
    SYNTHETIC_CELL_SIZE_M,
    SYNTHETIC_DT_SECONDS,
    SYNTHETIC_GRID_SIZE,
    SyntheticScenarioSpec,
)

BASE_SIM_TIME_UTC = datetime(2026, 3, 15, 6, 0, 0, tzinfo=timezone.utc)


def grid_cell_lat_lon(row: int, col: int, rows: int = 64, cols: int = 64) -> tuple[float, float]:
    """Deterministic cell-center WGS-84 coordinate within NILGIRIS_BOUNDS."""
    lat_max = NILGIRIS_BOUNDS["north"]
    lat_min = NILGIRIS_BOUNDS["south"]
    lon_min = NILGIRIS_BOUNDS["west"]
    lon_max = NILGIRIS_BOUNDS["east"]
    d_lat = (lat_max - lat_min) / rows
    d_lon = (lon_max - lon_min) / cols
    lat = lat_max - (row + 0.5) * d_lat
    lon = lon_min + (col + 0.5) * d_lon
    return round(float(lat), 6), round(float(lon), 6)


@dataclass
class WildfireSimulationRun:
    spec: SyntheticScenarioSpec
    states_by_step: list[np.ndarray]  # length = steps + 1, each (64, 64) uint8 (0/1/2)
    intensity_by_step: list[np.ndarray]  # each (64, 64) float32
    weather_by_step: list[dict[str, float]]
    fuel_moisture_by_step: list[np.ndarray]
    is_burnable: np.ndarray
    timestamps_utc: list[datetime]
    ground_truth_df: pd.DataFrame


class WildfireGroundTruthGenerator:
    """Execute Member 2 physics on 64x64x100m Nilgiris grid and build evaluator labels."""

    def generate(self, spec: SyntheticScenarioSpec, *, data_dir: str = "output") -> WildfireSimulationRun:
        env = build_mission01_environment(
            data_dir=data_dir,
            scenario_id=spec.scenario_id,
            wind_direction_ccw_east_toward=spec.wind_direction_deg,
        )
        ctrl = create_member2_controller(
            env.bundle,
            random_seed=spec.seed,
            default_burn_duration_s=3600.0,
            spread_rates={0: 0.0, 1: 0.075, 2: 0.055, 3: 0.042, 4: 0.038},
            fuel_parameters={
                1: {"consumption_rate": 0.0007, "burn_duration": 2400.0},
                2: {"consumption_rate": 0.0006, "burn_duration": 3000.0},
                3: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                4: {"consumption_rate": 0.0005, "burn_duration": 2400.0},
            },
        )
        ctrl.weather.initial_temperature = float(spec.temperature_c)
        ctrl.weather.temperature = float(spec.temperature_c)
        ctrl.weather.initial_humidity = float(spec.humidity_pct)
        ctrl.weather.humidity = float(spec.humidity_pct)
        ctrl.wind.initial_speed = float(spec.wind_speed_m_s)
        ctrl.wind.speed = float(spec.wind_speed_m_s)
        ctrl.wind.initial_direction = float(spec.wind_direction_deg) % 360.0
        ctrl.wind.direction = ctrl.wind.initial_direction

        burnable = env.bundle.is_burnable
        accepted = 0
        for r, c in spec.ignition_points:
            if 0 <= r < SYNTHETIC_GRID_SIZE and 0 <= c < SYNTHETIC_GRID_SIZE and burnable[r, c]:
                if ctrl.fire.ignite(r, c, current_time=0.0):
                    accepted += 1
        if accepted == 0:
            coords = np.argwhere(burnable)
            ctrl.fire.ignite(int(coords[0][0]), int(coords[0][1]), current_time=0.0)
        ctrl._update_intensity_and_perimeter()

        states: list[np.ndarray] = [ctrl.fire.get_state().copy()]
        intensities: list[np.ndarray] = [ctrl.intensity.copy()]
        moistures: list[np.ndarray] = [np.asarray(ctrl.fuel.fuel_moisture, dtype=np.float32).copy()]
        weathers: list[dict[str, float]] = [
            {
                "temperature": float(ctrl.weather.get_temperature()),
                "humidity": float(ctrl.weather.get_humidity()),
                "wind_speed": float(ctrl.wind.get_wind_speed()),
                "wind_direction": float(ctrl.wind.get_wind_direction()),
            }
        ]
        timestamps: list[datetime] = [BASE_SIM_TIME_UTC]

        for step_idx in range(1, spec.steps + 1):
            if spec.wind_shift_step is not None and step_idx == spec.wind_shift_step and spec.wind_shift_deg is not None:
                ctrl.wind.direction = float(np.mod(spec.wind_shift_deg, 360.0))
            ctrl.step(SYNTHETIC_DT_SECONDS)
            states.append(ctrl.fire.get_state().copy())
            intensities.append(ctrl.intensity.copy())
            moistures.append(np.asarray(ctrl.fuel.fuel_moisture, dtype=np.float32).copy())
            weathers.append(
                {
                    "temperature": float(ctrl.weather.get_temperature()),
                    "humidity": float(ctrl.weather.get_humidity()),
                    "wind_speed": float(ctrl.wind.get_wind_speed()),
                    "wind_direction": float(ctrl.wind.get_wind_direction()),
                }
            )
            timestamps.append(BASE_SIM_TIME_UTC + timedelta(seconds=step_idx * SYNTHETIC_DT_SECONDS))

        # Precompute lat/lon grid once
        rows_idx, cols_idx = np.meshgrid(
            np.arange(SYNTHETIC_GRID_SIZE), np.arange(SYNTHETIC_GRID_SIZE), indexing="ij"
        )
        lat_grid = np.zeros((SYNTHETIC_GRID_SIZE, SYNTHETIC_GRID_SIZE), dtype=np.float64)
        lon_grid = np.zeros((SYNTHETIC_GRID_SIZE, SYNTHETIC_GRID_SIZE), dtype=np.float64)
        for r in range(SYNTHETIC_GRID_SIZE):
            for c in range(SYNTHETIC_GRID_SIZE):
                lat_grid[r, c], lon_grid[r, c] = grid_cell_lat_lon(r, c)

        flat_r = rows_idx.ravel()
        flat_c = cols_idx.ravel()
        flat_lat = lat_grid.ravel()
        flat_lon = lon_grid.ravel()

        gt_frames: list[pd.DataFrame] = []
        max_step = spec.steps
        for step_idx in range(0, max_step + 1):
            st_now = states[step_idx]
            active_now = (st_now == 1).astype(np.uint8).ravel()
            cum_now = (st_now >= 1).astype(np.uint8).ravel()

            if step_idx + 3 <= max_step:
                st_30 = states[step_idx + 3]
                cum_30 = (st_30 >= 1).astype(np.uint8).ravel()
                new_30: Any = ((cum_now == 0) & (cum_30 == 1)).astype(np.float64)
            else:
                new_30 = np.full(flat_r.shape, np.nan, dtype=np.float64)

            if step_idx + 6 <= max_step:
                st_60 = states[step_idx + 6]
                cum_60 = (st_60 >= 1).astype(np.uint8).ravel()
                new_60: Any = ((cum_now == 0) & (cum_60 == 1)).astype(np.float64)
            else:
                new_60 = np.full(flat_r.shape, np.nan, dtype=np.float64)

            gt_frames.append(
                pd.DataFrame(
                    {
                        "scenario_id": spec.scenario_id,
                        "checkpoint_step": step_idx,
                        "checkpoint_timestamp": timestamps[step_idx].isoformat(),
                        "row": flat_r,
                        "col": flat_c,
                        "latitude": flat_lat,
                        "longitude": flat_lon,
                        "active_burning_truth": active_now,
                        "cumulative_affected_truth": cum_now,
                        "new_spread_30m_truth": new_30,
                        "new_spread_60m_truth": new_60,
                    }
                )
            )

        gt_df = pd.concat(gt_frames, ignore_index=True)
        return WildfireSimulationRun(
            spec=spec,
            states_by_step=states,
            intensity_by_step=intensities,
            weather_by_step=weathers,
            fuel_moisture_by_step=moistures,
            is_burnable=burnable.copy(),
            timestamps_utc=timestamps,
            ground_truth_df=gt_df,
        )
