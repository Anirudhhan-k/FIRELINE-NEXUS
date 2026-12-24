"""Member 1 EnvironmentBundle -> Member 2 SimulationController adapter.

Initializes a real ``core.simulation.SimulationController`` directly from
Member 1's validated environmental arrays (matching grid shape, cell size,
elevation, fuel classes, fuel loads, fuel moisture, temperature, humidity,
and wind speed/direction), advances it by ``dt``, and exports validated
``FireStateSnapshot`` objects compatible with Member 3.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np

from core.fire_states import FireStateManager
from core.fuel import FuelEngine
from core.landscape import Landscape
from core.propagation import FirePropagationEngine
from core.simulation import SimulationController
from core.terrain import TerrainEngine
from core.weather import WeatherEngine
from core.wind import WindEngine

from .contracts import (
    M3_FIRE_NON_BURNABLE,
    EnvironmentBundle,
    FireStateSnapshot,
    SuppressionIntervention,
)


def create_member2_controller(
    env: EnvironmentBundle,
    *,
    random_seed: int = 42,
    default_burn_duration_s: float = 21600.0,
    spread_rates: Optional[dict[int, float]] = None,
    fuel_parameters: Optional[dict[int, dict[str, float]]] = None,
) -> SimulationController:
    """Build a Member 2 ``SimulationController`` operating on ``env``."""
    env.validate()
    rows, cols = env.grid.shape

    landscape = Landscape(
        rows=rows,
        cols=cols,
        cell_size=env.grid.resolution_m,
        seed=random_seed,
    )
    # Inject Member 1's actual validated arrays directly (no synthetic regeneration!).
    landscape.elevation = env.elevation_m.copy()
    landscape.fuel_type = env.fuel_type_m2.copy()
    landscape.fuel_load = env.fuel_load_kg_m2.copy()
    landscape.fuel_moisture = env.fuel_moisture.copy()
    landscape.is_burnable = env.is_burnable.copy()
    landscape.slope = env.slope_deg.copy()
    landscape.aspect = env.aspect_deg.copy()
    landscape.validate()

    terrain = TerrainEngine(landscape.elevation, cell_size=env.grid.resolution_m)
    terrain.calculate_gradient()
    terrain.calculate_slope()
    terrain.calculate_aspect()

    fuel = FuelEngine(
        fuel_type=landscape.fuel_type,
        fuel_load=landscape.fuel_load,
        fuel_moisture=landscape.fuel_moisture,
        is_burnable=landscape.is_burnable,
        fuel_parameters=fuel_parameters,
    )

    fire_state = FireStateManager(
        shape=(rows, cols),
        default_burn_duration=default_burn_duration_s,
        burnable_mask=landscape.is_burnable,
    )

    # Member 2 WeatherEngine / WindEngine accept scalar initial conditions.
    # Compute mean over valid cells from Member 1's actual spatial rasters.
    valid = env.validity_mask
    if np.any(valid):
        init_temp = float(np.mean(env.temperature_c[valid]))
        init_rh = float(np.clip(np.mean(env.humidity_pct[valid]), 0.0, 100.0))
        init_wspd = float(max(0.0, np.mean(env.wind_speed_m_s[valid])))
        init_wdir = float(np.mod(np.mean(env.wind_direction_ccw_east_toward[valid]), 360.0))
    else:
        raise ValueError("EnvironmentBundle has zero valid cells")

    weather = WeatherEngine(
        initial_temperature=init_temp,
        initial_humidity=init_rh,
        initial_rainfall=0.0,
        random_seed=random_seed,
        scenario="NORMAL",
    )
    wind = WindEngine(
        initial_speed=init_wspd,
        initial_direction=init_wdir,
        random_seed=random_seed,
        scenario="CUSTOM",
    )

    propagation = FirePropagationEngine(
        landscape=landscape,
        terrain_engine=terrain,
        fuel_engine=fuel,
        weather_engine=weather,
        wind_engine=wind,
        random_seed=random_seed,
        spread_rates=spread_rates,
    )

    controller = SimulationController(
        landscape=landscape,
        fire_state_manager=fire_state,
        terrain_engine=terrain,
        fuel_engine=fuel,
        weather_engine=weather,
        wind_engine=wind,
        propagation_engine=propagation,
        random_seed=random_seed,
    )
    return controller


class FireAdapter:
    """Wrap Member 2's ``SimulationController`` on a shared ``EnvironmentBundle``."""

    def __init__(
        self,
        env: EnvironmentBundle,
        *,
        random_seed: int = 42,
        default_burn_duration_s: float = 21600.0,
        spread_rates: Optional[dict[int, float]] = None,
        fuel_parameters: Optional[dict[int, dict[str, float]]] = None,
    ) -> None:
        self.env = env
        self.controller = create_member2_controller(
            env,
            random_seed=random_seed,
            default_burn_duration_s=default_burn_duration_s,
            spread_rates=spread_rates,
            fuel_parameters=fuel_parameters,
        )

    def ignite(
        self,
        points: Iterable[Sequence[int]],
        *,
        current_time: Optional[float] = None,
    ) -> list[tuple[int, int]]:
        """Ignite burnable cell coordinates on the shared grid."""
        t = self.controller.simulation_time if current_time is None else float(current_time)
        accepted: list[tuple[int, int]] = []
        for point in points:
            if len(point) != 2:
                raise ValueError(f"ignition point must be (row, col), got {point}")
            row, col = int(point[0]), int(point[1])
            if self.controller.fire.ignite(row, col, current_time=t):
                accepted.append((row, col))
        self.controller._update_intensity_and_perimeter()
        return accepted

    def step(self, dt: float) -> FireStateSnapshot:
        """Advance Member 2 by ``dt`` seconds and export a validated snapshot."""
        self.controller.step(dt)
        return self.export_snapshot()

    def apply_suppression_intervention(
        self,
        intervention: SuppressionIntervention,
    ) -> dict[str, object]:
        """Apply an approved intervention to the authoritative physics state.

        Member 2's public ``FireStateManager.extinguish`` operation is used;
        Member 4 remains responsible only for recommending/approving response
        missions.  The effect is deliberately labeled as simulated.
        """
        intervention.validate(self.env.grid)
        if intervention.scenario_id != self.env.provenance.scenario_id:
            raise ValueError(
                f"Scenario mismatch: intervention='{intervention.scenario_id}' "
                f"vs environment='{self.env.provenance.scenario_id}'"
            )
        mask = np.zeros(self.env.grid.shape, dtype=bool)
        for row, col in intervention.cells:
            mask[int(row), int(col)] = True
        affected = self.controller.fire.extinguish(mask)
        self.controller._update_intensity_and_perimeter()
        return {
            "intervention_id": intervention.intervention_id,
            "affected_burning_cells": affected,
            "requested_cells": len(intervention.cells),
            "approved": True,
            "effect_status": "simulated_state_transition",
        }

    def export_snapshot(self) -> FireStateSnapshot:
        """Export current Member 2 state normalized for downstream adapters."""
        snap = self.controller.get_snapshot()
        state_m2 = self.controller.fire.get_state().astype(np.uint8)
        is_burnable = np.asarray(self.controller.landscape.is_burnable, dtype=bool)
        # Member 3 encodes non-burnable cells explicitly as FIRE_NON_BURNABLE = 4.
        state_m3 = state_m2.copy()
        state_m3[~is_burnable] = M3_FIRE_NON_BURNABLE

        w_snap = self.controller.weather.get_weather_snapshot()
        wd_snap = self.controller.wind.get_wind_snapshot()

        out = FireStateSnapshot(
            scenario_id=self.env.provenance.scenario_id,
            grid=self.env.grid,
            simulation_time_s=float(snap["simulation_time"]),
            fire_state_m2=state_m2,
            fire_state_m3=state_m3,
            is_burnable=is_burnable.copy(),
            remaining_fuel_kg_m2=np.asarray(self.controller.fuel.remaining_fuel, dtype=np.float32).copy(),
            fuel_moisture=np.asarray(self.controller.fuel.fuel_moisture, dtype=np.float32).copy(),
            intensity_norm=np.asarray(self.controller.intensity, dtype=np.float32).copy(),
            fireline_intensity_kw_m=np.asarray(self.controller.fireline_intensity_kw_m, dtype=np.float32).copy(),
            active_fire_count=int(snap["active_fire_count"]),
            burned_area_cells=int(snap["burned_area_cells"]),
            burned_area_ha=float(snap["burned_area_ha"]),
            perimeter_length_m=float(snap["perimeter_length_m"]),
            spread_rate_m2_s=float(snap["spread_rate_m2_s"]),
            temperature_c=float(w_snap["temperature"]),
            humidity_pct=float(w_snap["humidity"]),
            rainfall_mm_hr=float(w_snap["rainfall"]),
            wind_speed_m_s=float(wd_snap["wind_speed"]),
            wind_direction_ccw_east_toward=float(wd_snap["wind_direction"]),
        )
        out.validate()
        return out
