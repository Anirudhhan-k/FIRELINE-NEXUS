from __future__ import annotations

import logging
from typing import Iterable, Mapping, Optional

import numpy as np

from .evaluation_engine import EvaluationEngine
from .fire_states import FireStateManager
from .fuel import FuelEngine
from .propagation import FirePropagationEngine
from .terrain import TerrainEngine
from .weather import WeatherEngine
from .wind import WindEngine
from .decision_engine import DecisionEngine

logger = logging.getLogger(__name__)


class SimulationController:
    """Integrate landscape physics, AI prediction and decision support.

    This controller advances all modules synchronously and does not dispatch
    any resource recommendation. It is a prototype orchestration API.
    """

    def __init__(
        self,
        landscape,
        fire_state_manager: FireStateManager,
        terrain_engine: TerrainEngine,
        fuel_engine: FuelEngine,
        weather_engine: WeatherEngine,
        wind_engine: WindEngine,
        propagation_engine: FirePropagationEngine,
        evaluation_engine: Optional[EvaluationEngine] = None,
        decision_engine: Optional[DecisionEngine] = None,
        random_seed: Optional[int] = None,
    ) -> None:
        self.landscape = landscape
        self.fire = fire_state_manager
        self.terrain = terrain_engine
        self.fuel = fuel_engine
        self.weather = weather_engine
        self.wind = wind_engine
        self.propagation = propagation_engine
        self.prediction = evaluation_engine or EvaluationEngine(
            random_seed=random_seed
        )
        self.decision = decision_engine
        self.simulation_time = 0.0
        self.history: list[dict[str, object]] = []
        self.intensity = np.zeros(
            fire_state_manager.shape,
            dtype=np.float32,
        )
        self.fireline_intensity_kw_m = np.zeros(
            fire_state_manager.shape,
            dtype=np.float32,
        )
        self.burned_area_cells = 0
        self.perimeter: set[tuple[int, int]] = set()
        self.perimeter_length_m = 0.0
        self.last_dt = 300.0
        self.spread_rate_m2_s = 0.0
        self._previous_burned_total = 0
        self._settlements: list[dict[str, object]] = []
        self._infrastructure: list[dict[str, object]] = []
        self._initial_fuel = np.asarray(fuel_engine.initial_fuel, dtype=np.float32).copy()
        self._initial_moisture = np.asarray(fuel_engine.fuel_moisture, dtype=np.float32).copy()

    def reset(self) -> None:
        """Reset simulation clocks, fire states, fuels, and history."""
        self.fire.reset()
        self.fuel.remaining_fuel = self._initial_fuel.copy()
        self.fuel.consumed_fuel.fill(0.0)
        self.fuel.fuel_moisture = self._initial_moisture.copy()
        self.fuel.calculate_flammability()
        self.fuel.estimate_burn_duration()
        self.weather.initialize_weather()
        self.wind.initialize_wind()
        self.simulation_time = 0.0
        self.history = []
        self.intensity.fill(0.0)
        self.fireline_intensity_kw_m.fill(0.0)
        self.burned_area_cells = 0
        self.perimeter = set()
        self.perimeter_length_m = 0.0
        self.spread_rate_m2_s = 0.0
        self._previous_burned_total = 0
        logger.info("SimulationController reset to t=0.0")

    def set_threat_assets(
        self,
        settlements: Optional[Iterable[Mapping[str, object]]] = None,
        infrastructure: Optional[Iterable[Mapping[str, object]]] = None,
    ) -> None:
        self._settlements = list(settlements or [])
        self._infrastructure = list(infrastructure or [])

    def step(self, dt: float) -> dict[str, object]:
        if isinstance(dt, bool) or not np.isscalar(dt):
            raise ValueError("dt must be positive")
        dt = float(dt)
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be a finite positive number")

        current = self.simulation_time + dt
        state_snapshot = self.fire.get_state()
        burning = [
            tuple(point)
            for point in np.argwhere(state_snapshot == 1)
        ]
        ignitions = self.propagation.calculate_next_ignitions(
            burning,
            dt,
            state_manager=self.fire,
        )

        burning_mask = state_snapshot == 1
        self.fuel.consume_fuel(
            burning_mask=burning_mask,
            dt=dt,
        )
        self.fire.update_burning(dt)
        # Extinction conditions: fuel exhaustion OR extreme rain/moisture quenching.
        weather_pre = self.weather.get_weather_snapshot()
        rainfall_pre = float(weather_pre.get("rainfall", 0.0))
        moisture_arr = np.asarray(self.fuel.fuel_moisture)
        depleted_mask = burning_mask & (np.asarray(self.fuel.remaining_fuel) <= 0)
        quenched_mask = burning_mask & (
            (moisture_arr >= 0.90) | (rainfall_pre >= 25.0)
        )
        self.fire.extinguish(depleted_mask | quenched_mask)
        accepted_ignitions = []
        for row, col in ignitions:
            if self.fire.ignite(row, col, current_time=current):
                accepted_ignitions.append((row, col))

        weather_snapshot = weather_pre
        wind_snapshot = self.wind.get_wind_snapshot()
        humidity_fraction = float(weather_snapshot["humidity"]) / 100.0
        self.fuel.update_moisture(
            dt,
            temperature=float(weather_snapshot["temperature"]),
            relative_humidity=humidity_fraction,
        )
        rainfall = float(weather_snapshot["rainfall"])
        if rainfall > 0:
            self.fuel.apply_rainfall(rainfall, dt=dt / 3600.0)

        self.weather.update_weather(dt, current)
        self.wind.update_wind(dt, current)
        weather_snapshot = self.weather.get_weather_snapshot()
        wind_snapshot = self.wind.get_wind_snapshot()
        self.simulation_time = current
        self.last_dt = dt
        self._update_intensity_and_perimeter()

        new_state = self.fire.get_state()
        affected_total = int(np.count_nonzero(new_state >= 1))
        cell_area_m2 = float(
            self.landscape.cell_size
            * getattr(self.landscape, "cell_size_y", self.landscape.cell_size)
        )
        self.spread_rate_m2_s = max(
            0.0,
            (affected_total - self._previous_burned_total) * cell_area_m2 / dt,
        )
        self._previous_burned_total = affected_total

        snapshot = self.get_snapshot()
        burned_before = int(np.count_nonzero(state_snapshot == 2))
        burned_after = int(np.count_nonzero(new_state == 2))
        snapshot["current_fire_grid"] = state_snapshot.copy()
        snapshot["new_ignitions"] = [
            {"row": row, "col": col}
            for row, col in accepted_ignitions
        ]
        snapshot["extinguished_by_quench"] = int(np.count_nonzero(quenched_mask))
        snapshot["extinguished_by_fuel"] = int(np.count_nonzero(depleted_mask))
        spread_stats = self.propagation.get_last_spread_statistics()
        snapshot["maximum_neighbor_probability"] = float(spread_stats["maximum_ignition_probability"])
        snapshot["mean_neighbor_probability"] = float(spread_stats["average_ignition_probability"])
        snapshot["probability_distribution"] = spread_stats["probability_distribution"]
        snapshot["spread_candidate_count"] = int(spread_stats["candidate_count"])
        snapshot["successful_spread_attempts"] = int(spread_stats["successful_ignition_count"])
        snapshot["new_burned_cells"] = max(0, burned_after - burned_before)
        snapshot["total_burned_cells"] = burned_after
        snapshot["wind_snapshot"] = wind_snapshot
        snapshot["weather_snapshot"] = weather_snapshot
        self.history.append(snapshot)
        logger.debug(
            "Step t=%.1fs dt=%.1fs active=%d burned=%d new_ign=%d max_kw_m=%.1f",
            current,
            dt,
            snapshot["active_fire_count"],
            snapshot["burned_area_cells"],
            len(accepted_ignitions),
            snapshot["max_fireline_intensity_kw_m"],
        )
        return snapshot

    def _update_intensity_and_perimeter(
        self,
        pre_consumption_intensity: np.ndarray | None = None,
    ) -> None:
        state = self.fire.get_state()
        burning = state == 1
        moisture_factor = 1.0 - np.asarray(
            self.fuel.fuel_moisture,
            dtype=np.float32,
        )
        remaining = np.asarray(
            self.fuel.remaining_fuel,
            dtype=np.float32,
        )
        initial = np.asarray(
            self.fuel.initial_fuel,
            dtype=np.float32,
        )
        fraction = np.zeros_like(initial)
        np.divide(
            remaining,
            np.maximum(initial, 1e-6),
            out=fraction,
            where=initial > 0,
        )
        consumed_fraction = np.clip(1.0 - fraction, 0.0, 1.0)
        if pre_consumption_intensity is None:
            pre_consumption_intensity = (
                burning.astype(np.float32)
                * np.asarray(self.fuel.flammability, dtype=np.float32)
            )
        self.intensity = np.clip(
            pre_consumption_intensity
            * np.maximum(moisture_factor, 0.0)
            * (0.5 + 0.5 * consumed_fraction),
            0.0,
            1.0,
        )

        # Byram's fireline intensity proxy: I = H_eff * w * R_eff (kW/m).
        heat_kj_kg = float(
            getattr(self.propagation, "DEFAULT_HEAT_CONTENT_KJ_KG", 18000.0)
        )
        base_rates = getattr(self.propagation, "spread_rates", {})
        fuel_types = np.asarray(self.fuel.fuel_type)
        rate_map = np.zeros_like(initial, dtype=np.float32)
        for fid, rate in base_rates.items():
            rate_map[fuel_types == int(fid)] = float(rate)
        weather_factor = 1.0
        if hasattr(self.propagation, "calculate_weather_factor"):
            weather_factor = float(self.propagation.calculate_weather_factor())
        wind_speed = float(self.wind.get_wind_speed())
        wind_boost = float(np.clip(np.exp(0.08 * wind_speed), 1.0, 2.5))
        eff_rate = rate_map * weather_factor * wind_boost * np.maximum(moisture_factor, 0.1)
        eff_heat = heat_kj_kg * (1.0 - 0.5 * np.clip(np.asarray(self.fuel.fuel_moisture, dtype=np.float32), 0.0, 1.0))
        self.fireline_intensity_kw_m = (
            burning.astype(np.float32) * eff_heat * remaining * eff_rate
        ).astype(np.float32)

        # Perimeter is the boundary of the affected fire footprint, not only
        # currently burning cells. A burned cell remains part of the perimeter.
        affected = state >= 1
        perimeter: set[tuple[int, int]] = set()
        exposed_edges = 0
        rows, cols = state.shape
        dx = float(self.landscape.cell_size)
        dy = float(getattr(self.landscape, "cell_size_y", dx))
        for row, col in np.argwhere(affected):
            row, col = int(row), int(col)
            is_edge = False
            for dr, dc, edge_len in ((-1, 0, dx), (1, 0, dx), (0, -1, dy), (0, 1, dy)):
                nr, nc = row + dr, col + dc
                if nr < 0 or nr >= rows or nc < 0 or nc >= cols or not affected[nr, nc]:
                    is_edge = True
                    exposed_edges += edge_len
            if is_edge:
                perimeter.add((row, col))
        self.perimeter = perimeter
        self.perimeter_length_m = float(exposed_edges)
        self.burned_area_cells = int(np.count_nonzero(state == 2))

    def get_snapshot(self) -> dict[str, object]:
        state = self.fire.get_state()
        cell_area_m2 = float(
            self.landscape.cell_size
            * getattr(
                self.landscape,
                "cell_size_y",
                self.landscape.cell_size,
            )
        )
        burned_cells = int(np.count_nonzero(state == 2))
        burned_m2 = burned_cells * cell_area_m2
        return {
            "simulation_time": float(self.simulation_time),
            "active_fire_count": int(np.count_nonzero(state == 1)),
            "burned_area_cells": burned_cells,
            "burned_area_m2": float(burned_m2),
            "burned_area_ha": float(burned_m2 / 10000.0),
            "total_affected_cells": int(np.count_nonzero(state >= 1)),
            "perimeter_length_m": float(self.perimeter_length_m),
            "spread_rate_m2_s": float(self.spread_rate_m2_s),
            "perimeter_coordinates": [
                {"row": row, "col": col}
                for row, col in sorted(self.perimeter)
            ],
            "mean_intensity": float(np.mean(self.intensity)),
            "max_intensity": float(np.max(self.intensity)),
            "mean_fireline_intensity_kw_m": float(np.mean(self.fireline_intensity_kw_m)),
            "max_fireline_intensity_kw_m": float(np.max(self.fireline_intensity_kw_m)),
        }

    def get_ai_prediction(self) -> dict[str, object]:
        return self.prediction.evaluate(
            {
                "current_fire_grid": self.fire.get_state(),
                "previous_fire_grid": (
                    self.history[-1].get("current_fire_grid")
                    if self.history and "current_fire_grid" in self.history[-1]
                    else self.fire.get_state()
                ),
                "burned_area": self.fire.get_burned_mask(),
                "fire_intensity": self.intensity,
                "fire_propagation_velocity": np.where(
                    self.intensity > 0,
                    np.asarray(self.intensity, dtype=np.float32),
                    0,
                ),
                "vegetation_density": np.asarray(
                    self.fuel.remaining_fuel
                    / np.maximum(
                        self.fuel.initial_fuel,
                        1e-6,
                    ),
                    dtype=np.float32,
                ),
                "terrain_elevation": np.asarray(self.landscape.elevation),
                "terrain_slope": np.asarray(self.landscape.slope),
                "fuel_type": np.asarray(self.fuel.fuel_type),
                "remaining_fuel": np.asarray(self.fuel.remaining_fuel),
                "fuel_moisture": np.asarray(self.fuel.fuel_moisture),
                "wind_speed": self.wind.get_wind_speed(),
                "wind_direction": self.wind.get_wind_direction(),
                "temperature": self.weather.get_temperature(),
                "humidity": self.weather.get_humidity(),
                "rainfall": self.weather.get_rainfall(),
                "dt": float(self.last_dt),
                "cell_size_m": float(self.landscape.cell_size),
                "settlements": self._settlements,
                "infrastructure": self._infrastructure,
            }
        )

    def get_decision(self) -> dict[str, object]:
        if self.decision is None:
            raise RuntimeError(
                "A DecisionEngine must be provided to the controller"
            )
        prediction = self.get_ai_prediction()
        return self.decision.generate_decision(
            prediction,
            fire_grid=self.fire.get_state(),
            intensity_grid=self.intensity,
            settlements=self._settlements,
        )
