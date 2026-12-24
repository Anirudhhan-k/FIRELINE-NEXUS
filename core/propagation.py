from __future__ import annotations

from typing import Iterable, Mapping, Optional, Sequence

import numpy as np


class FirePropagationEngine:
    """Prototype stochastic eight-neighbour fire propagation engine.

    This module calculates ignition decisions only. It never modifies a
    FireStateManager or FuelEngine state.

    Spread direction uses 0 degrees east, 90 north, 180 west and 270 south
    (counter-clockwise from east).
    """

    NEIGHBOURS = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )

    DEFAULT_HEAT_CONTENT_KJ_KG = 18000.0  # Illustrative wildland fuel heat content (kJ/kg)

    DEFAULT_SPREAD_RATES = {
        0: 0.0,
        1: 0.018,
        2: 0.012,
        3: 0.008,
        4: 0.010,
    }

    def __init__(
        self,
        landscape,
        terrain_engine,
        fuel_engine,
        weather_engine,
        wind_engine,
        random_seed: Optional[int] = None,
        *,
        wind_coefficient: float = 0.08,
        wind_limit_min: float = 0.35,
        wind_limit_max: float = 2.50,
        slope_coefficient: float = 1.25,
        slope_limit_min: float = 0.30,
        slope_limit_max: float = 2.50,
        spread_rates: Optional[Mapping[int, float]] = None,
        weather_temperature_reference: float = 25.0,
        weather_humidity_reference: float = 50.0,
    ) -> None:
        self.landscape = landscape
        self.terrain_engine = terrain_engine
        self.fuel_engine = fuel_engine
        self.weather_engine = weather_engine
        self.wind_engine = wind_engine

        if random_seed is not None:
            if isinstance(random_seed, bool) or not isinstance(
                random_seed, (int, np.integer)
            ):
                raise ValueError("random_seed must be an integer or None")
            if random_seed < 0:
                raise ValueError("random_seed must be non-negative")
        self.random_seed = None if random_seed is None else int(random_seed)
        self._rng = np.random.default_rng(self.random_seed)

        shape = getattr(landscape, "is_burnable", None)
        if shape is None:
            raise ValueError("landscape must provide is_burnable")
        burnable = np.asarray(shape)
        if burnable.ndim != 2:
            raise ValueError("landscape.is_burnable must be 2D")
        if burnable.dtype != np.bool_:
            if not np.all(np.isin(burnable, (0, 1))):
                raise ValueError("landscape.is_burnable must contain boolean values")
            burnable = burnable.astype(np.bool_)
        self.burnable_mask = burnable.copy()
        self.shape = burnable.shape

        cell_size_x = getattr(landscape, "cell_size", None)
        if cell_size_x is None:
            raise ValueError("landscape must provide cell_size")
        cell_size_y = getattr(landscape, "cell_size_y", cell_size_x)
        if not np.isscalar(cell_size_x) or not np.isfinite(cell_size_x) or cell_size_x <= 0:
            raise ValueError("horizontal cell size must be positive")
        if not np.isscalar(cell_size_y) or not np.isfinite(cell_size_y) or cell_size_y <= 0:
            raise ValueError("vertical cell size must be positive")
        self.cell_size_x = float(cell_size_x)
        self.cell_size_y = float(cell_size_y)

        self._validate_coefficients(
            wind_coefficient,
            wind_limit_min,
            wind_limit_max,
            slope_coefficient,
            slope_limit_min,
            slope_limit_max,
        )
        self.wind_coefficient = float(wind_coefficient)
        self.wind_limit_min = float(wind_limit_min)
        self.wind_limit_max = float(wind_limit_max)
        self.slope_coefficient = float(slope_coefficient)
        self.slope_limit_min = float(slope_limit_min)
        self.slope_limit_max = float(slope_limit_max)

        rates = dict(self.DEFAULT_SPREAD_RATES)
        if spread_rates is not None:
            for fuel_id, rate in spread_rates.items():
                if fuel_id not in range(5):
                    raise ValueError("spread-rate fuel IDs must be between 0 and 4")
                if not np.isfinite(rate) or rate < 0:
                    raise ValueError("spread rates must be finite and non-negative")
                rates[fuel_id] = float(rate)
        if rates[0] != 0:
            raise ValueError("non-fuel spread rate must be zero")
        self.spread_rates = rates

        self.weather_temperature_reference = float(
            weather_temperature_reference
        )
        self.weather_humidity_reference = float(weather_humidity_reference)
        if not np.isfinite(self.weather_temperature_reference):
            raise ValueError("weather temperature reference must be finite")
        if not (
            np.isfinite(self.weather_humidity_reference)
            and 0 <= self.weather_humidity_reference <= 100
        ):
            raise ValueError(
                "weather humidity reference must be between 0 and 100"
            )

        self._last_statistics = {
            "burning_source_count": 0,
            "candidate_count": 0,
            "successful_ignition_count": 0,
            "average_ignition_probability": 0.0,
            "maximum_ignition_probability": 0.0,
            "average_wind_factor": 0.0,
            "average_slope_factor": 0.0,
            "probability_distribution": {},
            "simulation_dt": 0.0,
        }
        self.validate()

    @staticmethod
    def _validate_coefficients(
        wind_coefficient,
        wind_min,
        wind_max,
        slope_coefficient,
        slope_min,
        slope_max,
    ) -> None:
        values = (
            wind_coefficient,
            wind_min,
            wind_max,
            slope_coefficient,
            slope_min,
            slope_max,
        )
        if any(
            isinstance(value, bool)
            or not np.isscalar(value)
            or not np.isfinite(value)
            for value in values
        ):
            raise ValueError("propagation coefficients must be finite numbers")
        if wind_coefficient < 0 or slope_coefficient < 0:
            raise ValueError("wind and slope coefficients must be non-negative")
        if wind_min <= 0 or wind_max <= 0 or wind_max < wind_min:
            raise ValueError("invalid wind influence limits")
        if slope_min <= 0 or slope_max <= 0 or slope_max < slope_min:
            raise ValueError("invalid slope influence limits")

    @staticmethod
    def _normalize_direction(angle: object) -> float:
        if isinstance(angle, bool) or not np.isscalar(angle):
            raise ValueError("spread angle must be finite")
        value = float(angle)
        if not np.isfinite(value):
            raise ValueError("spread angle must be finite")
        return float(np.mod(value, 360.0))

    def _validate_coordinate(
        self, coordinate: Sequence[int], name: str = "coordinate"
    ) -> tuple[int, int]:
        if (
            not isinstance(coordinate, (tuple, list, np.ndarray))
            or len(coordinate) != 2
        ):
            raise ValueError(f"{name} must contain (row, col)")
        row, col = coordinate[0], coordinate[1]
        if (
            isinstance(row, (bool, np.bool_))
            or isinstance(col, (bool, np.bool_))
            or not isinstance(row, (int, np.integer))
            or not isinstance(col, (int, np.integer))
        ):
            raise ValueError(f"{name} coordinates must be integers")
        row, col = int(row), int(col)
        if (
            row < 0
            or row >= self.shape[0]
            or col < 0
            or col >= self.shape[1]
        ):
            raise IndexError(f"{name} ({row}, {col}) outside landscape")
        return row, col

    def calculate_spread_direction(
        self, source: Sequence[int], target: Sequence[int]
    ) -> float:
        """Angle from source to target counter-clockwise from east."""
        source_row, source_col = self._validate_coordinate(source, "source")
        target_row, target_col = self._validate_coordinate(target, "target")
        dx = (target_col - source_col) * self.cell_size_x
        dy = -(target_row - source_row) * self.cell_size_y
        if dx == 0 and dy == 0:
            raise ValueError("source and target must be different cells")
        return self._normalize_direction(
            np.degrees(np.arctan2(dy, dx))
        )

    def calculate_cell_distance(
        self, source: Sequence[int], target: Sequence[int]
    ) -> float:
        source_row, source_col = self._validate_coordinate(source, "source")
        target_row, target_col = self._validate_coordinate(target, "target")
        row_delta = target_row - source_row
        col_delta = target_col - source_col
        if abs(row_delta) > 1 or abs(col_delta) > 1:
            raise ValueError("source and target must be neighbouring cells")
        distance = np.hypot(
            row_delta * self.cell_size_y,
            col_delta * self.cell_size_x,
        )
        return float(distance)

    def calculate_wind_factor(
        self,
        spread_angle: float,
        wind_snapshot: Optional[Mapping[str, object]] = None,
    ) -> float:
        """Prototype bounded exponential wind alignment multiplier."""
        angle = self._normalize_direction(spread_angle)
        if wind_snapshot is None:
            snapshot = self.wind_engine.get_wind_snapshot()
        else:
            snapshot = wind_snapshot

        speed = float(snapshot["wind_speed"])
        direction = float(snapshot["wind_direction"])
        if not np.isfinite(speed) or speed < 0:
            raise ValueError("wind speed must be finite and non-negative")
        if not np.isfinite(direction):
            raise ValueError("wind direction must be finite")
        if speed == 0:
            return 1.0

        alignment = np.cos(
            np.radians(
                np.mod(angle - direction, 360.0)
            )
        )
        exponent = self.wind_coefficient * speed * float(alignment)
        exponent = float(np.clip(exponent, -20.0, 20.0))
        factor = float(np.exp(exponent))
        return float(np.clip(factor, self.wind_limit_min, self.wind_limit_max))

    def calculate_slope_factor(
        self,
        source: Sequence[int],
        target: Sequence[int],
    ) -> float:
        """Prototype bounded directional-terrain multiplier.

        Uses exact inter-cell elevation gradient (z_target - z_source) / dist
        when an elevation array is available; falls back to the terrain engine's
        directional gradient otherwise.
        """
        source_tuple = (int(source[0]), int(source[1]))
        target_tuple = (int(target[0]), int(target[1]))
        angle = self.calculate_spread_direction(source, target)
        directional = None
        elevation = getattr(self.terrain_engine, "elevation", None)
        if elevation is None:
            elevation = getattr(self.landscape, "elevation", None)
        if elevation is not None:
            elev_arr = np.asarray(elevation, dtype=np.float64)
            if elev_arr.shape == self.shape:
                distance = self.calculate_cell_distance(source_tuple, target_tuple)
                if distance > 0:
                    directional = float(
                        (elev_arr[target_tuple] - elev_arr[source_tuple]) / distance
                    )
        if directional is None:
            method = getattr(
                self.terrain_engine,
                "calculate_directional_gradient",
                None,
            )
            if callable(method):
                try:
                    directional = method(
                        row=source_tuple[0],
                        col=source_tuple[1],
                        target_row=target_tuple[0],
                        target_col=target_tuple[1],
                    )
                except (TypeError, ValueError, IndexError):
                    directional = None
        if directional is None:
            dz_dx = np.asarray(self.terrain_engine.dz_dx)
            dz_dy = np.asarray(self.terrain_engine.dz_dy)
            radians = np.radians(angle)
            directional = (
                dz_dx[source_tuple[0], source_tuple[1]]
                * np.cos(radians)
                + dz_dy[source_tuple[0], source_tuple[1]]
                * np.sin(radians)
            )
        if not np.isfinite(directional):
            raise ValueError("directional terrain gradient must be finite")

        factor = np.exp(
            np.clip(
                self.slope_coefficient * float(directional),
                -20.0,
                20.0,
            )
        )
        return float(np.clip(factor, self.slope_limit_min, self.slope_limit_max))

    def calculate_fuel_factor(self, target: Sequence[int]) -> float:
        """Return fuel suitability from Module 4 arrays only."""
        row, col = self._validate_coordinate(target, "target")
        fuel_type = np.asarray(self.fuel_engine.fuel_type)
        remaining = np.asarray(self.fuel_engine.remaining_fuel)
        moisture = np.asarray(self.fuel_engine.fuel_moisture)
        flammability = np.asarray(self.fuel_engine.flammability)
        burnable = np.asarray(self.fuel_engine.is_burnable)

        for array in (fuel_type, remaining, moisture, flammability, burnable):
            if array.shape != self.shape:
                raise ValueError("fuel array shape does not match landscape")
        if not burnable[row, col] or fuel_type[row, col] == 0:
            return 0.0
        if remaining[row, col] <= 0:
            return 0.0

        load = np.asarray(self.fuel_engine.initial_fuel)
        if load.shape != self.shape:
            raise ValueError("initial fuel shape does not match landscape")
        load_fraction = (
            float(remaining[row, col])
            / max(float(load[row, col]), 1e-12)
        )
        load_fraction = np.clip(load_fraction, 0.0, 1.0)
        moisture_fraction = float(np.clip(moisture[row, col], 0.0, 1.0))
        moisture_factor = 1.0 - 0.75 * moisture_fraction
        factor = (
            float(flammability[row, col])
            * moisture_factor
            * np.sqrt(load_fraction)
        )
        return float(np.clip(factor, 0.0, 1.0))

    def calculate_weather_factor(
        self,
        weather_snapshot: Optional[Mapping[str, object]] = None,
    ) -> float:
        """Prototype bounded weather adjustment."""
        snapshot = (
            weather_snapshot
            if weather_snapshot is not None
            else self.weather_engine.get_weather_snapshot()
        )
        temperature = float(snapshot["temperature"])
        humidity = float(snapshot["humidity"])
        rainfall = float(snapshot["rainfall"])
        if not all(np.isfinite(value) for value in (
            temperature,
            humidity,
            rainfall,
        )) or humidity < 0 or humidity > 100 or rainfall < 0:
            raise ValueError("weather snapshot contains invalid values")

        temperature_change = (
            temperature - self.weather_temperature_reference
        ) / 10.0
        humidity_change = (
            humidity - self.weather_humidity_reference
        ) / 100.0
        rainfall_suppression = 1.0 / (1.0 + 0.02 * rainfall)
        factor = (
            1.0
            + 0.08 * temperature_change
            - 0.35 * humidity_change
        ) * rainfall_suppression
        return float(np.clip(factor, 0.50, 1.50))

    def calculate_spread_hazard(
        self,
        source: Sequence[int],
        target: Sequence[int],
        snapshots: Optional[Mapping[str, Mapping[str, object]]] = None,
        dt: Optional[float] = None,
    ) -> dict[str, float]:
        """Return effective spread rate, distance, lambda and probability."""
        source_tuple = self._validate_coordinate(source, "source")
        target_tuple = self._validate_coordinate(target, "target")
        if (
            target_tuple[0] < 0
            or target_tuple[0] >= self.shape[0]
            or target_tuple[1] < 0
            or target_tuple[1] >= self.shape[1]
        ):
            raise IndexError("target is outside landscape")
        if not self.burnable_mask[target_tuple]:
            return {
                "hazard": 0.0,
                "probability": 0.0,
                "effective_spread_rate": 0.0,
                "distance": self.calculate_cell_distance(
                    source_tuple, target_tuple
                ),
                "wind_factor": 1.0,
                "slope_factor": 1.0,
                "fuel_factor": 0.0,
                "weather_factor": 1.0,
            }

        fuel_type = int(np.asarray(self.fuel_engine.fuel_type)[target_tuple])
        base_rate = self.spread_rates.get(fuel_type, 0.0)
        angle = self.calculate_spread_direction(source_tuple, target_tuple)
        wind_snapshot = (
            snapshots.get("wind")
            if snapshots and "wind" in snapshots
            else self.wind_engine.get_wind_snapshot()
        )
        weather_snapshot = (
            snapshots.get("weather")
            if snapshots and "weather" in snapshots
            else self.weather_engine.get_weather_snapshot()
        )
        wind_factor = self.calculate_wind_factor(angle, wind_snapshot)
        slope_factor = self.calculate_slope_factor(source_tuple, target_tuple)
        fuel_factor = self.calculate_fuel_factor(target_tuple)
        weather_factor = self.calculate_weather_factor(weather_snapshot)

        effective_rate = (
            base_rate
            * wind_factor
            * slope_factor
            * fuel_factor
            * weather_factor
        )
        effective_rate = float(max(0.0, effective_rate))
        distance = self.calculate_cell_distance(source_tuple, target_tuple)
        hazard = effective_rate / distance
        if not np.isfinite(hazard) or hazard < 0:
            raise ValueError("spread hazard must be finite and non-negative")
        probability = 0.0
        if dt is not None:
            dt_value = self._validate_dt(dt)
            probability = float(
                -np.expm1(-hazard * dt_value)
            )
            probability = float(np.clip(probability, 0.0, 1.0))
        return {
            "hazard": float(hazard),
            "probability": probability,
            "effective_spread_rate": effective_rate,
            "distance": distance,
            "wind_factor": wind_factor,
            "slope_factor": slope_factor,
            "fuel_factor": fuel_factor,
            "weather_factor": weather_factor,
        }

    @staticmethod
    def _validate_dt(dt: float) -> float:
        if isinstance(dt, bool) or not np.isscalar(dt):
            raise ValueError("dt must be a finite positive number")
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value <= 0:
            raise ValueError("dt must be finite and positive")
        return dt_value

    def calculate_ignition_probability(
        self,
        source: Sequence[int],
        target: Sequence[int],
        dt: float,
    ) -> float:
        dt_value = self._validate_dt(dt)
        self._validate_coordinate(source, "source")
        try:
            row, col = self._validate_coordinate(target, "target")
        except IndexError:
            return 0.0
        if not self.burnable_mask[row, col]:
            return 0.0

        state = getattr(self.landscape, "fire_state", None)
        if state is not None:
            state_array = np.asarray(state)
            if state_array.shape == self.shape:
                if state_array[row, col] != 0:
                    return 0.0

        result = self.calculate_spread_hazard(
            source,
            target,
            dt=dt_value,
        )
        probability = float(result["probability"])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("ignition probability must remain between 0 and 1")
        return probability

    def calculate_fireline_intensity_kw_m(
        self,
        cell: Sequence[int],
        effective_spread_rate_m_s: float,
        heat_content_kj_kg: float = DEFAULT_HEAT_CONTENT_KJ_KG,
    ) -> float:
        """Estimate Byram's fireline intensity I = H * w * R (kW/m).

        Default H=18,000 kJ/kg is a documented literature reference value for
        dry wildland fuel; uncalibrated prototype estimate.
        """
        row, col = self._validate_coordinate(cell, "cell")
        if not np.isfinite(effective_spread_rate_m_s) or effective_spread_rate_m_s <= 0:
            return 0.0
        fuel_load_kg_m2 = float(np.asarray(self.fuel_engine.remaining_fuel)[row, col])
        moisture = float(np.clip(np.asarray(self.fuel_engine.fuel_moisture)[row, col], 0.0, 1.0))
        effective_heat = max(0.0, float(heat_content_kj_kg)) * (1.0 - 0.5 * moisture)
        return float(max(0.0, effective_heat * fuel_load_kg_m2 * float(effective_spread_rate_m_s)))

    def calculate_spread_candidates(
        self,
        burning_cells: Iterable[Sequence[int]],
        dt: float,
        *,
        state_manager=None,
    ) -> dict[tuple[int, int], dict[str, object]]:
        dt_value = self._validate_dt(dt)
        state_array = None
        if state_manager is not None:
            state_array = np.asarray(state_manager.get_state())
            if state_array.shape != self.shape:
                raise ValueError("fire-state shape does not match landscape")
            burning_snapshot = set(
                (int(r), int(c))
                for r, c in np.argwhere(state_array == 1)
            )
        else:
            burning_snapshot = set()
            for point in burning_cells:
                if len(point) != 2:
                    raise ValueError("burning cells must contain (row, col)")
                coordinate = self._validate_coordinate(point, "burning cell")
                burning_snapshot.add(coordinate)

        remaining_fuel_array = np.asarray(self.fuel_engine.remaining_fuel)
        candidates: dict[tuple[int, int], dict[str, object]] = {}
        snapshots = {
            "wind": self.wind_engine.get_wind_snapshot(),
            "weather": self.weather_engine.get_weather_snapshot(),
        }

        for source in sorted(burning_snapshot):
            for row_offset, col_offset in self.NEIGHBOURS:
                target = (
                    source[0] + row_offset,
                    source[1] + col_offset,
                )
                if (
                    target[0] < 0
                    or target[0] >= self.shape[0]
                    or target[1] < 0
                    or target[1] >= self.shape[1]
                    or not self.burnable_mask[target]
                    or target in burning_snapshot
                ):
                    continue
                if state_array is not None and state_array[target] != 0:
                    continue
                if remaining_fuel_array[target] <= 0:
                    continue

                result = self.calculate_spread_hazard(
                    source,
                    target,
                    snapshots=snapshots,
                    dt=dt_value,
                )
                probability = float(result["probability"])
                if probability <= 0:
                    continue
                existing = candidates.get(target)
                if existing is None:
                    candidates[target] = {
                        "probability": probability,
                        "sources": [source],
                        "wind_factor": float(result["wind_factor"]),
                        "slope_factor": float(result["slope_factor"]),
                        "fuel_factor": float(result["fuel_factor"]),
                        "weather_factor": float(result["weather_factor"]),
                    }
                else:
                    old_probability = float(existing["probability"])
                    combined = 1.0 - (
                        (1.0 - old_probability) * (1.0 - probability)
                    )
                    existing["probability"] = float(
                        np.clip(combined, 0.0, 1.0)
                    )
                    existing_sources = existing["sources"]
                    existing_sources.append(source)
                    existing["sources"] = sorted(set(existing_sources))

        self._last_statistics["burning_source_count"] = len(
            burning_snapshot
        )
        self._last_statistics["candidate_count"] = len(candidates)
        if candidates:
            probabilities = [
                float(value["probability"])
                for value in candidates.values()
            ]
            wind_factors = [
                float(value["wind_factor"])
                for value in candidates.values()
            ]
            slope_factors = [
                float(value["slope_factor"])
                for value in candidates.values()
            ]
            self._last_statistics["average_ignition_probability"] = float(
                np.mean(probabilities)
            )
            self._last_statistics["maximum_ignition_probability"] = float(
                np.max(probabilities)
            )
            self._last_statistics["average_wind_factor"] = float(
                np.mean(wind_factors)
            )
            self._last_statistics["average_slope_factor"] = float(
                np.mean(slope_factors)
            )
            bins = (0.0, 0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 1.0)
            distribution: dict[str, int] = {}
            for lower, upper in zip(bins[:-1], bins[1:]):
                label = f"{lower:.2f}-{upper:.2f}"
                distribution[label] = int(sum(lower <= p < upper for p in probabilities))
            distribution["1.00"] = int(sum(p >= 1.0 for p in probabilities))
            self._last_statistics["probability_distribution"] = distribution
        else:
            self._last_statistics["average_ignition_probability"] = 0.0
            self._last_statistics["maximum_ignition_probability"] = 0.0
            self._last_statistics["average_wind_factor"] = 0.0
            self._last_statistics["average_slope_factor"] = 0.0
            self._last_statistics["probability_distribution"] = {}
        self._last_statistics["simulation_dt"] = dt_value
        return candidates

    def calculate_next_ignitions(
        self,
        burning_cells: Iterable[Sequence[int]],
        dt: float,
        *,
        state_manager=None,
    ) -> list[tuple[int, int]]:
        """Return synchronized stochastic ignition decisions without mutation."""
        candidates = self.calculate_spread_candidates(
            burning_cells,
            dt,
            state_manager=state_manager,
        )
        ignitions: list[tuple[int, int]] = []
        for target in sorted(candidates):
            probability = float(candidates[target]["probability"])
            if self._rng.random() < probability:
                ignitions.append(target)
        ignitions.sort()
        self._last_statistics["successful_ignition_count"] = len(ignitions)
        return ignitions

    def get_last_spread_statistics(self) -> dict[str, object]:
        return dict(self._last_statistics)

    def validate(self) -> bool:
        arrays = (
            ("is_burnable", self.burnable_mask),
            ("fuel_type", np.asarray(self.fuel_engine.fuel_type)),
            ("remaining_fuel", np.asarray(self.fuel_engine.remaining_fuel)),
            ("fuel_moisture", np.asarray(self.fuel_engine.fuel_moisture)),
            ("flammability", np.asarray(self.fuel_engine.flammability)),
        )
        for name, array in arrays:
            if array.shape != self.shape:
                raise ValueError(
                    f"{name} shape {array.shape} does not match landscape"
                )
        if not np.isfinite(self.cell_size_x) or self.cell_size_x <= 0:
            raise ValueError("horizontal cell size must be positive")
        if not np.isfinite(self.cell_size_y) or self.cell_size_y <= 0:
            raise ValueError("vertical cell size must be positive")
        for fuel_id, rate in self.spread_rates.items():
            if not np.isfinite(rate) or rate < 0:
                raise ValueError("spread rates must be finite and non-negative")
        for probability_name in (
            "average_ignition_probability",
            "maximum_ignition_probability",
        ):
            value = self._last_statistics[probability_name]
            if not 0 <= value <= 1:
                raise ValueError("probability statistics must remain in [0, 1]")
        return True
