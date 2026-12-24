from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np


class FuelEngine:
    """Prototype fuel-property and fuel-accounting model.

    All fuel loads are kg/m^2, moisture is a 0-1 fraction, durations are
    seconds, and consumption rates are kg/m^2/s. Defaults are clearly
    illustrative assumptions, not validated empirical fire-behaviour constants.
    """

    FUEL_NAMES = {
        0: "Non-fuel",
        1: "Grass",
        2: "Shrub",
        3: "Forest",
        4: "Sparse vegetation",
    }

    DEFAULT_FUEL_LOADS_KG_M2 = {
        0: 0.0,
        1: 0.35,
        2: 0.75,
        3: 1.25,
        4: 0.20,
    }

    DEFAULT_BASAL_FLAMMABILITY = {
        0: 0.0,
        1: 0.90,
        2: 0.75,
        3: 0.60,
        4: 0.55,
    }

    DEFAULT_LOAD_REFERENCES_KG_M2 = {
        0: 0.0,
        1: 0.35,
        2: 0.75,
        3: 1.25,
        4: 0.20,
    }

    DEFAULT_CONSUMPTION_RATES_KG_M2_S = {
        0: 0.0,
        1: 0.035,
        2: 0.025,
        3: 0.018,
        4: 0.020,
    }

    DEFAULT_BURN_DURATION_SECONDS = {
        0: 0.0,
        1: 30.0,
        2: 75.0,
        3: 120.0,
        4: 45.0,
    }

    def __init__(
        self,
        fuel_type: Optional[np.ndarray] = None,
        fuel_load: Optional[np.ndarray] = None,
        fuel_moisture: Optional[np.ndarray] = None,
        is_burnable: Optional[np.ndarray] = None,
        *,
        shape: Optional[tuple[int, int] | list[int]] = None,
        fuel_parameters: Optional[Mapping[int, Mapping[str, float]]] = None,
        drying_rate_per_second: float = 0.0008,
        rainfall_moisture_coefficient: float = 0.012,
        moisture_retention: float = 0.75,
        **legacy_options: object,
    ) -> None:
        if "fuel_types" in legacy_options:
            if fuel_type is not None:
                raise ValueError("provide only one of fuel_type and fuel_types")
            fuel_type = legacy_options["fuel_types"]  # type: ignore[assignment]
        if "fuel_types_array" in legacy_options:
            if fuel_type is not None:
                raise ValueError("provide only one of fuel_type and fuel_types_array")
            fuel_type = legacy_options["fuel_types_array"]  # type: ignore[assignment]
        if "initial_moisture" in legacy_options:
            if fuel_moisture is not None:
                raise ValueError(
                    "provide only one of fuel_moisture and initial_moisture"
                )
            fuel_moisture = legacy_options["initial_moisture"]  # type: ignore[assignment]
        unknown_options = set(legacy_options) - {
            "fuel_types",
            "fuel_types_array",
            "initial_moisture",
        }
        if unknown_options:
            raise ValueError(
                f"unknown constructor option(s): {', '.join(sorted(unknown_options))}"
            )

        if fuel_type is None:
            if shape is None:
                raise ValueError("provide fuel_type or a grid shape")
            if (
                not isinstance(shape, (tuple, list))
                or len(shape) != 2
                or any(
                    not isinstance(value, (int, np.integer))
                    or isinstance(value, bool)
                    or value <= 0
                    for value in shape
                )
            ):
                raise ValueError("shape must contain two positive integers")
            inferred_shape = (int(shape[0]), int(shape[1]))
            type_array = np.zeros(inferred_shape, dtype=np.uint8)
        else:
            type_array = np.asarray(fuel_type)
            if type_array.ndim != 2:
                raise ValueError("fuel_type must be a 2D array")
            inferred_shape = type_array.shape
            if not np.issubdtype(type_array.dtype, np.integer):
                raise ValueError("fuel_type must contain integer classification values")
            if np.any(type_array < 0) or np.any(type_array > 4):
                raise ValueError("fuel_type classifications must be between 0 and 4")
            type_array = type_array.astype(np.uint8)

        if is_burnable is None:
            burnable = type_array != 0
        else:
            burnable = np.asarray(is_burnable)
            if burnable.shape != inferred_shape:
                raise ValueError("is_burnable shape does not match fuel_type")
            if burnable.dtype != np.bool_:
                if not np.all(np.isin(burnable, (0, 1))):
                    raise ValueError("is_burnable must contain boolean values")
                burnable = burnable.astype(np.bool_)
            else:
                burnable = burnable.copy()

        if np.any(burnable & (type_array == 0)):
            raise ValueError("non-fuel cells cannot be marked burnable")
        if np.any(~burnable & (type_array != 0)):
            raise ValueError("non-zero fuel classifications must be burnable")

        if fuel_load is None:
            load_array = np.zeros(inferred_shape, dtype=np.float32)
            for fuel_id, load in self.DEFAULT_FUEL_LOADS_KG_M2.items():
                load_array[type_array == fuel_id] = load
        else:
            load_array = np.asarray(fuel_load)
            if load_array.shape != inferred_shape:
                raise ValueError("fuel_load shape does not match fuel_type")
            if not np.issubdtype(load_array.dtype, np.number):
                raise ValueError("fuel_load must contain numeric values")
            load_array = load_array.astype(np.float32)

        if np.any(~np.isfinite(load_array)) or np.any(load_array < 0):
            raise ValueError("fuel_load must contain finite, non-negative values")
        if np.any(load_array[type_array == 0] != 0):
            raise ValueError("non-fuel cells must have zero fuel load")

        if fuel_moisture is None:
            moisture_array = np.zeros(inferred_shape, dtype=np.float32)
        else:
            moisture_array = np.asarray(fuel_moisture)
            if moisture_array.shape != inferred_shape:
                raise ValueError("fuel_moisture shape does not match fuel_type")
            if not np.issubdtype(moisture_array.dtype, np.number):
                raise ValueError("fuel_moisture must contain numeric values")
            moisture_array = moisture_array.astype(np.float32)
        if np.any(~np.isfinite(moisture_array)):
            raise ValueError("fuel_moisture must contain finite values")
        if np.any((moisture_array < 0) | (moisture_array > 1)):
            raise ValueError("fuel_moisture must remain between 0 and 1")

        if not np.isfinite(drying_rate_per_second) or drying_rate_per_second < 0:
            raise ValueError("drying_rate_per_second must be non-negative")
        if (
            not np.isfinite(rainfall_moisture_coefficient)
            or rainfall_moisture_coefficient < 0
        ):
            raise ValueError("rainfall_moisture_coefficient must be non-negative")
        if not np.isfinite(moisture_retention) or not (
            0 <= moisture_retention <= 1
        ):
            raise ValueError("moisture_retention must be between 0 and 1")

        self.shape = inferred_shape
        self.fuel_type = type_array.copy()
        self.is_burnable = burnable.copy()
        self.initial_fuel = load_array.copy()
        self.remaining_fuel = load_array.copy()
        self.consumed_fuel = np.zeros(inferred_shape, dtype=np.float32)
        self.fuel_moisture = moisture_array.copy()
        self.drying_rate_per_second = float(drying_rate_per_second)
        self.rainfall_moisture_coefficient = float(
            rainfall_moisture_coefficient
        )
        self.moisture_retention = float(moisture_retention)

        self.baseline_flammability = dict(self.DEFAULT_BASAL_FLAMMABILITY)
        self.load_references = dict(self.DEFAULT_LOAD_REFERENCES_KG_M2)
        self.consumption_rates = dict(self.DEFAULT_CONSUMPTION_RATES_KG_M2_S)
        self.burn_duration_defaults = dict(
            self.DEFAULT_BURN_DURATION_SECONDS
        )
        if fuel_parameters is not None:
            self._apply_fuel_parameters(fuel_parameters)

        self.fuel_load = self.calculate_fuel_load()
        self.flammability = self.calculate_flammability()
        self.burn_duration = self.estimate_burn_duration()
        self.validate()

    def _apply_fuel_parameters(
        self, parameters: Mapping[int, Mapping[str, float]]
    ) -> None:
        valid_keys = {
            "fuel_load",
            "load_reference",
            "flammability",
            "consumption_rate",
            "burn_duration",
        }
        for fuel_id, values in parameters.items():
            if fuel_id not in self.FUEL_NAMES:
                raise ValueError(f"invalid fuel type key: {fuel_id}")
            if not isinstance(values, Mapping):
                raise ValueError("fuel parameters must be mappings")
            unknown = set(values) - valid_keys
            if unknown:
                raise ValueError(
                    f"unknown fuel parameter(s): {', '.join(sorted(unknown))}"
                )
            for name, value in values.items():
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f"{name} must be finite and non-negative")
            if "fuel_load" in values:
                mask = self.fuel_type == fuel_id
                self.initial_fuel[mask] = np.float32(values["fuel_load"])
                self.remaining_fuel[mask] = np.float32(values["fuel_load"])
                if fuel_id == 0 and values["fuel_load"] != 0:
                    raise ValueError("non-fuel fuel_load must be zero")
            if "flammability" in values:
                if values["flammability"] > 1:
                    raise ValueError("baseline flammability must be within 0 to 1")
                self.baseline_flammability[fuel_id] = float(
                    values["flammability"]
                )
            if "load_reference" in values:
                self.load_references[fuel_id] = float(values["load_reference"])
            if "consumption_rate" in values:
                self.consumption_rates[fuel_id] = float(
                    values["consumption_rate"]
                )
            if "burn_duration" in values:
                if fuel_id != 0 and values["burn_duration"] <= 0:
                    raise ValueError(
                        "burn duration must be positive for burnable fuel"
                    )
                self.burn_duration_defaults[fuel_id] = float(
                    values["burn_duration"]
                )

    def calculate_fuel_load(self) -> np.ndarray:
        """Return per-cell available initial fuel load in kg/m^2."""
        load = self.initial_fuel.copy()
        load[~self.is_burnable] = 0
        load[self.fuel_type == 0] = 0
        self.initial_fuel = load
        self.fuel_load = load.copy()
        if np.any(self.remaining_fuel > load):
            self.remaining_fuel = load.copy()
            self.consumed_fuel.fill(0)
        return load.copy()

    def calculate_fuel_moisture(self) -> np.ndarray:
        """Return a safe copy of the current fuel moisture fraction."""
        self.validate_moisture()
        return self.fuel_moisture.copy()

    def validate_moisture(self) -> bool:
        if self.fuel_moisture.shape != self.shape:
            raise ValueError("fuel_moisture shape does not match grid")
        if np.any(~np.isfinite(self.fuel_moisture)):
            raise ValueError("fuel_moisture contains non-finite values")
        if np.any((self.fuel_moisture < 0) | (self.fuel_moisture > 1)):
            raise ValueError("fuel_moisture must remain between 0 and 1")
        return True

    def update_moisture(
        self,
        dt: float,
        temperature: Optional[Union[float, np.ndarray]] = None,
        relative_humidity: Optional[Union[float, np.ndarray]] = None,
    ) -> np.ndarray:
        """Apply a simplified equilibrium-moisture drying or wetting response.

        This is not a full fuel-moisture physics model. Temperature and relative
        humidity affect a configurable equilibrium target; they do not replace
        fuel moisture with atmospheric humidity.
        """
        if not np.isscalar(dt) or isinstance(dt, bool):
            raise ValueError("dt must be a finite non-negative number")
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value < 0:
            raise ValueError("dt must be finite and non-negative")
        if dt_value == 0:
            return self.calculate_fuel_moisture()

        current = self.fuel_moisture.astype(np.float64)
        if relative_humidity is None:
            humidity = np.full(self.shape, 0.5, dtype=np.float64)
        else:
            humidity = np.asarray(relative_humidity, dtype=np.float64)
            if humidity.ndim == 0:
                humidity = np.full(self.shape, float(humidity), dtype=np.float64)
            if humidity.shape != self.shape:
                raise ValueError("relative_humidity shape does not match grid")
            if np.any(~np.isfinite(humidity)):
                raise ValueError("relative_humidity must contain finite values")
            humidity = np.clip(humidity, 0.0, 1.0)

        if temperature is None:
            temperature_array = np.full(
                self.shape, 20.0, dtype=np.float64
            )
        else:
            temperature_array = np.asarray(temperature, dtype=np.float64)
            if temperature_array.ndim == 0:
                temperature_array = np.full(
                    self.shape,
                    float(temperature_array),
                    dtype=np.float64,
                )
            if temperature_array.shape != self.shape:
                raise ValueError("temperature shape does not match grid")
            if np.any(~np.isfinite(temperature_array)):
                raise ValueError("temperature must contain finite values")

        # Prototype equilibrium trend: humidity raises the target and hotter,
        # drier conditions lower it. The constants are model assumptions.
        target = 0.08 + 0.55 * humidity - 0.0015 * (
            temperature_array - 20.0
        )
        target = np.clip(target, 0.02, 0.95)
        retention_factor = 0.5 + 0.5 * self.moisture_retention
        step = retention_factor * self.drying_rate_per_second * dt_value
        step = np.clip(step, 0.0, 1.0)
        updated = current + step * (target - current)
        updated[~self.is_burnable] = 0.0
        self.fuel_moisture = np.clip(updated, 0.0, 1.0).astype(np.float32)
        self.flammability = self.calculate_flammability()
        self.burn_duration = self.estimate_burn_duration()
        self.validate_moisture()
        return self.calculate_fuel_moisture()

    def apply_rainfall(
        self,
        rainfall: Union[float, np.ndarray],
        dt: float = 1.0,
    ) -> np.ndarray:
        """Increase fuel moisture after rainfall in millimetres."""
        if not np.isscalar(dt) or isinstance(dt, bool):
            raise ValueError("dt must be a finite non-negative number")
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value < 0:
            raise ValueError("dt must be finite and non-negative")

        rain = np.asarray(rainfall, dtype=np.float64)
        if rain.ndim == 0:
            rain = np.full(self.shape, float(rain), dtype=np.float64)
        if rain.shape != self.shape:
            raise ValueError("rainfall shape does not match grid")
        if np.any(~np.isfinite(rain)) or np.any(rain < 0):
            raise ValueError("rainfall must contain finite, non-negative values")

        increase = 1.0 - np.exp(
            -self.rainfall_moisture_coefficient
            * rain
            * dt_value
            * (0.5 + 0.5 * self.moisture_retention)
        )
        capacity = 1.0 - self.fuel_moisture.astype(np.float64)
        updated = self.fuel_moisture.astype(np.float64) + increase * capacity
        updated[~self.is_burnable] = 0.0
        self.fuel_moisture = np.clip(updated, 0.0, 1.0).astype(np.float32)
        self.flammability = self.calculate_flammability()
        self.burn_duration = self.estimate_burn_duration()
        self.validate_moisture()
        return self.calculate_fuel_moisture()

    def calculate_flammability(self) -> np.ndarray:
        """Return dimensionless 0-1 flammability index, not ignition probability."""
        load_factors = np.zeros(self.shape, dtype=np.float32)
        baseline = np.zeros(self.shape, dtype=np.float32)
        for fuel_id in range(5):
            mask = self.fuel_type == fuel_id
            reference = self.load_references[fuel_id]
            if reference > 0:
                load_factors[mask] = np.minimum(
                    self.remaining_fuel[mask] / np.float32(reference),
                    1.0,
                )
            baseline[mask] = self.baseline_flammability[fuel_id]

        moisture_factor = (1.0 - self.fuel_moisture) ** 1.5
        availability = self.is_burnable.astype(np.float32)
        flammability = (
            baseline * load_factors * moisture_factor * availability
        )
        flammability = np.clip(flammability, 0.0, 1.0)
        flammability[~self.is_burnable] = 0.0
        flammability[self.remaining_fuel <= 0] = 0.0
        self.flammability = flammability.astype(np.float32)
        return self.flammability.copy()

    def consume_fuel(
        self,
        burning_mask: Optional[Union[np.ndarray, float]] = None,
        dt: float = 1.0,
        *,
        consumption_fraction: Optional[float] = None,
        consumption_rate: Optional[Union[float, np.ndarray]] = None,
        amount: Optional[Union[float, np.ndarray]] = None,
        fire_state_manager: Optional[object] = None,
        **legacy_options: object,
    ) -> np.ndarray:
        """Consume fuel only from the supplied active-burning cells."""
        if burning_mask is None and fire_state_manager is not None:
            get_mask = getattr(fire_state_manager, "get_burning_mask", None)
            if not callable(get_mask):
                raise ValueError(
                    "fire_state_manager must provide get_burning_mask()"
                )
            burning_mask = get_mask()
        if "burning_mask" in legacy_options:
            if burning_mask is not None:
                raise ValueError("duplicate burning_mask argument")
            burning_mask = legacy_options["burning_mask"]  # type: ignore[assignment]
        unknown = set(legacy_options) - {"burning_mask"}
        if unknown:
            raise ValueError(
                f"unknown consumption option(s): {', '.join(sorted(unknown))}"
            )

        if amount is not None:
            amount_array = np.asarray(amount, dtype=np.float32)
            if amount_array.ndim == 0:
                amount_array = np.full(
                    self.shape, float(amount_array), dtype=np.float32
                )
            if amount_array.shape != self.shape:
                raise ValueError("amount shape does not match grid")
            if np.any(~np.isfinite(amount_array)) or np.any(amount_array < 0):
                raise ValueError("consumption amount must be finite and non-negative")
            mask = np.ones(self.shape, dtype=bool) if burning_mask is None else np.asarray(burning_mask, dtype=bool)
        else:
            if not np.isscalar(dt) or isinstance(dt, bool):
                raise ValueError("dt must be finite and non-negative")
            dt_value = float(dt)
            if not np.isfinite(dt_value) or dt_value < 0:
                raise ValueError("dt must be finite and non-negative")

            if burning_mask is None:
                mask = np.zeros(self.shape, dtype=bool)
            elif np.isscalar(burning_mask):
                fraction = float(burning_mask)
                if not np.isfinite(fraction) or fraction < 0 or fraction > 1:
                    raise ValueError("scalar burning fraction must be between 0 and 1")
                mask = self.is_burnable & (fraction > 0)
                amount_array = np.full(
                    self.shape,
                    fraction,
                    dtype=np.float32,
                )
                amount_array *= self.initial_fuel
            else:
                mask = np.asarray(burning_mask)
                if mask.shape != self.shape:
                    raise ValueError("burning_mask shape does not match grid")
                if mask.dtype != np.bool_:
                    if not np.all(np.isin(mask, (0, 1))):
                        raise ValueError("burning_mask must contain boolean values")
                    mask = mask.astype(np.bool_)

            if amount is None and not (
                np.isscalar(burning_mask)
                if burning_mask is not None
                else False
            ):
                if consumption_rate is None:
                    rate_array = np.zeros(self.shape, dtype=np.float32)
                    for fuel_id, rate in self.consumption_rates.items():
                        rate_array[self.fuel_type == fuel_id] = rate
                else:
                    rate_array = np.asarray(consumption_rate, dtype=np.float32)
                    if rate_array.ndim == 0:
                        rate_array = np.full(
                            self.shape,
                            float(rate_array),
                            dtype=np.float32,
                        )
                    if rate_array.shape != self.shape:
                        raise ValueError(
                            "consumption_rate shape does not match grid"
                        )
                    if np.any(~np.isfinite(rate_array)) or np.any(rate_array < 0):
                        raise ValueError(
                            "consumption_rate must contain finite, non-negative values"
                        )
                amount_array = rate_array * np.float32(dt_value)

        mask &= self.is_burnable
        if consumption_fraction is not None:
            if (
                not np.isfinite(consumption_fraction)
                or consumption_fraction < 0
                or consumption_fraction > 1
            ):
                raise ValueError("consumption_fraction must be between 0 and 1")
            amount_array = (
                consumption_fraction * self.remaining_fuel
            ).astype(np.float32)

        if np.any(~np.isfinite(amount_array)) or np.any(amount_array < 0):
            raise ValueError("consumption amount must be finite and non-negative")
        amount_array = np.minimum(amount_array, self.remaining_fuel)
        consumed = amount_array * mask.astype(np.float32)
        consumed[~self.is_burnable] = 0
        consumed[self.fuel_type == 0] = 0
        self.remaining_fuel = np.maximum(
            self.remaining_fuel - consumed, 0
        ).astype(np.float32)
        self.consumed_fuel = (
            self.initial_fuel - self.remaining_fuel
        ).astype(np.float32)
        self.flammability = self.calculate_flammability()
        self.burn_duration = self.estimate_burn_duration()
        self.validate()
        return consumed.copy()

    def estimate_burn_duration(self) -> np.ndarray:
        """Prototype fuel/moisture-dependent burn-duration estimate in seconds."""
        duration = np.zeros(self.shape, dtype=np.float32)
        for fuel_id in range(5):
            mask = self.fuel_type == fuel_id
            base_duration = self.burn_duration_defaults[fuel_id]
            moisture_factor = 1.0 + 1.5 * self.fuel_moisture[mask]
            load_reference = self.load_references[fuel_id]
            if load_reference > 0:
                load_factor = np.clip(
                    self.remaining_fuel[mask] / np.float32(load_reference),
                    0.25,
                    2.0,
                )
                load_factor = np.where(
                    self.remaining_fuel[mask] <= 0,
                    0.0,
                    load_factor,
                ).astype(np.float32)
            else:
                load_factor = np.ones(
                    np.count_nonzero(mask), dtype=np.float32
                )
            duration[mask] = np.float32(base_duration) * moisture_factor * load_factor

        duration[~self.is_burnable] = 0.0
        duration[self.fuel_type == 0] = 0.0
        duration[self.remaining_fuel <= 0] = 0.0
        duration[self.initial_fuel <= 0] = 0.0
        self.burn_duration = duration.astype(np.float32)
        return self.burn_duration.copy()

    def get_remaining_fuel(self) -> np.ndarray:
        return self.remaining_fuel.copy()

    def get_consumed_fuel(self) -> np.ndarray:
        return self.consumed_fuel.copy()

    def get_fuel_consumption_ratio(self) -> np.ndarray:
        ratio = np.zeros(self.shape, dtype=np.float32)
        mask = self.initial_fuel > 0
        ratio[mask] = self.consumed_fuel[mask] / self.initial_fuel[mask]
        return np.clip(ratio, 0.0, 1.0).astype(np.float32)

    def validate(self) -> bool:
        arrays = (
            ("fuel_type", self.fuel_type),
            ("fuel_load", self.initial_fuel),
            ("fuel_moisture", self.fuel_moisture),
            ("flammability", self.flammability),
            ("remaining_fuel", self.remaining_fuel),
            ("consumed_fuel", self.consumed_fuel),
            ("burn_duration", self.burn_duration),
            ("is_burnable", self.is_burnable),
        )
        for name, array in arrays:
            if array.shape != self.shape:
                raise ValueError(f"{name} shape does not match grid")

        if not np.issubdtype(self.fuel_type.dtype, np.integer):
            raise ValueError("fuel_type must contain integer values")
        if np.any((self.fuel_type < 0) | (self.fuel_type > 4)):
            raise ValueError("fuel_type classifications must be between 0 and 4")
        if np.any(~np.isfinite(self.initial_fuel)) or np.any(
            self.initial_fuel < 0
        ):
            raise ValueError("fuel_load contains invalid values")
        if np.any(self.initial_fuel[self.fuel_type == 0] != 0):
            raise ValueError("non-fuel cells must have zero fuel load")
        if np.any(~np.isfinite(self.remaining_fuel)) or np.any(
            self.remaining_fuel < 0
        ):
            raise ValueError("remaining_fuel contains invalid values")
        if np.any(~np.isfinite(self.consumed_fuel)) or np.any(
            self.consumed_fuel < 0
        ):
            raise ValueError("consumed_fuel contains invalid values")
        if np.any(
            np.abs(
                self.initial_fuel
                - (self.remaining_fuel + self.consumed_fuel)
            )
            > 1e-5
        ):
            raise ValueError("fuel accounting invariant is violated")
        if np.any((self.remaining_fuel > self.initial_fuel)):
            raise ValueError("remaining fuel cannot exceed initial fuel")
        if np.any((self.consumed_fuel > self.initial_fuel)):
            raise ValueError("consumed fuel cannot exceed initial fuel")
        self.validate_moisture()
        if np.any((self.flammability < 0) | (self.flammability > 1)):
            raise ValueError("flammability must remain between 0 and 1")
        if np.any(self.flammability[~self.is_burnable] != 0):
            raise ValueError("non-fuel cells must have zero flammability")
        if np.any(~np.isfinite(self.burn_duration)):
            raise ValueError("burn_duration contains non-finite values")
        active_fuel = self.is_burnable & (self.remaining_fuel > 0)
        if np.any((self.burn_duration[active_fuel] <= 0)):
            raise ValueError(
                "burnable cells with remaining fuel must have positive burn duration"
            )
        if np.any(self.burn_duration[~self.is_burnable] != 0):
            raise ValueError("non-fuel cells must have zero burn duration")
        return True

    def export(self, output_dir: Union[str, Path]) -> dict[str, str]:
        """Export fuel arrays and model assumptions to JSON metadata."""
        self.calculate_flammability()
        self.estimate_burn_duration()
        self.validate()

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        arrays = {
            "fuel_type": self.fuel_type,
            "fuel_load": self.initial_fuel,
            "fuel_moisture": self.fuel_moisture,
            "flammability": self.flammability,
            "remaining_fuel": self.remaining_fuel,
            "consumed_fuel": self.consumed_fuel,
            "burn_duration": self.burn_duration,
        }
        exported: dict[str, str] = {}
        for name, array in arrays.items():
            path = directory / f"{name}.npy"
            np.save(path, array)
            exported[name] = str(path)

        metadata = {
            "grid": {"rows": self.shape[0], "cols": self.shape[1]},
            "fuel_classification": self.FUEL_NAMES,
            "fuel_load_unit": "kg/m^2",
            "fuel_moisture_unit": "fraction from 0 to 1",
            "flammability_model": "baseline_flammability * load_fraction * (1-moisture)^1.5 * burnable",
            "flammability_status": "dimensionless prototype index, not ignition probability",
            "fuel_load_defaults": self.DEFAULT_FUEL_LOADS_KG_M2,
            "baseline_flammability": self.baseline_flammability,
            "load_references_kg_m2": self.load_references,
            "consumption_parameters": self.consumption_rates,
            "consumption_unit": "kg/m^2/s",
            "burn_duration_defaults_seconds": self.burn_duration_defaults,
            "burn_duration_status": "prototype estimates, not calibrated empirical constants",
            "drying_rate_per_second": self.drying_rate_per_second,
            "rainfall_moisture_coefficient": self.rainfall_moisture_coefficient,
            "moisture_retention": self.moisture_retention,
            "model_limitations": [
                "Moisture is a simplified equilibrium response, not full fuel physics.",
                "Atmospheric humidity is not a direct replacement for fuel moisture.",
                "Flammability is an index, not an ignition probability.",
                "Fuel load and duration defaults are prototype assumptions.",
            ],
        }
        metadata_path = directory / "fuel_metadata.json"
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        exported["metadata"] = str(metadata_path)
        return exported
