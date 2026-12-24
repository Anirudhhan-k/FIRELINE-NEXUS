from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Mapping, Optional, Union

import numpy as np


class WeatherEngine:
    """Reproducible, time-dependent prototype weather conditions.

    Units:
        - temperature: degrees Celsius
        - humidity: relative-humidity percentage, 0-100
        - rainfall: mm/hour
        - time: seconds

    This is a simplified configurable model, not a meteorologically validated
    forecast. Relative humidity is deliberately independent from fuel moisture.
    """

    SCENARIOS: dict[str, dict[str, float | dict[str, float]]] = {
        "NORMAL": {
            "temperature": 25.0,
            "humidity": 50.0,
            "rainfall": 0.0,
            "temperature_trend": 0.0001,
            "humidity_trend": -0.00015,
            "rainfall_start": 10800.0,
            "rainfall_duration": 0.0,
            "rainfall_intensity": 0.0,
            "stochastic_scale": 0.15,
        },
        "HOT_DRY": {
            "temperature": 35.0,
            "humidity": 20.0,
            "rainfall": 0.0,
            "temperature_trend": 0.00018,
            "humidity_trend": -0.00012,
            "rainfall_start": 0.0,
            "rainfall_duration": 0.0,
            "rainfall_intensity": 0.0,
            "stochastic_scale": 0.25,
        },
        "HUMID": {
            "temperature": 22.0,
            "humidity": 80.0,
            "rainfall": 0.0,
            "temperature_trend": -0.00004,
            "humidity_trend": 0.00010,
            "rainfall_start": 1800.0,
            "rainfall_duration": 1800.0,
            "rainfall_intensity": 1.5,
            "stochastic_scale": 0.15,
        },
        "RAINY": {
            "temperature": 20.0,
            "humidity": 75.0,
            "rainfall": 4.0,
            "temperature_trend": -0.00006,
            "humidity_trend": 0.00008,
            "rainfall_start": 0.0,
            "rainfall_duration": 21600.0,
            "rainfall_intensity": 4.0,
            "stochastic_scale": 0.20,
        },
        "EXTREME_DRY": {
            "temperature": 42.0,
            "humidity": 10.0,
            "rainfall": 0.0,
            "temperature_trend": 0.00025,
            "humidity_trend": -0.00018,
            "rainfall_start": 0.0,
            "rainfall_duration": 0.0,
            "rainfall_intensity": 0.0,
            "stochastic_scale": 0.35,
        },
    }

    def __init__(
        self,
        initial_temperature: float = 25.0,
        initial_humidity: float = 50.0,
        initial_rainfall: float = 0.0,
        random_seed: Optional[int] = None,
        *,
        stochastic_variation: bool = False,
        stochastic_scale: float = 0.25,
        scenario: str = "NORMAL",
    ) -> None:
        custom_temperature = self._validate_temperature(initial_temperature)
        custom_humidity = self._validate_humidity(initial_humidity)
        custom_rainfall = self._validate_rainfall(initial_rainfall)
        self.initial_temperature = custom_temperature
        self.initial_humidity = custom_humidity
        self.initial_rainfall = custom_rainfall

        if random_seed is not None and (
            isinstance(random_seed, bool)
            or not isinstance(random_seed, (int, np.integer))
        ):
            raise ValueError("random_seed must be an integer or None")
        if random_seed is not None and random_seed < 0:
            raise ValueError("random_seed must be non-negative")
        if not isinstance(stochastic_variation, bool):
            raise ValueError("stochastic_variation must be boolean")
        if (
            not np.isfinite(stochastic_scale)
            or isinstance(stochastic_scale, bool)
            or stochastic_scale < 0
        ):
            raise ValueError(
                "stochastic_scale must be a finite non-negative number"
            )

        self.random_seed = None if random_seed is None else int(random_seed)
        self._rng = np.random.default_rng(self.random_seed)
        self.stochastic_variation = stochastic_variation
        self.stochastic_scale = float(stochastic_scale)
        self.temperature = self.initial_temperature
        self.humidity = self.initial_humidity
        self.rainfall = self.initial_rainfall
        self.simulation_time = 0.0
        self.weather_scenario = "NORMAL"
        self.weather_status = "INITIALIZED"
        self._profile: Optional[list[dict[str, float]]] = None
        self.history: list[dict[str, float | str]] = []

        self.set_weather_scenario(scenario)
        custom_initials_used = (
            custom_temperature != 25.0
            or custom_humidity != 50.0
            or custom_rainfall != 0.0
        )
        if scenario.upper() == "NORMAL" or custom_initials_used:
            self.initial_temperature = custom_temperature
            self.initial_humidity = custom_humidity
            self.initial_rainfall = custom_rainfall
        self.initialize_weather()

    @staticmethod
    def _validate_temperature(value: object) -> float:
        if isinstance(value, bool) or not np.isscalar(value):
            raise ValueError("temperature must be a finite number")
        temperature = float(value)
        if not np.isfinite(temperature):
            raise ValueError("temperature must be finite")
        if temperature < -100.0 or temperature > 100.0:
            raise ValueError("temperature must remain between -100 and 100 deg C")
        return temperature

    @staticmethod
    def _validate_humidity(value: object) -> float:
        if isinstance(value, bool) or not np.isscalar(value):
            raise ValueError("humidity must be a finite number")
        humidity = float(value)
        if not np.isfinite(humidity) or humidity < 0 or humidity > 100:
            raise ValueError("humidity must remain between 0 and 100 percent")
        return humidity

    @staticmethod
    def _validate_rainfall(value: object) -> float:
        if isinstance(value, bool) or not np.isscalar(value):
            raise ValueError("rainfall must be a finite number")
        rainfall = float(value)
        if not np.isfinite(rainfall) or rainfall < 0:
            raise ValueError("rainfall must be a finite non-negative mm/hour")
        return rainfall

    def initialize_weather(self) -> None:
        """Initialize weather at simulation time zero and reset its history."""
        self.temperature = self.initial_temperature
        self.humidity = self.initial_humidity
        self.rainfall = self.initial_rainfall
        self.simulation_time = 0.0
        self.weather_status = "INITIALIZED"
        self.history = []
        self.history.append(
            {
                "simulation_time_seconds": 0.0,
                "temperature_c": self.temperature,
                "relative_humidity_percent": self.humidity,
                "rainfall_mm_per_hour": self.rainfall,
                "weather_scenario": self.weather_scenario,
                "weather_status": self.weather_status,
            }
        )
        self.validate()

    def set_weather_scenario(self, scenario: str) -> None:
        """Select a named prototype scenario and reset to its initial values."""
        if not isinstance(scenario, str):
            raise ValueError("scenario must be a string")
        key = scenario.upper()
        if key not in self.SCENARIOS:
            raise ValueError(
                f"unknown weather scenario: {scenario}. "
                f"Choose from {sorted(self.SCENARIOS)}"
            )

        config = self.SCENARIOS[key]
        temperature = float(config["temperature"])
        humidity = float(config["humidity"])
        rainfall = float(config["rainfall"])
        self.weather_scenario = key
        self.weather_status = f"SCENARIO_{key}"
        self.initial_temperature = temperature
        self.initial_humidity = humidity
        self.initial_rainfall = rainfall
        self.temperature = temperature
        self.humidity = humidity
        self.rainfall = rainfall
        self.simulation_time = 0.0
        self._profile = None

        config_scale = float(config["stochastic_scale"])
        if not self.stochastic_variation:
            self.stochastic_scale = config_scale * 0.0
        else:
            self.stochastic_scale = config_scale

        self.initialize_weather()

    def apply_weather_profile(
        self, profile: Iterable[Mapping[str, object]]
    ) -> None:
        """Apply a strictly increasing time profile and interpolate linearly."""
        if isinstance(profile, (str, bytes, Mapping)):
            raise ValueError("weather profile must be a sequence of mappings")
        entries = list(profile)
        if not entries:
            raise ValueError("weather profile cannot be empty")

        normalized: list[dict[str, float]] = []
        previous_time = -1.0
        for index, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"profile entry {index} must be a mapping")
            required = {"time", "temperature", "humidity", "rainfall"}
            missing = required - set(entry)
            if missing:
                raise ValueError(
                    f"profile entry {index} missing fields: {sorted(missing)}"
                )
            time_value = entry["time"]
            if isinstance(time_value, bool) or not np.isscalar(time_value):
                raise ValueError("profile time must be a finite number")
            time_seconds = float(time_value)
            if (
                not np.isfinite(time_seconds)
                or time_seconds < 0
                or time_seconds <= previous_time
            ):
                raise ValueError(
                    "profile timestamps must be finite, non-negative and increasing"
                )
            temperature = self._validate_temperature(entry["temperature"])
            humidity = self._validate_humidity(entry["humidity"])
            rainfall = self._validate_rainfall(entry["rainfall"])
            normalized.append(
                {
                    "time": time_seconds,
                    "temperature": temperature,
                    "humidity": humidity,
                    "rainfall": rainfall,
                }
            )
            previous_time = time_seconds

        self._profile = normalized
        self.weather_scenario = "PROFILE"
        self.weather_status = "PROFILE"
        self.simulation_time = 0.0
        first = normalized[0]
        self.initial_temperature = first["temperature"]
        self.initial_humidity = first["humidity"]
        self.initial_rainfall = first["rainfall"]
        self.temperature = first["temperature"]
        self.humidity = first["humidity"]
        self.rainfall = first["rainfall"]
        self.history = [
            {
                "simulation_time_seconds": 0.0,
                "temperature_c": self.temperature,
                "relative_humidity_percent": self.humidity,
                "rainfall_mm_per_hour": self.rainfall,
                "weather_scenario": self.weather_scenario,
                "weather_status": self.weather_status,
            }
        ]

    def update_weather(self, dt: float, simulation_time: float) -> dict[str, object]:
        """Advance weather; dt is a positive update interval in seconds."""
        if isinstance(dt, bool) or not np.isscalar(dt):
            raise ValueError("dt must be a finite positive number")
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value <= 0:
            raise ValueError("dt must be finite and positive")
        if isinstance(simulation_time, bool) or not np.isscalar(
            simulation_time
        ):
            raise ValueError("simulation_time must be a finite non-negative number")
        time_value = float(simulation_time)
        if not np.isfinite(time_value) or time_value < 0:
            raise ValueError(
                "simulation_time must be finite and non-negative"
            )
        if time_value < self.simulation_time:
            raise ValueError(
                "simulation_time cannot move backwards"
            )
        if abs(time_value - (self.simulation_time + dt_value)) > 1e-6:
            raise ValueError(
                "simulation_time must equal the previous time plus dt"
            )

        self.simulation_time = time_value

        if self._profile is not None:
            self._update_from_profile()
        else:
            self._update_scenario()

        self.weather_status = "UPDATED"
        self.validate()
        snapshot = self.get_weather_snapshot()
        self.history.append(
            {
                "simulation_time_seconds": float(snapshot["simulation_time"]),
                "temperature_c": float(snapshot["temperature"]),
                "relative_humidity_percent": float(snapshot["humidity"]),
                "rainfall_mm_per_hour": float(snapshot["rainfall"]),
                "weather_scenario": str(snapshot["scenario"]),
                "weather_status": str(snapshot["status"]),
            }
        )
        return snapshot

    def _update_from_profile(self) -> None:
        assert self._profile is not None
        times = np.asarray([entry["time"] for entry in self._profile])
        temperatures = np.asarray(
            [entry["temperature"] for entry in self._profile]
        )
        humidities = np.asarray([entry["humidity"] for entry in self._profile])
        rainfalls = np.asarray([entry["rainfall"] for entry in self._profile])
        time_value = np.clip(self.simulation_time, times[0], times[-1])

        self.temperature = float(
            np.interp(time_value, times, temperatures)
        )
        self.humidity = float(np.interp(time_value, times, humidities))
        self.rainfall = float(np.interp(time_value, times, rainfalls))

    def _update_scenario(self) -> None:
        config = self.SCENARIOS[self.weather_scenario]
        target_temperature = float(config["temperature"])
        target_humidity = float(config["humidity"])

        elapsed_seconds = self.simulation_time
        seasonal_temperature = float(
            np.sin(elapsed_seconds / 3600.0 * np.pi / 6.0)
        )
        seasonal_humidity = float(
            np.cos(elapsed_seconds / 3600.0 * np.pi / 6.0)
        )

        temperature_trend = float(config["temperature_trend"]) * elapsed_seconds
        humidity_trend = float(config["humidity_trend"]) * elapsed_seconds
        temperature_target = (
            target_temperature
            + temperature_trend
            + 1.5 * seasonal_temperature
        )
        humidity_target = (
            target_humidity
            + humidity_trend
            + 5.0 * seasonal_humidity
        )

        relaxation = 1.0 - np.exp(
            -0.00008 * (elapsed_seconds / 3600.0 + 1.0)
        )
        self.temperature = (
            self.initial_temperature
            + relaxation * (temperature_target - self.initial_temperature)
        )
        self.humidity = (
            self.initial_humidity
            + relaxation * (humidity_target - self.initial_humidity)
        )

        rainfall_start = float(config["rainfall_start"])
        rainfall_duration = float(config["rainfall_duration"])
        rainfall_intensity = float(config["rainfall_intensity"])
        if (
            rainfall_duration > 0
            and rainfall_start <= elapsed_seconds
            <= rainfall_start + rainfall_duration
        ):
            self.rainfall = rainfall_intensity
        else:
            self.rainfall = 0.0

        if self.stochastic_variation:
            scale = min(self.stochastic_scale, 1.0)
            self.temperature += float(self._rng.normal(0.0, scale))
            self.humidity += float(self._rng.normal(0.0, 2.0 * scale))
            if self.rainfall > 0:
                self.rainfall += float(
                    max(0.0, self._rng.normal(0.0, 0.25 * scale))
                )
            else:
                self.rainfall = 0.0

        self.temperature = float(np.clip(self.temperature, -100.0, 100.0))
        self.humidity = float(np.clip(self.humidity, 0.0, 100.0))
        self.rainfall = float(max(0.0, self.rainfall))

    def get_temperature(self) -> float:
        return float(self.temperature)

    def get_humidity(self) -> float:
        return float(self.humidity)

    def get_rainfall(self) -> float:
        return float(self.rainfall)

    def get_humidity_fraction(self) -> float:
        """Return relative humidity as the 0-1 fraction required by Module 4."""
        return float(self.humidity / 100.0)

    def get_rainfall_accumulation(self, dt: float) -> float:
        """Convert rainfall mm/hour to cumulative mm over dt seconds."""
        if isinstance(dt, bool) or not np.isscalar(dt):
            raise ValueError("dt must be a finite positive number")
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value <= 0:
            raise ValueError("dt must be finite and positive")
        return float(self.rainfall * dt_value / 3600.0)

    def get_weather_snapshot(self) -> dict[str, object]:
        return {
            "simulation_time": float(self.simulation_time),
            "temperature": float(self.temperature),
            "humidity": float(self.humidity),
            "rainfall": float(self.rainfall),
            "scenario": str(self.weather_scenario),
            "status": str(self.weather_status),
        }

    def validate(self) -> bool:
        self._validate_temperature(self.temperature)
        self._validate_humidity(self.humidity)
        self._validate_rainfall(self.rainfall)
        if not np.isfinite(self.simulation_time) or self.simulation_time < 0:
            raise ValueError(
                "simulation_time must be finite and non-negative"
            )
        if not isinstance(self.history, list):
            raise ValueError("weather history must be a list")
        return True

    def export_weather_data(
        self,
        output_dir: Union[str, Path],
        *,
        csv_filename: str = "weather_history.csv",
        json_filename: str = "weather_history.json",
    ) -> dict[str, str]:
        """Export complete weather history to CSV and JSON."""
        self.validate()
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        csv_path = directory / csv_filename
        json_path = directory / json_filename

        fieldnames = [
            "simulation_time_seconds",
            "temperature_c",
            "relative_humidity_percent",
            "rainfall_mm_per_hour",
            "weather_scenario",
            "weather_status",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

        payload = {
            "units": {
                "time": "seconds",
                "temperature": "degrees Celsius",
                "relative_humidity": "percent (0-100)",
                "rainfall": "mm/hour",
            },
            "scenario": self.weather_scenario,
            "random_seed": self.random_seed,
            "stochastic_variation": self.stochastic_variation,
            "stochastic_scale": self.stochastic_scale,
            "profile": self._profile,
            "limitation": "Simplified prototype model; not a meteorologically validated forecast.",
            "history": self.history,
        }
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        return {"csv": str(csv_path), "json": str(json_path)}
