from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Mapping, Optional, Union

import numpy as np


class WindEngine:
    """Reproducible time-dependent prototype wind conditions.

    Wind direction is the direction TOWARDS which the wind blows.
    Directions use 0 degrees east, 90 degrees north, 180 degrees west,
    and 270 degrees south. Vector components use m/s.

    This is a simplified configurable model, not a meteorological forecast.
    """

    SCENARIOS = {
        "CALM": {
            "speed": 0.5,
            "direction": 0.0,
            "speed_trend": 0.0,
            "direction_trend": 0.0,
            "stochastic_scale": 0.05,
        },
        "LIGHT_BREEZE": {
            "speed": 2.0,
            "direction": 45.0,
            "speed_trend": 0.00002,
            "direction_trend": 0.0005,
            "stochastic_scale": 0.10,
        },
        "MODERATE_WIND": {
            "speed": 6.0,
            "direction": 90.0,
            "speed_trend": 0.00003,
            "direction_trend": 0.0008,
            "stochastic_scale": 0.25,
        },
        "STRONG_WIND": {
            "speed": 12.0,
            "direction": 270.0,
            "speed_trend": 0.00005,
            "direction_trend": -0.0005,
            "stochastic_scale": 0.50,
        },
        "GUSTY_WIND": {
            "speed": 7.0,
            "direction": 135.0,
            "speed_trend": 0.00002,
            "direction_trend": 0.0010,
            "stochastic_scale": 0.35,
        },
        "CUSTOM": {
            "speed": 3.0,
            "direction": 0.0,
            "speed_trend": 0.0,
            "direction_trend": 0.0,
            "stochastic_scale": 0.25,
        },
    }

    def __init__(
        self,
        initial_speed: float = 3.0,
        initial_direction: float = 0.0,
        random_seed: Optional[int] = None,
        *,
        stochastic_variation: bool = False,
        stochastic_scale: Optional[float] = None,
        scenario: str = "CUSTOM",
    ) -> None:
        self.initial_speed = self._validate_speed(initial_speed)
        self.initial_direction = self._normalize_direction(initial_direction)
        self.random_seed = self._validate_seed(random_seed)
        self._rng = np.random.default_rng(self.random_seed)
        if not isinstance(stochastic_variation, bool):
            raise ValueError("stochastic_variation must be boolean")
        if stochastic_scale is not None:
            if (
                isinstance(stochastic_scale, bool)
                or not np.isscalar(stochastic_scale)
                or not np.isfinite(stochastic_scale)
                or stochastic_scale < 0
            ):
                raise ValueError(
                    "stochastic_scale must be a finite non-negative number"
                )

        self.stochastic_variation = stochastic_variation
        self._explicit_stochastic_scale = (
            None if stochastic_scale is None else float(stochastic_scale)
        )
        self.stochastic_scale = (
            0.0
            if self._explicit_stochastic_scale is None
            else self._explicit_stochastic_scale
        )
        self.speed = self.initial_speed
        self.direction = self.initial_direction
        self.simulation_time = 0.0
        self.wind_scenario = "CUSTOM"
        self.wind_status = "INITIALIZED"
        self._profile: Optional[list[dict[str, float]]] = None
        self.gust_events: list[dict[str, float]] = []
        self.history: list[dict[str, float | str]] = []

        self.set_wind_scenario(scenario)
        if scenario.upper() == "CUSTOM" or (
            initial_speed != 3.0 or initial_direction != 0.0
        ):
            self.initial_speed = self._validate_speed(initial_speed)
            self.initial_direction = self._normalize_direction(initial_direction)
        self.initialize_wind()

    @staticmethod
    def _validate_seed(seed: Optional[int]) -> Optional[int]:
        if seed is None:
            return None
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise ValueError("random_seed must be an integer or None")
        if seed < 0:
            raise ValueError("random_seed must be non-negative")
        return int(seed)

    @staticmethod
    def _validate_speed(value: object) -> float:
        if isinstance(value, bool) or not np.isscalar(value):
            raise ValueError("wind speed must be a finite non-negative number")
        speed = float(value)
        if not np.isfinite(speed) or speed < 0:
            raise ValueError("wind speed must be finite and non-negative")
        return speed

    @staticmethod
    def _normalize_direction(value: object) -> float:
        if isinstance(value, bool) or not np.isscalar(value):
            raise ValueError("wind direction must be a finite angle")
        direction = float(value)
        if not np.isfinite(direction):
            raise ValueError("wind direction must be finite")
        return float(np.mod(direction, 360.0))

    def initialize_wind(self) -> None:
        """Initialize wind at time zero and reset history."""
        self.speed = self.initial_speed
        self.direction = self.initial_direction
        self.simulation_time = 0.0
        self.wind_status = "INITIALIZED"
        self.history = []
        self.history.append(
            {
                "simulation_time_seconds": 0.0,
                "wind_speed_m_per_s": self.speed,
                "wind_direction_degrees": self.direction,
                "wind_x_m_per_s": self.get_wind_components()[0],
                "wind_y_m_per_s": self.get_wind_components()[1],
                "wind_scenario": self.wind_scenario,
                "wind_status": self.wind_status,
            }
        )
        self.validate()

    def set_wind_scenario(self, scenario: str) -> None:
        """Select a named prototype wind scenario."""
        if not isinstance(scenario, str):
            raise ValueError("scenario must be a string")
        key = scenario.upper()
        if key not in self.SCENARIOS:
            raise ValueError(
                f"unknown wind scenario: {scenario}. "
                f"Choose from {sorted(self.SCENARIOS)}"
            )

        config = self.SCENARIOS[key]
        self.wind_scenario = key
        self.wind_status = f"SCENARIO_{key}"
        self.initial_speed = float(config["speed"])
        self.initial_direction = self._normalize_direction(
            config["direction"]
        )
        self.speed = self.initial_speed
        self.direction = self.initial_direction
        self.simulation_time = 0.0
        self._profile = None
        if not self.stochastic_variation:
            self.stochastic_scale = 0.0
        elif self._explicit_stochastic_scale is not None:
            self.stochastic_scale = self._explicit_stochastic_scale
        else:
            self.stochastic_scale = float(config["stochastic_scale"])
        self.gust_events = []

    def add_gust_event(
        self,
        start_time: float,
        duration: float,
        additional_speed: float,
        direction_change: float = 0.0,
    ) -> None:
        """Configure an explicit wind gust event in seconds."""
        for name, value in (
            ("start_time", start_time),
            ("duration", duration),
            ("additional_speed", additional_speed),
        ):
            if (
                isinstance(value, bool)
                or not np.isscalar(value)
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{name} must be a finite non-negative number"
                )
        if (
            isinstance(direction_change, bool)
            or not np.isscalar(direction_change)
            or not np.isfinite(direction_change)
        ):
            raise ValueError("direction_change must be a finite number")
        if duration == 0:
            raise ValueError("gust duration must be positive")

        self.gust_events.append(
            {
                "start_time": float(start_time),
                "duration": float(duration),
                "additional_speed": float(additional_speed),
                "direction_change": float(direction_change),
            }
        )

    def apply_wind_profile(
        self, profile: Iterable[Mapping[str, object]]
    ) -> None:
        """Apply a strictly increasing profile with shortest-path direction interpolation."""
        if isinstance(profile, (str, bytes, Mapping)):
            raise ValueError("wind profile must be a sequence of mappings")
        entries = list(profile)
        if not entries:
            raise ValueError("wind profile cannot be empty")

        normalized: list[dict[str, float]] = []
        previous_time = -1.0
        for index, entry in enumerate(entries):
            if not isinstance(entry, Mapping):
                raise ValueError(f"profile entry {index} must be a mapping")
            missing = {"time", "speed", "direction"} - set(entry)
            if missing:
                raise ValueError(
                    f"profile entry {index} missing fields: {sorted(missing)}"
                )
            time_value = entry["time"]
            if (
                isinstance(time_value, bool)
                or not np.isscalar(time_value)
                or not np.isfinite(time_value)
            ):
                raise ValueError("profile time must be a finite number")
            time_seconds = float(time_value)
            if time_seconds < 0 or time_seconds <= previous_time:
                raise ValueError(
                    "profile timestamps must be finite, non-negative and increasing"
                )
            speed = self._validate_speed(entry["speed"])
            direction = self._normalize_direction(entry["direction"])
            normalized.append(
                {
                    "time": time_seconds,
                    "speed": speed,
                    "direction": direction,
                }
            )
            previous_time = time_seconds

        self._profile = normalized
        self.wind_scenario = "PROFILE"
        self.wind_status = "PROFILE"
        self.initial_speed = normalized[0]["speed"]
        self.initial_direction = normalized[0]["direction"]
        self.speed = self.initial_speed
        self.direction = self.initial_direction
        self.simulation_time = 0.0
        self.history = []
        components = self.get_wind_components()
        self.history.append(
            {
                "simulation_time_seconds": 0.0,
                "wind_speed_m_per_s": self.speed,
                "wind_direction_degrees": self.direction,
                "wind_x_m_per_s": components[0],
                "wind_y_m_per_s": components[1],
                "wind_scenario": self.wind_scenario,
                "wind_status": self.wind_status,
            }
        )

    def update_wind(
        self, dt: float, simulation_time: float
    ) -> dict[str, object]:
        """Advance wind conditions and append a history snapshot."""
        if isinstance(dt, bool) or not np.isscalar(dt):
            raise ValueError("dt must be a finite positive number")
        dt_value = float(dt)
        if not np.isfinite(dt_value) or dt_value <= 0:
            raise ValueError("dt must be finite and positive")
        if isinstance(simulation_time, bool) or not np.isscalar(
            simulation_time
        ):
            raise ValueError(
                "simulation_time must be a finite non-negative number"
            )
        time_value = float(simulation_time)
        if not np.isfinite(time_value) or time_value < 0:
            raise ValueError(
                "simulation_time must be finite and non-negative"
            )
        if time_value < self.simulation_time:
            raise ValueError("simulation_time cannot move backwards")
        if abs(time_value - (self.simulation_time + dt_value)) > 1e-6:
            raise ValueError(
                "simulation_time must equal the previous time plus dt"
            )

        self.simulation_time = time_value
        if self._profile is not None:
            self._update_from_profile()
        else:
            self._update_scenario()

        self.wind_status = "UPDATED"
        self.validate()
        snapshot = self.get_wind_snapshot()
        wind_x, wind_y = self.get_wind_components()
        self.history.append(
            {
                "simulation_time_seconds": float(snapshot["simulation_time"]),
                "wind_speed_m_per_s": float(snapshot["wind_speed"]),
                "wind_direction_degrees": float(snapshot["wind_direction"]),
                "wind_x_m_per_s": wind_x,
                "wind_y_m_per_s": wind_y,
                "wind_scenario": str(snapshot["scenario"]),
                "wind_status": str(snapshot["status"]),
            }
        )
        return snapshot

    def _update_from_profile(self) -> None:
        assert self._profile is not None
        times = np.asarray([entry["time"] for entry in self._profile])
        speeds = np.asarray([entry["speed"] for entry in self._profile])
        directions = np.asarray(
            [entry["direction"] for entry in self._profile]
        )
        time_value = np.clip(self.simulation_time, times[0], times[-1])
        self.speed = float(np.interp(time_value, times, speeds))

        before_index = int(np.searchsorted(times, time_value, side="right") - 1)
        before_index = min(max(before_index, 0), len(times) - 1)
        if before_index >= len(times) - 1:
            self.direction = float(directions[-1])
        else:
            after_index = before_index + 1
            start_time = float(times[before_index])
            end_time = float(times[after_index])
            fraction = (
                (float(time_value) - start_time) / (end_time - start_time)
                if end_time > start_time
                else 0.0
            )
            delta = (
                float(directions[after_index]) - float(directions[before_index])
            )
            shortest_delta = (delta + 180.0) % 360.0 - 180.0
            self.direction = self._normalize_direction(
                float(directions[before_index])
                + shortest_delta * fraction
            )
        self._apply_gust_and_noise()

    def _update_scenario(self) -> None:
        config = self.SCENARIOS[self.wind_scenario]
        elapsed = self.simulation_time
        target_speed = float(config["speed"]) + (
            float(config["speed_trend"]) * elapsed
        )
        target_direction = float(config["direction"]) + (
            float(config["direction_trend"]) * elapsed
        )

        relaxation = 1.0 - np.exp(-0.00002 * elapsed)
        speed_delta = target_speed - self.initial_speed
        self.speed = self.initial_speed + relaxation * speed_delta

        direction_delta = (
            target_direction - self.initial_direction + 180.0
        ) % 360.0 - 180.0
        self.direction = self._normalize_direction(
            self.initial_direction
            + relaxation * direction_delta
        )

        self._apply_gust_and_noise()

    def _apply_gust_and_noise(self) -> None:
        """Compose gust events and optional bounded stochastic variation."""
        elapsed = self.simulation_time
        gust_direction_change = 0.0
        for gust in self.gust_events:
            start = gust["start_time"]
            end = start + gust["duration"]
            if start <= elapsed <= end:
                progress = (elapsed - start) / gust["duration"]
                gust_shape = np.sin(np.pi * progress)
                self.speed += gust["additional_speed"] * float(gust_shape)
                gust_direction_change += gust["direction_change"] * float(
                    gust_shape
                )

        if self.stochastic_variation:
            scale = min(self.stochastic_scale, 5.0)
            self.speed += float(self._rng.normal(0.0, 0.20 * scale))
            direction_noise = float(self._rng.normal(0.0, 5.0 * scale))
            self.direction = self._normalize_direction(
                self.direction
                + direction_noise
                + gust_direction_change
            )
        else:
            self.direction = self._normalize_direction(
                self.direction + gust_direction_change
            )

        self.speed = max(0.0, float(self.speed))

    def get_wind_speed(self) -> float:
        return float(self.speed)

    def get_wind_direction(self) -> float:
        return float(self.direction)

    def get_wind_vector(self) -> tuple[float, float]:
        """Return east and north wind components in m/s."""
        if self.speed == 0:
            return 0.0, 0.0
        angle = np.radians(self.direction)
        return (
            float(self.speed * np.cos(angle)),
            float(self.speed * np.sin(angle)),
        )

    def calculate_wind_components(self) -> tuple[float, float]:
        return self.get_wind_vector()

    def get_wind_components(self) -> tuple[float, float]:
        """Public component alias for snapshot and integration consumers."""
        return self.get_wind_vector()

    def get_wind_snapshot(self) -> dict[str, object]:
        wind_x, wind_y = self.get_wind_components()
        return {
            "simulation_time": float(self.simulation_time),
            "wind_speed": float(self.speed),
            "wind_direction": float(self.direction),
            "wind_x": wind_x,
            "wind_y": wind_y,
            "scenario": str(self.wind_scenario),
            "status": str(self.wind_status),
        }

    def calculate_directional_alignment(
        self, spread_angle: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Return cosine alignment between spread direction and wind direction."""
        spread = np.asarray(spread_angle, dtype=np.float64)
        if not np.isfinite(spread).all():
            raise ValueError("spread_angle must contain finite values")
        alignment = np.cos(
            np.radians(spread - self.direction)
        )
        alignment = np.clip(alignment, -1.0, 1.0)
        if alignment.ndim == 0:
            return float(alignment)
        return alignment.astype(np.float32)

    calculate_directional_influence = calculate_directional_alignment

    def calculate_wind_components_for_direction(
        self, spread_angle: Union[float, np.ndarray]
    ) -> Union[tuple[float, float], np.ndarray]:
        """Return projected scalar wind influence along spread directions."""
        alignment = self.calculate_directional_alignment(spread_angle)
        if np.isscalar(alignment):
            return float(alignment * self.speed)
        return (np.asarray(alignment) * self.speed).astype(np.float32)

    def validate(self) -> bool:
        if not np.isfinite(self.speed) or self.speed < 0:
            raise ValueError("wind speed must be finite and non-negative")
        if not np.isfinite(self.direction):
            raise ValueError("wind direction must be finite")
        if self.direction < 0 or self.direction >= 360:
            raise ValueError("wind direction must remain in [0, 360)")
        if not np.isfinite(self.simulation_time) or self.simulation_time < 0:
            raise ValueError(
                "simulation_time must be finite and non-negative"
            )
        wind_x, wind_y = self.get_wind_components()
        if not np.isfinite(wind_x) or not np.isfinite(wind_y):
            raise ValueError("wind vector components must be finite")
        if self.speed == 0 and (wind_x != 0 or wind_y != 0):
            raise ValueError("zero wind speed must produce zero vector components")
        return True

    def export_wind_data(
        self,
        output_dir: Union[str, Path],
        *,
        csv_filename: str = "wind_history.csv",
        json_filename: str = "wind_history.json",
    ) -> dict[str, str]:
        """Export complete wind history to CSV and JSON."""
        self.validate()
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        csv_path = directory / csv_filename
        json_path = directory / json_filename

        fieldnames = [
            "simulation_time_seconds",
            "wind_speed_m_per_s",
            "wind_direction_degrees",
            "wind_x_m_per_s",
            "wind_y_m_per_s",
            "wind_scenario",
            "wind_status",
        ]
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.history)

        payload = {
            "units": {
                "time": "seconds",
                "wind_speed": "m/s",
                "wind_direction": "degrees towards which wind blows",
                "wind_x": "m/s positive east",
                "wind_y": "m/s positive north",
            },
            "direction_convention": "0=East, 90=North, 180=West, 270=South",
            "scenario": self.wind_scenario,
            "random_seed": self.random_seed,
            "stochastic_variation": self.stochastic_variation,
            "stochastic_scale": self.stochastic_scale,
            "gust_events": self.gust_events,
            "profile": self._profile,
            "limitation": "Simplified prototype model; not a meteorologically validated forecast.",
            "history": self.history,
        }
        with json_path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)

        return {"csv": str(csv_path), "json": str(json_path)}
