from __future__ import annotations

from typing import Mapping, Optional, Sequence

import numpy as np


class InputProcessor:
    """Normalize and validate physics-simulation inputs."""

    REQUIRED = ("current_fire_grid",)

    def __init__(self) -> None:
        pass

    @staticmethod
    def _grid(name: str, value: object, shape: tuple[int, int]) -> np.ndarray:
        array = np.asarray(value)
        if array.shape != shape:
            raise ValueError(f"{name} shape {array.shape} does not match {shape}")
        if not np.issubdtype(array.dtype, np.number) and array.dtype != np.bool_:
            raise ValueError(f"{name} must contain numeric or boolean values")
        return array.copy()

    def process(self, inputs: Mapping[str, object]) -> dict[str, object]:
        if not isinstance(inputs, Mapping):
            raise ValueError("inputs must be a mapping")
        missing = [name for name in self.REQUIRED if name not in inputs]
        if missing:
            raise ValueError(f"missing required input(s): {missing}")

        fire = np.asarray(inputs["current_fire_grid"])
        if fire.ndim != 2:
            raise ValueError("current_fire_grid must be a 2D array")
        if fire.shape[0] == 0 or fire.shape[1] == 0:
            raise ValueError("current_fire_grid dimensions must be non-zero")
        if not np.issubdtype(fire.dtype, np.integer):
            raise ValueError("current_fire_grid must contain integer states")
        if np.any(~np.isin(fire, (0, 1, 2))):
            raise ValueError("current_fire_grid states must be 0, 1, or 2")
        shape = fire.shape

        burned_area = np.asarray(
            inputs.get("burned_area", fire == 2),
            dtype=np.float32,
        )
        if burned_area.shape != shape:
            raise ValueError("burned_area shape does not match fire grid")

        intensity = np.asarray(
            inputs.get("fire_intensity", np.zeros(shape, dtype=np.float32)),
            dtype=np.float32,
        )
        if intensity.shape != shape:
            raise ValueError("fire_intensity shape does not match fire grid")

        velocity = np.asarray(
            inputs.get("fire_propagation_velocity", np.zeros(shape, dtype=np.float32)),
            dtype=np.float32,
        )
        if velocity.shape != shape:
            raise ValueError("fire_propagation_velocity shape does not match fire grid")

        vegetation = np.asarray(
            inputs.get(
                "vegetation_density",
                inputs.get("fuel_availability", np.ones(shape, dtype=np.float32)),
            ),
            dtype=np.float32,
        )
        if vegetation.shape != shape:
            raise ValueError("vegetation_density shape does not match fire grid")

        elevation = np.asarray(
            inputs.get("terrain_elevation", np.zeros(shape, dtype=np.float32)),
            dtype=np.float32,
        )
        if elevation.shape != shape:
            raise ValueError("terrain_elevation shape does not match fire grid")

        slope = np.asarray(
            inputs.get("terrain_slope", np.zeros(shape, dtype=np.float32)),
            dtype=np.float32,
        )
        if slope.shape != shape:
            raise ValueError("terrain_slope shape does not match fire grid")

        fuel_type = np.asarray(
            inputs.get("fuel_type", np.ones(shape, dtype=np.uint8)),
        )
        if fuel_type.shape != shape:
            raise ValueError("fuel_type shape does not match fire grid")
        if not np.issubdtype(fuel_type.dtype, np.integer):
            raise ValueError("fuel_type must contain integer values")
        if np.any(~np.isin(fuel_type, (0, 1, 2, 3, 4))):
            raise ValueError("fuel_type values must be 0 through 4")
        fuel_type = fuel_type.astype(np.uint8)

        remaining_fuel = np.asarray(
            inputs.get("remaining_fuel", vegetation),
            dtype=np.float32,
        )
        if remaining_fuel.shape != shape:
            raise ValueError("remaining_fuel shape does not match fire grid")

        fuel_moisture = np.asarray(
            inputs.get("fuel_moisture", np.zeros(shape, dtype=np.float32)),
            dtype=np.float32,
        )
        if fuel_moisture.shape != shape:
            raise ValueError("fuel_moisture shape does not match fire grid")

        previous_fire_grid = inputs.get("previous_fire_grid")
        if previous_fire_grid is None:
            previous = np.asarray(fire == 1, dtype=np.uint8)
        else:
            previous = np.asarray(previous_fire_grid)
            if previous.shape != shape:
                raise ValueError(
                    "previous_fire_grid shape does not match fire grid"
                )
            if not np.issubdtype(previous.dtype, np.integer):
                raise ValueError("previous_fire_grid must contain integer states")
            if np.any(~np.isin(previous, (0, 1, 2))):
                raise ValueError(
                    "previous_fire_grid states must be 0, 1, or 2"
                )

        def scalar(name: str, default: float) -> float:
            value = float(inputs.get(name, default))
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            return value

        wind_speed = scalar("wind_speed", 0.0)
        wind_direction = scalar("wind_direction", 0.0)
        temperature = scalar("temperature", 25.0)
        humidity = scalar("humidity", 50.0)
        rainfall = scalar("rainfall", 0.0)
        if wind_speed < 0:
            raise ValueError("wind_speed must be non-negative")
        if humidity < 0 or humidity > 100:
            raise ValueError("humidity must be between 0 and 100")
        if rainfall < 0:
            raise ValueError("rainfall must be non-negative")

        arrays = (
            burned_area,
            intensity,
            velocity,
            vegetation,
            elevation,
            slope,
            remaining_fuel,
            fuel_moisture,
        )
        for array in arrays:
            if np.any(~np.isfinite(array)):
                raise ValueError("array inputs must not contain NaN or infinity")
        if np.any((vegetation < 0) | (vegetation > 1)):
            raise ValueError("vegetation_density must be between 0 and 1")
        if np.any((fuel_moisture < 0) | (fuel_moisture > 1)):
            raise ValueError("fuel_moisture must be between 0 and 1")
        if np.any(slope < 0):
            raise ValueError("terrain_slope must be non-negative")
        if np.any(remaining_fuel < 0):
            raise ValueError("remaining_fuel must be non-negative")

        dt = scalar("dt", 900.0)
        if dt <= 0:
            raise ValueError("dt must be positive")
        cell_size_m = scalar("cell_size_m", 30.0)
        if cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive")

        settlements = inputs.get("settlements", [])
        infrastructure = inputs.get("infrastructure", [])
        if not isinstance(settlements, (list, tuple)):
            raise ValueError("settlements must be a list")
        if not isinstance(infrastructure, (list, tuple)):
            raise ValueError("infrastructure must be a list")

        return {
            "current_fire_grid": fire.astype(np.uint8),
            "previous_fire_grid": previous.astype(np.uint8),
            "burned_area": burned_area.astype(np.float32),
            "fire_intensity": intensity.astype(np.float32),
            "fire_propagation_velocity": velocity.astype(np.float32),
            "vegetation_density": vegetation.astype(np.float32),
            "terrain_elevation": elevation.astype(np.float32),
            "terrain_slope": slope.astype(np.float32),
            "fuel_type": fuel_type,
            "remaining_fuel": remaining_fuel.astype(np.float32),
            "fuel_moisture": fuel_moisture.astype(np.float32),
            "wind_speed": wind_speed,
            "wind_direction": np.mod(wind_direction, 360.0),
            "temperature": temperature,
            "humidity": humidity,
            "rainfall": rainfall,
            "dt": dt,
            "cell_size_m": cell_size_m,
            "settlements": list(settlements),
            "infrastructure": list(infrastructure),
        }
