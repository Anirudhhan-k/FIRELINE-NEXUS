from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np


class Landscape:
    """A reproducible 2D landscape grid for wildfire simulation.

    Array convention:
        - Grid axes are ``[row, column]``.
        - Row zero is north/top.
        - Column zero is west/left.
        - Elevation and cell size use metres.
        - Slope is in degrees.
        - Aspect is clockwise from north (0=N, 90=E, 180=S, 270=W).
          It describes the direction of steepest elevation increase.

    Fuel loads and moisture profiles are illustrative prototype assumptions,
    not measured wildfire-behaviour parameters.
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

    DEFAULT_MOISTURE_RANGES = {
        0: (0.0, 0.0),
        1: (0.08, 0.30),
        2: (0.10, 0.38),
        3: (0.12, 0.45),
        4: (0.05, 0.28),
    }

    def __init__(
        self,
        rows: int = 100,
        cols: int = 100,
        cell_size: float = 30.0,
        seed: Optional[int] = 42,
        *,
        base_elevation: float = 500.0,
        elevation_amplitude: float = 180.0,
        hill_count: int = 8,
        fuel_loads: Optional[Mapping[int, float]] = None,
        moisture_ranges: Optional[Mapping[int, tuple[float, float]]] = None,
    ) -> None:
        if not isinstance(rows, (int, np.integer)) or isinstance(rows, bool) or rows <= 0:
            raise ValueError("rows must be a positive integer")
        if not isinstance(cols, (int, np.integer)) or isinstance(cols, bool) or cols <= 0:
            raise ValueError("cols must be a positive integer")
        if not np.isfinite(cell_size) or cell_size <= 0:
            raise ValueError("cell_size must be a finite positive number")
        if seed is not None:
            if not isinstance(seed, (int, np.integer)) or isinstance(seed, bool):
                raise ValueError("seed must be an integer or None")
            if seed < 0:
                raise ValueError("seed must be non-negative")
        if not np.isfinite(base_elevation):
            raise ValueError("base_elevation must be finite")
        if not np.isfinite(elevation_amplitude) or elevation_amplitude < 0:
            raise ValueError("elevation_amplitude must be finite and non-negative")
        if (
            not isinstance(hill_count, (int, np.integer))
            or isinstance(hill_count, bool)
            or hill_count < 0
        ):
            raise ValueError("hill_count must be a non-negative integer")

        self.rows = int(rows)
        self.cols = int(cols)
        self.cell_size = float(cell_size)
        self.seed = None if seed is None else int(seed)
        self.base_elevation = float(base_elevation)
        self.elevation_amplitude = float(elevation_amplitude)
        self.hill_count = int(hill_count)

        self.fuel_loads = dict(self.DEFAULT_FUEL_LOADS_KG_M2)
        if fuel_loads is not None:
            self._validate_fuel_loads(fuel_loads)
            self.fuel_loads.update({int(k): float(v) for k, v in fuel_loads.items()})

        self.moisture_ranges = dict(self.DEFAULT_MOISTURE_RANGES)
        if moisture_ranges is not None:
            self._validate_moisture_ranges(moisture_ranges)
            self.moisture_ranges.update(
                {int(k): (float(v[0]), float(v[1])) for k, v in moisture_ranges.items()}
            )

        self.elevation: Optional[np.ndarray] = None
        self.fuel_type: Optional[np.ndarray] = None
        self.fuel_moisture: Optional[np.ndarray] = None
        self.fuel_load: Optional[np.ndarray] = None
        self.is_burnable: Optional[np.ndarray] = None
        self.slope: Optional[np.ndarray] = None
        self.aspect: Optional[np.ndarray] = None

    def _validate_fuel_loads(self, fuel_loads: Mapping[int, float]) -> None:
        for fuel_type, load in fuel_loads.items():
            if fuel_type not in self.FUEL_NAMES:
                raise ValueError(f"invalid fuel type key: {fuel_type}")
            if not np.isfinite(load) or load < 0:
                raise ValueError("fuel loads must be finite and non-negative")

    def _validate_moisture_ranges(
        self, moisture_ranges: Mapping[int, tuple[float, float]]
    ) -> None:
        for fuel_type, bounds in moisture_ranges.items():
            if fuel_type not in self.FUEL_NAMES:
                raise ValueError(f"invalid fuel type key: {fuel_type}")
            if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
                raise ValueError("moisture ranges must contain (minimum, maximum)")
            low, high = bounds
            if not np.isfinite(low) or not np.isfinite(high):
                raise ValueError("moisture bounds must be finite")
            if not (0.0 <= low <= high <= 1.0):
                raise ValueError("moisture bounds must satisfy 0 <= low <= high <= 1")

    def generate(self) -> "Landscape":
        """Generate terrain, fuels, derived slopes and aspects in-place."""
        self.generate_terrain()
        self.generate_fuel()
        self.calculate_slope()
        self.calculate_aspect()
        self.validate()
        return self

    def _smooth_field(self, rng: np.random.Generator, sigma: float) -> np.ndarray:
        noise = rng.normal(size=(self.rows, self.cols)).astype(np.float64)
        # Fixed separable Gaussian convolution implemented with NumPy. Keeping
        # this implementation independent of SciPy makes seeded output portable.
        radius = max(1, int(round(sigma * 3)))
        kernel = np.arange(-radius, radius + 1, dtype=np.float64)
        kernel = np.exp(-0.5 * (kernel / max(sigma, 1e-6)) ** 2)
        kernel /= kernel.sum()
        padded = np.pad(noise, ((0, 0), (radius, radius)), mode="reflect")
        horizontal = np.zeros_like(noise)
        for offset, weight in enumerate(kernel):
            horizontal += weight * padded[:, offset:offset + self.cols]
        padded = np.pad(horizontal, ((radius, radius), (0, 0)), mode="reflect")
        result = np.zeros_like(noise)
        for offset, weight in enumerate(kernel):
            result += weight * padded[offset:offset + self.rows, :]
        return result

    def generate_terrain(self) -> np.ndarray:
        """Generate spatially coherent synthetic elevation in metres."""
        rng = np.random.default_rng(self.seed)
        y, x = np.mgrid[0:self.rows, 0:self.cols]

        sigma = max(2.0, min(self.rows, self.cols) / 12.0)
        broad = self._smooth_field(rng, sigma)
        medium = self._smooth_field(rng, sigma / 3.0)
        broad = (broad - broad.mean()) / max(broad.std(), 1e-12)
        medium = (medium - medium.mean()) / max(medium.std(), 1e-12)

        elevation = (
            self.base_elevation
            + 0.55 * self.elevation_amplitude * broad
            + 0.20 * self.elevation_amplitude * medium
        )

        yn = y / max(self.rows - 1, 1)
        xn = x / max(self.cols - 1, 1)
        elevation += self.elevation_amplitude * 0.15 * (yn - 0.55)
        elevation += self.elevation_amplitude * 0.08 * np.sin(2 * np.pi * xn)

        for _ in range(self.hill_count):
            cy = rng.uniform(0.05, 0.95) * (self.rows - 1)
            cx = rng.uniform(0.05, 0.95) * (self.cols - 1)
            radius_rows = rng.uniform(0.10, 0.28) * self.rows
            radius_cols = rng.uniform(0.10, 0.28) * self.cols
            sign = 1.0 if rng.random() < 0.75 else -1.0
            feature = sign * rng.uniform(0.20, 0.55) * self.elevation_amplitude
            distance = (
                ((y - cy) / max(radius_rows, 1.0)) ** 2
                + ((x - cx) / max(radius_cols, 1.0)) ** 2
            )
            elevation += feature * np.exp(-0.5 * distance)

        self.elevation = elevation.astype(np.float32)
        return self.elevation

    def generate_fuel(self) -> np.ndarray:
        """Generate spatially coherent fuel classes and fuel properties."""
        if self.elevation is None:
            raise RuntimeError("generate_terrain() must run before generate_fuel()")

        if self.seed is None:
            rng = np.random.default_rng()
        else:
            rng = np.random.default_rng(
                np.random.SeedSequence([self.seed, 100000])
            )
        y, x = np.mgrid[0:self.rows, 0:self.cols]
        y_norm = y / max(self.rows - 1, 1)
        x_norm = x / max(self.cols - 1, 1)

        macro = self._smooth_field(rng, max(2.0, min(self.rows, self.cols) / 10.0))
        band = self._smooth_field(rng, max(2.0, min(self.rows, self.cols) / 22.0))
        macro = (macro - macro.mean()) / max(macro.std(), 1e-12)
        band = (band - band.mean()) / max(band.std(), 1e-12)
        score = 0.65 * macro + 0.35 * band + 0.35 * y_norm - 0.15 * x_norm

        fuel_type = np.full((self.rows, self.cols), 4, dtype=np.uint8)
        fuel_type[(score > -0.55) & (score <= 0.35)] = 1
        fuel_type[score > 0.35] = 3
        fuel_type[(score <= -0.55) & (y_norm > 0.20)] = 2

        # Illustrative barriers: a winding water channel and a crossing road.
        water_center = 0.18 + 0.06 * np.sin(2 * np.pi * x_norm)
        water = np.abs(y_norm - water_center) < 0.018
        road = np.abs(y_norm - (0.72 - 0.16 * x_norm)) < 0.012
        fuel_type[water | road] = 0

        moisture_noise = self._smooth_field(
            rng, max(2.0, min(self.rows, self.cols) / 18.0)
        )
        moisture_noise = (
            moisture_noise - moisture_noise.mean()
        ) / max(moisture_noise.std(), 1e-12)

        moisture = np.zeros((self.rows, self.cols), dtype=np.float32)
        fuel_load = np.zeros((self.rows, self.cols), dtype=np.float32)
        for type_id in range(5):
            mask = fuel_type == type_id
            if type_id == 0:
                continue
            low, high = self.moisture_ranges[type_id]
            base_moisture = (low + high) / 2.0
            span = (high - low) / 2.0
            moisture[mask] = np.clip(
                base_moisture + 0.35 * span * moisture_noise[mask],
                low,
                high,
            )
            fuel_load[mask] = self.fuel_loads[type_id]

        self.fuel_type = fuel_type
        self.fuel_moisture = moisture.astype(np.float32)
        self.fuel_load = fuel_load.astype(np.float32)
        self.is_burnable = fuel_type != 0
        return self.fuel_type

    def calculate_slope(self) -> np.ndarray:
        """Calculate terrain slope in degrees using the configured cell size."""
        if self.elevation is None:
            raise RuntimeError("generate_terrain() must run before calculate_slope()")
        dz_drow = np.zeros_like(self.elevation, dtype=np.float32)
        dz_dcol = np.zeros_like(self.elevation, dtype=np.float32)
        if self.rows >= 2:
            dz_drow = np.gradient(self.elevation, self.cell_size, axis=0).astype(
                np.float32
            )
        if self.cols >= 2:
            dz_dcol = np.gradient(self.elevation, self.cell_size, axis=1).astype(
                np.float32
            )
        slope = np.degrees(np.arctan(np.hypot(dz_drow, dz_dcol)))
        self.slope = slope.astype(np.float32)
        return self.slope

    def calculate_aspect(self) -> np.ndarray:
        """Calculate aspect clockwise from north for the steepest increase."""
        if self.elevation is None:
            raise RuntimeError("generate_terrain() must run before calculate_aspect()")
        dz_drow = np.zeros_like(self.elevation, dtype=np.float32)
        dz_dcol = np.zeros_like(self.elevation, dtype=np.float32)
        if self.rows >= 2:
            dz_drow = np.gradient(self.elevation, self.cell_size, axis=0).astype(
                np.float32
            )
        if self.cols >= 2:
            dz_dcol = np.gradient(self.elevation, self.cell_size, axis=1).astype(
                np.float32
            )
        magnitude = np.hypot(dz_drow, dz_dcol)
        north_component = -dz_drow
        east_component = dz_dcol
        aspect = np.degrees(np.arctan2(east_component, north_component))
        aspect = np.mod(aspect, 360.0)
        aspect[magnitude < 1e-10] = 0.0
        self.aspect = aspect.astype(np.float32)
        return self.aspect

    def validate(self) -> bool:
        """Validate all arrays and raise ValueError for contract violations."""
        arrays = (
            ("elevation", self.elevation),
            ("fuel_type", self.fuel_type),
            ("fuel_moisture", self.fuel_moisture),
            ("fuel_load", self.fuel_load),
            ("is_burnable", self.is_burnable),
            ("slope", self.slope),
            ("aspect", self.aspect),
        )
        shape = (self.rows, self.cols)
        for name, array in arrays:
            if array is None:
                raise ValueError(f"{name} has not been generated")
            if array.shape != shape:
                raise ValueError(
                    f"{name} shape {array.shape} does not match expected shape {shape}"
                )

        if not np.isfinite(self.elevation).all():
            raise ValueError("elevation contains non-finite values")
        if not np.isfinite(self.slope).all() or np.any(self.slope < 0):
            raise ValueError("slope contains invalid values")
        if not np.isfinite(self.aspect).all() or np.any(
            (self.aspect < 0) | (self.aspect >= 360)
        ):
            raise ValueError("aspect contains invalid values")
        if np.any((self.fuel_moisture < 0) | (self.fuel_moisture > 1)):
            raise ValueError("fuel moisture must remain between 0 and 1")
        if np.any((self.fuel_type < 0) | (self.fuel_type > 4)):
            raise ValueError("fuel classifications must be between 0 and 4")
        if np.any((self.fuel_load < 0) | ~np.isfinite(self.fuel_load)):
            raise ValueError("fuel load contains invalid values")
        if np.any(self.is_burnable != (self.fuel_type != 0)):
            raise ValueError("is_burnable must equal (fuel_type != 0)")
        if np.any(self.fuel_load[self.fuel_type == 0] != 0):
            raise ValueError("non-fuel cells must have zero available fuel")
        if not np.isfinite(self.cell_size) or self.cell_size <= 0:
            raise ValueError("cell_size must be positive")

        expected_dtypes = (
            ("elevation", np.float32),
            ("fuel_type", np.uint8),
            ("fuel_moisture", np.float32),
            ("fuel_load", np.float32),
            ("is_burnable", np.bool_),
            ("slope", np.float32),
            ("aspect", np.float32),
        )
        for name, dtype in expected_dtypes:
            array = dict(arrays)[name]
            if array.dtype != dtype:
                raise ValueError(f"{name} has dtype {array.dtype}, expected {dtype}")
        return True

    def export(self, output_dir: Union[str, Path]) -> dict[str, str]:
        """Export .npy arrays and JSON metadata to output_dir."""
        self.validate()
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)

        arrays = {
            "elevation": self.elevation,
            "fuel_type": self.fuel_type,
            "fuel_moisture": self.fuel_moisture,
            "fuel_load": self.fuel_load,
            "is_burnable": self.is_burnable,
            "slope": self.slope,
            "aspect": self.aspect,
        }
        exported: dict[str, str] = {}
        for name, array in arrays.items():
            path = directory / f"{name}.npy"
            np.save(path, array)
            exported[name] = str(path)

        metadata = {
            "grid": {"rows": self.rows, "cols": self.cols},
            "cell_size_m": self.cell_size,
            "seed": self.seed,
            "elevation_m": {
                "base_elevation": self.base_elevation,
                "amplitude": self.elevation_amplitude,
                "hill_count": self.hill_count,
            },
            "array_dtypes": {name: str(array.dtype) for name, array in arrays.items()},
            "grid_indexing": "[row, col]",
            "smoothing": "NumPy separable reflected Gaussian convolution",
            "aspect_convention": "degrees clockwise from north; 0=N, 90=E, 180=S, 270=W; direction of steepest elevation increase",
            "fuel_classification": self.FUEL_NAMES,
            "fuel_load_unit": "kg/m^2",
            "fuel_load_status": "illustrative prototype assumptions",
            "fuel_loads": self.fuel_loads,
            "fuel_moisture_status": "illustrative prototype assumptions",
            "moisture_ranges": self.moisture_ranges,
        }
        metadata_path = directory / "landscape_metadata.json"
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        exported["metadata"] = str(metadata_path)
        return exported

    def visualize(self, output_path: Union[str, Path]) -> str:
        """Save a 2x2 elevation/fuel/moisture/slope visualization."""
        self.validate()
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError(
                "matplotlib is required for visualization; install matplotlib"
            ) from exc

        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extent = [
            0,
            self.cols * self.cell_size,
            self.rows * self.cell_size,
            0,
        ]

        fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
        maps = (
            (axes[0, 0], self.elevation, "Elevation (m)", "terrain"),
            (axes[0, 1], self.fuel_type, "Fuel classification", "tab20"),
            (axes[1, 0], self.fuel_moisture, "Fuel moisture (fraction)", "YlGn"),
            (axes[1, 1], self.slope, "Slope (degrees)", "magma"),
        )
        for ax, array, title, cmap in maps:
            image = ax.imshow(array, cmap=cmap, extent=extent, origin="upper")
            ax.set_title(title)
            ax.set_xlabel("Easting (m)")
            ax.set_ylabel("Northing (m)")
            fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

        fig.savefig(path, dpi=160)
        plt.close(fig)
        return str(path)

