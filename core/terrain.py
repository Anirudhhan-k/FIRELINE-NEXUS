from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np


class TerrainEngine:
    """Analyze elevation gradients and terrain influence for wildfire propagation.

    Coordinate conventions:
        - Grid index is ``[row, col]``.
        - ``dz_dx`` is the eastward elevation gradient in metres/metre.
        - ``dz_dy`` is the northward elevation gradient in metres/metre.
        - Aspect is clockwise from north: 0=N, 90=E, 180=S, 270=W.
        - Aspect represents the direction of steepest uphill increase.
        - Flat cells receive aspect 0 as an explicit neutral convention.
        - Directional-gradient angles are clockwise from east:
          0=E, 90=N, 180=W, 270=S.

    This module calculates terrain influence only. It does not define wildfire
    spread equations or calibrate slope-dependent propagation coefficients.
    """

    DEFAULT_THRESHOLDS = (5.0, 15.0, 30.0, 45.0)
    FLAT_ASPECT = 0.0

    def __init__(
        self,
        elevation: np.ndarray,
        cell_size: float = 30.0,
        cell_size_y: Optional[float] = None,
        *,
        classification_thresholds: Optional[tuple[float, ...]] = None,
    ) -> None:
        elevation_array = np.asarray(elevation)
        if elevation_array.ndim != 2:
            raise ValueError("elevation must be a 2D NumPy array")
        if elevation_array.shape[0] == 0 or elevation_array.shape[1] == 0:
            raise ValueError("elevation dimensions must be non-zero")
        if not np.issubdtype(elevation_array.dtype, np.number):
            raise ValueError("elevation must contain numeric values")
        elevation_array = elevation_array.astype(np.float64)
        if not np.isfinite(elevation_array).all():
            raise ValueError("elevation contains NaN or infinite values")

        if not np.isscalar(cell_size) or isinstance(cell_size, bool):
            raise ValueError("cell_size must be a positive finite number")
        cell_x = float(cell_size)
        if not np.isfinite(cell_x) or cell_x <= 0:
            raise ValueError("cell_size must be positive")
        if cell_size_y is None:
            cell_y = cell_x
        else:
            if not np.isscalar(cell_size_y) or isinstance(cell_size_y, bool):
                raise ValueError("cell_size_y must be a positive finite number")
            cell_y = float(cell_size_y)
            if not np.isfinite(cell_y) or cell_y <= 0:
                raise ValueError("cell_size_y must be positive")

        thresholds = (
            self.DEFAULT_THRESHOLDS
            if classification_thresholds is None
            else tuple(classification_thresholds)
        )
        if len(thresholds) != 4:
            raise ValueError("classification_thresholds must contain four values")
        numeric_thresholds = np.asarray(thresholds, dtype=np.float64)
        if (
            not np.all(np.isfinite(numeric_thresholds))
            or np.any(numeric_thresholds < 0)
            or np.any(numeric_thresholds[1:] <= numeric_thresholds[:-1])
        ):
            raise ValueError(
                "classification thresholds must be finite, non-negative and increasing"
            )

        self.elevation = elevation_array.copy()
        self.cell_size = cell_x
        self.cell_size_x = cell_x
        self.cell_size_y = cell_y
        self.rows, self.cols = elevation_array.shape
        self.classification_thresholds = tuple(float(v) for v in thresholds)

        self.dz_dx: Optional[np.ndarray] = None
        self.dz_dy: Optional[np.ndarray] = None
        self.gradient_magnitude: Optional[np.ndarray] = None
        self.slope: Optional[np.ndarray] = None
        self.aspect: Optional[np.ndarray] = None
        self.uphill_direction: Optional[np.ndarray] = None
        self.terrain_classification: Optional[np.ndarray] = None

    def calculate_gradient_x(self) -> np.ndarray:
        """Calculate eastward elevation gradient in metres/metre."""
        if self.cols >= 2:
            dz_dx = np.gradient(
                self.elevation,
                self.cell_size_x,
                axis=1,
                edge_order=1,
            )
        else:
            dz_dx = np.zeros_like(self.elevation, dtype=np.float32)
        self.dz_dx = dz_dx.astype(np.float32)
        self._invalidate_derived()
        return self.dz_dx

    def calculate_gradient_y(self) -> np.ndarray:
        """Calculate northward elevation gradient in metres/metre."""
        if self.rows >= 2:
            southward_derivative = np.gradient(
                self.elevation,
                self.cell_size_y,
                axis=0,
                edge_order=1,
            )
            dz_dy = -southward_derivative
        else:
            dz_dy = np.zeros_like(self.elevation, dtype=np.float32)
        self.dz_dy = dz_dy.astype(np.float32)
        self._invalidate_derived()
        return self.dz_dy

    def calculate_gradient(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Calculate both gradients and their Euclidean magnitude."""
        dz_dx = self.calculate_gradient_x()
        dz_dy = self.calculate_gradient_y()
        magnitude = np.hypot(dz_dx, dz_dy)
        self.gradient_magnitude = magnitude.astype(np.float32)
        return dz_dx, dz_dy, self.gradient_magnitude

    def _invalidate_derived(self) -> None:
        self.gradient_magnitude = None
        self.slope = None
        self.aspect = None
        self.uphill_direction = None
        self.terrain_classification = None

    def calculate_slope(self) -> np.ndarray:
        """Calculate terrain slope in degrees."""
        if self.dz_dx is None or self.dz_dy is None:
            self.calculate_gradient()
        assert self.dz_dx is not None
        assert self.dz_dy is not None
        magnitude = np.hypot(self.dz_dx, self.dz_dy)
        slope = np.degrees(np.arctan(magnitude))
        slope = np.clip(slope, 0.0, 90.0)
        self.slope = slope.astype(np.float32)
        self.gradient_magnitude = magnitude.astype(np.float32)
        return self.slope

    def calculate_aspect(self) -> np.ndarray:
        """Calculate uphill aspect clockwise from north."""
        if self.dz_dx is None or self.dz_dy is None:
            self.calculate_gradient()
        assert self.dz_dx is not None
        assert self.dz_dy is not None

        magnitude = np.hypot(self.dz_dx, self.dz_dy)
        aspect = np.degrees(np.arctan2(self.dz_dx, self.dz_dy))
        aspect = np.mod(aspect, 360.0)
        aspect[magnitude <= 1e-12] = self.FLAT_ASPECT
        self.aspect = aspect.astype(np.float32)
        self.uphill_direction = self.aspect.copy()
        return self.aspect

    def calculate_uphill_direction(self) -> np.ndarray:
        """Return the uphill aspect array (clockwise degrees from north)."""
        if self.aspect is None:
            return self.calculate_aspect()
        return self.aspect.copy()

    def calculate_directional_gradient(
        self,
        theta: Optional[Union[float, np.ndarray, str]] = None,
        row: Optional[int] = None,
        col: Optional[int] = None,
        target_row: Optional[int] = None,
        target_col: Optional[int] = None,
        **kwargs: object,
    ) -> Union[float, np.ndarray]:
        """Calculate ``dz_dx*cos(theta)+dz_dy*sin(theta)``.

        ``theta`` is clockwise from east: 0=E, 90=N, 180=W, 270=S.
        It may be degrees, a 2D array in degrees, or a cardinal direction.

        Neighbor form: pass ``row``, ``col``, ``target_row``, ``target_col``.
        The returned directional gradient is in metres/metre.
        """
        if self.dz_dx is None or self.dz_dy is None:
            self.calculate_gradient()
        assert self.dz_dx is not None
        assert self.dz_dy is not None

        theta_alias = kwargs.pop("theta_degrees", None)
        if theta is None and theta_alias is not None:
            theta = theta_alias  # type: ignore[assignment]
        direction_alias = kwargs.pop("direction", None)
        if theta is None and direction_alias is not None:
            theta = direction_alias  # type: ignore[assignment]
        if kwargs:
            raise ValueError(f"unknown directional-gradient argument(s): {sorted(kwargs)}")

        neighbor_requested = all(
            value is not None for value in (row, col, target_row, target_col)
        )
        if neighbor_requested:
            assert row is not None and col is not None
            assert target_row is not None and target_col is not None
            if (
                not isinstance(row, (int, np.integer))
                or not isinstance(col, (int, np.integer))
                or not isinstance(target_row, (int, np.integer))
                or not isinstance(target_col, (int, np.integer))
            ):
                raise ValueError("neighbor coordinates must be integers")
            if (
                row < 0
                or row >= self.rows
                or col < 0
                or col >= self.cols
                or target_row < 0
                or target_row >= self.rows
                or target_col < 0
                or target_col >= self.cols
            ):
                raise IndexError("neighbor coordinate outside elevation grid")
            east = (target_col - col) * self.cell_size_x
            north = -(target_row - row) * self.cell_size_y
            angle = np.mod(np.degrees(np.arctan2(north, east)), 360.0)
            theta = float(angle)

        if theta is None:
            raise ValueError("directional gradient requires theta or neighbor coordinates")

        if isinstance(theta, str):
            directions = {
                "east": 0.0,
                "e": 0.0,
                "north": 90.0,
                "n": 90.0,
                "west": 180.0,
                "w": 180.0,
                "south": 270.0,
                "s": 270.0,
                "northeast": 45.0,
                "ne": 45.0,
                "northwest": 135.0,
                "nw": 135.0,
                "southwest": 225.0,
                "sw": 225.0,
                "southeast": 315.0,
                "se": 315.0,
            }
            key = theta.lower().strip()
            if key not in directions:
                raise ValueError(f"unknown direction: {theta}")
            theta = directions[key]

        theta_array = np.asarray(theta, dtype=np.float64)
        if not np.isfinite(theta_array).all():
            raise ValueError("direction angle must contain finite values")
        theta_array = np.radians(np.mod(theta_array, 360.0))

        if theta_array.ndim == 0:
            result = (
                self.dz_dx * np.cos(theta_array)
                + self.dz_dy * np.sin(theta_array)
            ).astype(np.float32)
            if neighbor_requested:
                assert row is not None and col is not None
                return float(result[row, col])
            return result
        result = (
            self.dz_dx * np.cos(theta_array)
            + self.dz_dy * np.sin(theta_array)
        ).astype(np.float32)
        if neighbor_requested:
            assert row is not None and col is not None
            return float(result[row, col])
        return result

    def classify_terrain(self) -> np.ndarray:
        """Classify descriptive slope ranges; these are not wildfire-risk classes."""
        if self.slope is None:
            self.calculate_slope()
        assert self.slope is not None

        t1, t2, t3, t4 = self.classification_thresholds
        classification = np.full(self.slope.shape, 0, dtype=np.uint8)
        classification[self.slope >= t1] = 1
        classification[self.slope >= t2] = 2
        classification[self.slope >= t3] = 3
        classification[self.slope >= t4] = 4
        self.terrain_classification = classification
        return classification

    def validate(self) -> bool:
        """Validate terrain arrays and dimensions."""
        if not np.isfinite(self.elevation).all():
            raise ValueError("elevation contains NaN or infinite values")
        if not np.isfinite(self.cell_size_x) or self.cell_size_x <= 0:
            raise ValueError("cell_size_x must be positive")
        if not np.isfinite(self.cell_size_y) or self.cell_size_y <= 0:
            raise ValueError("cell_size_y must be positive")

        for name in (
            "dz_dx",
            "dz_dy",
            "gradient_magnitude",
            "slope",
            "aspect",
        ):
            array = getattr(self, name)
            if array is not None:
                if array.shape != self.elevation.shape:
                    raise ValueError(f"{name} shape does not match elevation")
                if not np.isfinite(array).all():
                    raise ValueError(f"{name} contains NaN or infinite values")

        if self.slope is not None and np.any(
            (self.slope < 0) | (self.slope > 90)
        ):
            raise ValueError("slope values must remain between 0 and 90 degrees")
        if self.aspect is not None and np.any(
            (self.aspect < 0) | (self.aspect >= 360)
        ):
            raise ValueError("aspect values must remain between 0 and 360 degrees")
        if self.terrain_classification is not None:
            if self.terrain_classification.shape != self.elevation.shape:
                raise ValueError("terrain classification shape mismatch")
            if np.any(self.terrain_classification > 4):
                raise ValueError("terrain classification values must be 0 through 4")
        return True

    def export(self, output_dir: Union[str, Path]) -> dict[str, str]:
        """Export terrain arrays and JSON metadata."""
        self.calculate_gradient()
        self.calculate_slope()
        self.calculate_aspect()
        self.classify_terrain()
        self.validate()

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        arrays: Mapping[str, np.ndarray] = {
            "elevation": self.elevation,
            "slope": self.slope,
            "aspect": self.aspect,
            "dz_dx": self.dz_dx,
            "dz_dy": self.dz_dy,
            "gradient_magnitude": self.gradient_magnitude,
            "terrain_classification": self.terrain_classification,
        }
        exported: dict[str, str] = {}
        for name, array in arrays.items():
            path = directory / f"{name}.npy"
            np.save(path, array)
            exported[name] = str(path)

        metadata = {
            "grid": {"rows": self.rows, "cols": self.cols},
            "cell_size": {
                "x_m": self.cell_size_x,
                "y_m": self.cell_size_y,
            },
            "elevation_range_m": {
                "minimum": float(np.min(self.elevation)),
                "maximum": float(np.max(self.elevation)),
            },
            "minimum_slope_degrees": float(np.min(self.slope)),
            "maximum_slope_degrees": float(np.max(self.slope)),
            "aspect_convention": "clockwise from north: 0=N, 90=E, 180=S, 270=W; uphill direction; flat=0 neutral",
            "directional_gradient_angle_convention": "clockwise from east: 0=E, 90=N, 180=W, 270=S",
            "gradient_units": "metres/metre",
            "boundary_derivatives": "first-order one-sided np.gradient derivatives",
            "flat_aspect": self.FLAT_ASPECT,
            "classification_thresholds_degrees": list(
                self.classification_thresholds
            ),
            "classification_names": {
                "0": "Flat",
                "1": "Gentle",
                "2": "Moderate",
                "3": "Steep",
                "4": "Very steep",
            },
            "classification_status": "descriptive terrain classes, not universal wildfire-risk classes",
        }
        metadata_path = directory / "terrain_metadata.json"
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
        exported["metadata"] = str(metadata_path)
        return exported

