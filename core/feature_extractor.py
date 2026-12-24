from __future__ import annotations

from typing import Mapping

import numpy as np


class FeatureExtractor:
    """Extract cell-level spatial and temporal prediction features."""

    NEIGHBOURS = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1),           (0, 1),
        (1, -1),  (1, 0),  (1, 1),
    )

    def extract(self, inputs: Mapping[str, object]) -> tuple[np.ndarray, np.ndarray]:
        """Return (feature_matrix, eligible_mask)."""
        fire = np.asarray(inputs["current_fire_grid"])
        previous = np.asarray(inputs["previous_fire_grid"])
        vegetation = np.asarray(inputs["vegetation_density"], dtype=np.float64)
        remaining = np.asarray(inputs["remaining_fuel"], dtype=np.float64)
        moisture = np.asarray(inputs["fuel_moisture"], dtype=np.float64)
        slope = np.asarray(inputs["terrain_slope"], dtype=np.float64)
        elevation = np.asarray(inputs["terrain_elevation"], dtype=np.float64)
        intensity = np.asarray(inputs["fire_intensity"], dtype=np.float64)
        velocity = np.asarray(inputs["fire_propagation_velocity"], dtype=np.float64)
        shape = fire.shape

        fuel_types = np.asarray(inputs["fuel_type"], dtype=np.float64)
        # Vectorized 8-neighbour aggregation with explicit source/target masks.
        burning_neighbors = np.zeros(shape, dtype=np.float64)
        burned_neighbors = np.zeros(shape, dtype=np.float64)
        fuel_type_mean = np.zeros(shape, dtype=np.float64)
        valid_neighbor_count = np.zeros(shape, dtype=np.float64)
        burning_neighbors.fill(0)
        burned_neighbors.fill(0)
        fuel_type_mean.fill(0)
        y_grid, x_grid = np.mgrid[0:shape[0], 0:shape[1]]
        for row_offset, col_offset in self.NEIGHBOURS:
            target_rows = y_grid[
                max(0, row_offset):
                shape[0] - max(0, -row_offset),
                max(0, col_offset):
                shape[1] - max(0, -col_offset),
            ]
            target_cols = x_grid[
                max(0, row_offset):
                shape[0] - max(0, -row_offset),
                max(0, col_offset):
                shape[1] - max(0, -col_offset),
            ]
            source_rows = target_rows - row_offset
            source_cols = target_cols - col_offset
            burning_neighbors[target_rows, target_cols] += (
                fire[source_rows, source_cols] == 1
            )
            burned_neighbors[target_rows, target_cols] += (
                fire[source_rows, source_cols] == 2
            )
            fuel_type_mean[target_rows, target_cols] += (
                fuel_types[source_rows, source_cols]
            )
            valid_neighbor_count[target_rows, target_cols] += 1

        valid_neighbor_count = np.maximum(valid_neighbor_count, 1.0)
        burning_neighbors /= valid_neighbor_count
        burned_neighbors /= valid_neighbor_count
        fuel_type_mean /= valid_neighbor_count

        temporal_expansion = (
            (fire == 1).astype(np.float64)
            - (previous == 1).astype(np.float64)
        )
        temporal_expansion = np.maximum(temporal_expansion, 0)

        wind_speed = float(inputs["wind_speed"])
        wind_direction = np.radians(float(inputs["wind_direction"]))
        wind_x = wind_speed * np.cos(wind_direction)
        wind_y = wind_speed * np.sin(wind_direction)

        y, x = np.mgrid[0:shape[0], 0:shape[1]]
        burning_rows, burning_cols = np.where(fire == 1)
        if burning_rows.size:
            try:
                from scipy.ndimage import distance_transform_edt

                distance = distance_transform_edt(fire != 1).astype(np.float64)
            except ImportError:  # pragma: no cover
                distance = np.full(shape, np.inf, dtype=np.float64)
                for start in range(0, burning_rows.size, 256):
                    stop = min(start + 256, burning_rows.size)
                    squared = (
                        (y[:, :, None] - burning_rows[start:stop]) ** 2
                        + (x[:, :, None] - burning_cols[start:stop]) ** 2
                    )
                    distance = np.minimum(
                        distance,
                        np.sqrt(np.min(squared, axis=2)),
                    )
        else:
            distance = np.full(shape, np.sqrt(shape[0] ** 2 + shape[1] ** 2))

        cell_size_m = float(inputs.get("cell_size_m", 30.0))
        if cell_size_m <= 0 or not np.isfinite(cell_size_m):
            cell_size_m = 30.0
        grad_y_south = (
            np.gradient(elevation, cell_size_m, axis=0) if shape[0] > 1 else np.zeros_like(elevation)
        )
        grad_x_east = (
            np.gradient(elevation, cell_size_m, axis=1) if shape[1] > 1 else np.zeros_like(elevation)
        )
        grad_y_north = -grad_y_south
        elevation_change = np.hypot(grad_x_east, grad_y_north)
        wind_alignment = np.zeros(shape, dtype=np.float64)
        if wind_speed > 0:
            # Alignment between wind blowing direction (0=E, 90=N) and uphill terrain gradient.
            wind_alignment = (
                np.cos(wind_direction) * grad_x_east
                + np.sin(wind_direction) * grad_y_north
            )
            wind_alignment = np.clip(wind_alignment, -1.0, 1.0)

        temperature = float(inputs["temperature"])
        humidity_fraction = float(inputs["humidity"]) / 100.0
        rainfall = float(inputs["rainfall"])

        feature_names = [
            "is_burning",
            "burning_neighbor_fraction",
            "burned_neighbor_fraction",
            "vegetation_density",
            "remaining_fuel",
            "fuel_moisture",
            "slope_degrees",
            "elevation",
            "fire_intensity",
            "propagation_velocity",
            "temporal_expansion",
            "distance_to_burning",
            "wind_speed",
            "wind_alignment_proxy",
            "temperature",
            "humidity_fraction",
            "rainfall",
            "fuel_type_mean",
            "elevation_gradient",
        ]
        features = np.stack(
            [
                (fire == 1).astype(np.float64),
                burning_neighbors,
                burned_neighbors,
                vegetation,
                remaining,
                moisture,
                slope,
                elevation,
                intensity,
                velocity,
                temporal_expansion,
                distance,
                np.full(shape, wind_speed, dtype=np.float64),
                wind_alignment,
                np.full(shape, temperature, dtype=np.float64),
                np.full(shape, humidity_fraction, dtype=np.float64),
                np.full(shape, rainfall, dtype=np.float64),
                fuel_type_mean,
                np.asarray(elevation_change, dtype=np.float64),
            ],
            axis=-1,
        )
        eligible = (
            (fire == 0)
            & (np.asarray(inputs["fuel_type"]) > 0)
            & (remaining > 0)
        )
        self.feature_names = feature_names
        self.wind_x = wind_x
        self.wind_y = wind_y
        return features.reshape(-1, len(feature_names)), eligible.reshape(-1)
