"""3D DEM terrain reconstruction, hillshade, ridge/valley curvature, and LOD mesh builder."""

from __future__ import annotations

from typing import Any

import numpy as np

from mission01.data_pipeline import build_mission01_environment
from module16.models import DataProvenance
from synthetic_firms.wildfire_truth import grid_cell_lat_lon


def compute_hillshade(slope_deg: np.ndarray, aspect_deg: np.ndarray, *, azimuth_deg: float = 315.0, altitude_deg: float = 45.0) -> np.ndarray:
    """Compute normalized [0, 1] analytical hillshade from slope and aspect."""
    zenith_rad = np.radians(90.0 - altitude_deg)
    az_rad = np.radians(azimuth_deg)
    slope_rad = np.radians(slope_deg.astype(np.float64))
    aspect_rad = np.radians(aspect_deg.astype(np.float64))
    hs = (
        np.cos(zenith_rad) * np.cos(slope_rad)
        + np.sin(zenith_rad) * np.sin(slope_rad) * np.cos(az_rad - aspect_rad)
    )
    return np.clip(hs, 0.0, 1.0)


def compute_ridge_valley_index(elevation_m: np.ndarray) -> np.ndarray:
    """Discrete Laplacian curvature: positive = ridge/convex, negative = valley/concave."""
    elev = elevation_m.astype(np.float64)
    padded = np.pad(elev, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * elev
    )
    return np.round(lap, 3)


def build_3d_terrain_mesh(
    data_dir: str = "output",
    *,
    downsample_stride: int = 1,
    exaggeration: float = 2.0,
) -> dict[str, Any]:
    """Build 3D terrain mesh from Mission 01 64x64x100m DEM with LOD stride."""
    stride = max(1, min(8, int(downsample_stride)))
    env = build_mission01_environment(data_dir)
    b = env.bundle

    elev = b.elevation_m.astype(np.float64)
    slope = b.slope_deg.astype(np.float64)
    aspect = b.aspect_deg.astype(np.float64)
    hillshade = compute_hillshade(slope, aspect)
    curvature = compute_ridge_valley_index(elev)

    rows, cols = elev.shape
    lat_grid = np.zeros((rows, cols), dtype=np.float64)
    lon_grid = np.zeros((rows, cols), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            la, lo = grid_cell_lat_lon(r, c)
            lat_grid[r, c] = la
            lon_grid[r, c] = lo

    sl = slice(None, None, stride)
    elev_sub = elev[sl, sl]
    z_exag = (elev_sub - float(np.min(elev_sub))) * float(exaggeration) + float(np.min(elev_sub))

    return {
        "crs": b.grid.crs,
        "resolution_m": b.grid.resolution_m * stride,
        "stride": stride,
        "exaggeration": float(exaggeration),
        "shape": list(elev_sub.shape),
        "min_elevation_m": round(float(np.min(elev)), 2),
        "max_elevation_m": round(float(np.max(elev)), 2),
        "mean_slope_deg": round(float(np.mean(slope)), 2),
        "lat_grid": lat_grid[sl, sl],
        "lon_grid": lon_grid[sl, sl],
        "elevation_m": elev_sub,
        "z_exaggerated": z_exag,
        "slope_deg": slope[sl, sl],
        "aspect_deg": aspect[sl, sl],
        "hillshade": hillshade[sl, sl],
        "curvature": curvature[sl, sl],
        "provenance": DataProvenance.CACHED.value,
    }


def query_elevation_cell(row: int, col: int, *, data_dir: str = "output") -> dict[str, Any]:
    """Inspect terrain elevation, slope, aspect, hillshade, and ridge/valley class at (row, col)."""
    if not (0 <= row < 64 and 0 <= col < 64):
        raise ValueError("row and col must be in [0, 63]")
    env = build_mission01_environment(data_dir)
    b = env.bundle
    slope = b.slope_deg.astype(np.float64)
    aspect = b.aspect_deg.astype(np.float64)
    hs = compute_hillshade(slope, aspect)
    curv = compute_ridge_valley_index(b.elevation_m)
    lat, lon = grid_cell_lat_lon(row, col)
    c_val = float(curv[row, col])
    form = "RIDGE" if c_val > 2.0 else ("VALLEY" if c_val < -2.0 else "SLOPE_PLAIN")
    return {
        "row": row,
        "col": col,
        "latitude": lat,
        "longitude": lon,
        "elevation_m": round(float(b.elevation_m[row, col]), 2),
        "slope_deg": round(float(slope[row, col]), 2),
        "aspect_deg": round(float(aspect[row, col]), 2),
        "hillshade": round(float(hs[row, col]), 3),
        "curvature": round(c_val, 3),
        "landform_class": form,
        "provenance": DataProvenance.CACHED.value,
    }
