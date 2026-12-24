"""Remote-sensing spectral indices (NBR, dNBR, NDVI, NDMI), cloud masking, and burned-area estimation."""

from __future__ import annotations

from typing import Any

import numpy as np

from module16.models import DataProvenance
from synthetic_firms.wildfire_truth import grid_cell_lat_lon


def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    num = a.astype(np.float64) - b.astype(np.float64)
    den = a.astype(np.float64) + b.astype(np.float64)
    out = np.full_like(num, np.nan, dtype=np.float64)
    valid = np.abs(den) > 1e-8
    out[valid] = num[valid] / den[valid]
    return np.clip(out, -1.0, 1.0)


def compute_spectral_indices(
    *,
    nir: np.ndarray,
    swir2: np.ndarray,
    red: np.ndarray,
    swir1: np.ndarray | None = None,
    cloud_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute NBR, NDVI, and optional NDMI with cloud masking (cloud_mask==1 -> NaN)."""
    nbr = _safe_ratio(nir, swir2)
    ndvi = _safe_ratio(nir, red)
    ndmi = _safe_ratio(nir, swir1) if swir1 is not None else None

    cloud_pct = 0.0
    if cloud_mask is not None:
        cm = np.asarray(cloud_mask, dtype=bool)
        cloud_pct = round(float(np.mean(cm) * 100.0), 2)
        nbr[cm] = np.nan
        ndvi[cm] = np.nan
        if ndmi is not None:
            ndmi[cm] = np.nan

    return {
        "nbr": nbr,
        "ndvi": ndvi,
        "ndmi": ndmi,
        "cloud_cover_pct": cloud_pct,
    }


def analyze_burned_area_and_vegetation_change(
    *,
    pre_nir: np.ndarray,
    pre_swir2: np.ndarray,
    pre_red: np.ndarray,
    post_nir: np.ndarray,
    post_swir2: np.ndarray,
    post_red: np.ndarray,
    pre_swir1: np.ndarray | None = None,
    post_swir1: np.ndarray | None = None,
    cloud_mask: np.ndarray | None = None,
    pixel_resolution_m: float = 100.0,
    is_simulated_imagery: bool = False,
) -> dict[str, Any]:
    """Compute dNBR, dNDVI, dNDMI, burn-severity classes, hectares, and GeoJSON burn polygons."""
    pre_idx = compute_spectral_indices(
        nir=pre_nir, swir2=pre_swir2, red=pre_red, swir1=pre_swir1, cloud_mask=cloud_mask
    )
    post_idx = compute_spectral_indices(
        nir=post_nir, swir2=post_swir2, red=post_red, swir1=post_swir1, cloud_mask=cloud_mask
    )

    dnbr = pre_idx["nbr"] - post_idx["nbr"]
    dndvi = pre_idx["ndvi"] - post_idx["ndvi"]
    dndmi = (
        (pre_idx["ndmi"] - post_idx["ndmi"])
        if (pre_idx["ndmi"] is not None and post_idx["ndmi"] is not None)
        else None
    )

    valid = np.isfinite(dnbr)
    ha_per_px = (float(pixel_resolution_m) ** 2) / 10_000.0

    # USGS dNBR thresholds
    low_mask = valid & (dnbr >= 0.10) & (dnbr < 0.27)
    mod_low_mask = valid & (dnbr >= 0.27) & (dnbr < 0.44)
    mod_high_mask = valid & (dnbr >= 0.44) & (dnbr < 0.66)
    high_mask = valid & (dnbr >= 0.66)
    burned_mask = valid & (dnbr >= 0.10)

    # Separate wildfire vegetation loss vs non-fire vegetation/moisture change
    wildfire_veg_loss = valid & (dnbr >= 0.10) & (dndvi >= 0.08)
    non_fire_veg_change = valid & (dnbr < 0.10) & (dndvi >= 0.08)

    # Raster-to-polygon (cell-box GeoJSON features for burned cells)
    rows, cols = dnbr.shape
    features = []
    for r, c in np.argwhere(burned_mask)[:500]:
        lat, lon = grid_cell_lat_lon(int(r), int(c), rows=rows, cols=cols)
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "row": int(r),
                    "col": int(c),
                    "dnbr": round(float(dnbr[r, c]), 4),
                    "dndvi": round(float(dndvi[r, c]), 4),
                    "is_verified_ground_truth": False,
                },
            }
        )

    prov = DataProvenance.SIMULATED.value if is_simulated_imagery else DataProvenance.ESTIMATED.value
    return {
        "pixel_resolution_m": float(pixel_resolution_m),
        "cloud_cover_pct": max(pre_idx["cloud_cover_pct"], post_idx["cloud_cover_pct"]),
        "valid_pixel_count": int(np.count_nonzero(valid)),
        "estimated_burned_area_ha": round(float(np.count_nonzero(burned_mask)) * ha_per_px, 2),
        "severity_area_ha": {
            "LOW_SEVERITY": round(float(np.count_nonzero(low_mask)) * ha_per_px, 2),
            "MODERATE_LOW": round(float(np.count_nonzero(mod_low_mask)) * ha_per_px, 2),
            "MODERATE_HIGH": round(float(np.count_nonzero(mod_high_mask)) * ha_per_px, 2),
            "HIGH_SEVERITY": round(float(np.count_nonzero(high_mask)) * ha_per_px, 2),
        },
        "vegetation_change_ha": {
            "wildfire_related_loss_ha": round(float(np.count_nonzero(wildfire_veg_loss)) * ha_per_px, 2),
            "non_fire_change_ha": round(float(np.count_nonzero(non_fire_veg_change)) * ha_per_px, 2),
        },
        "is_verified_ground_truth": False,
        "data_provenance": prov,
        "burn_polygons_geojson": {"type": "FeatureCollection", "features": features},
        "dnbr_grid": dnbr,
        "dndvi_grid": dndvi,
    }


def make_demo_spectral_pair(rows: int = 64, cols: int = 64, seed: int = 19) -> dict[str, Any]:
    """Explicitly-labeled synthetic demonstration spectral bands for offline UI/testing."""
    rng = np.random.default_rng(seed)
    pre_nir = rng.uniform(0.45, 0.72, size=(rows, cols))
    pre_swir2 = rng.uniform(0.12, 0.24, size=(rows, cols))
    pre_swir1 = rng.uniform(0.18, 0.30, size=(rows, cols))
    pre_red = rng.uniform(0.06, 0.14, size=(rows, cols))

    post_nir = pre_nir.copy()
    post_swir2 = pre_swir2.copy()
    post_swir1 = pre_swir1.copy()
    post_red = pre_red.copy()

    # Simulated burn scar patch in center
    post_nir[24:36, 26:38] *= 0.35
    post_swir2[24:36, 26:38] *= 2.1
    post_red[24:36, 26:38] *= 1.9

    cloud_mask = np.zeros((rows, cols), dtype=np.uint8)
    cloud_mask[5:9, 5:10] = 1
    return {
        "pre_nir": pre_nir,
        "pre_swir2": pre_swir2,
        "pre_swir1": pre_swir1,
        "pre_red": pre_red,
        "post_nir": post_nir,
        "post_swir2": post_swir2,
        "post_swir1": post_swir1,
        "post_red": post_red,
        "cloud_mask": cloud_mask,
        "is_simulated_imagery": True,
    }
