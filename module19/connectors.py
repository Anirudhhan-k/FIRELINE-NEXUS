"""Multi-satellite provider registry & credential-safe status inspection for Module 19."""

from __future__ import annotations

import os
from typing import Any

from firms.config import FIRMSConfig
from module16.models import DataProvenance


def get_satellite_provider_statuses() -> list[dict[str, Any]]:
    """Inspect configured credentials/availability without exposing secret values."""
    firms_cfg = FIRMSConfig.from_env()
    firms_ok = firms_cfg.configured

    sentinel_ok = bool(os.getenv("SENTINEL_HUB_CLIENT_ID") and os.getenv("SENTINEL_HUB_CLIENT_SECRET")) or bool(
        os.getenv("CDSE_TOKEN")
    )
    landsat_ok = bool(os.getenv("USGS_M2M_TOKEN") or os.getenv("EARTHDATA_TOKEN") or os.getenv("NASA_EARTHDATA_TOKEN"))
    earthdata_ok = bool(os.getenv("EARTHDATA_TOKEN") or os.getenv("NASA_EARTHDATA_TOKEN"))

    return [
        {
            "provider_id": "NASA_FIRMS",
            "instruments": ["MODIS", "VIIRS"],
            "nominal_resolution_m": "375m - 1000m",
            "credentials_configured": firms_ok,
            "status": DataProvenance.CACHED.value if firms_ok else DataProvenance.UNAVAILABLE.value,
            "env_vars": ["NASA_FIRMS_MAP_KEY", "FIRMS_MAP_KEY"],
            "note": "Key configured; live retrieval requires network access." if firms_ok else "No FIRMS MAP key configured.",
        },
        {
            "provider_id": "MODIS",
            "instruments": ["MODIS Terra/Aqua (MODIS_NRT)"],
            "nominal_resolution_m": "1000m",
            "credentials_configured": firms_ok,
            "status": DataProvenance.CACHED.value if firms_ok else DataProvenance.UNAVAILABLE.value,
            "env_vars": ["NASA_FIRMS_MAP_KEY", "FIRMS_MAP_KEY"],
            "note": "Active-fire thermal anomalies via FIRMS MODIS_NRT.",
        },
        {
            "provider_id": "VIIRS",
            "instruments": ["VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"],
            "nominal_resolution_m": "375m",
            "credentials_configured": firms_ok,
            "status": DataProvenance.CACHED.value if firms_ok else DataProvenance.UNAVAILABLE.value,
            "env_vars": ["NASA_FIRMS_MAP_KEY", "FIRMS_MAP_KEY"],
            "note": "Active-fire thermal anomalies via FIRMS VIIRS NRT streams.",
        },
        {
            "provider_id": "SENTINEL_2",
            "instruments": ["MSI (Bands B04, B08, B11, B12)"],
            "nominal_resolution_m": "10m - 20m",
            "credentials_configured": sentinel_ok,
            "status": DataProvenance.LIVE.value if sentinel_ok else DataProvenance.UNAVAILABLE.value,
            "env_vars": ["SENTINEL_HUB_CLIENT_ID", "SENTINEL_HUB_CLIENT_SECRET", "CDSE_TOKEN"],
            "note": "Configured." if sentinel_ok else "DATA_SOURCE_UNAVAILABLE: Sentinel Hub / CDSE credentials not set.",
        },
        {
            "provider_id": "LANDSAT",
            "instruments": ["OLI / TIRS (Bands B4, B5, B6, B7)"],
            "nominal_resolution_m": "30m",
            "credentials_configured": landsat_ok,
            "status": DataProvenance.LIVE.value if landsat_ok else DataProvenance.UNAVAILABLE.value,
            "env_vars": ["USGS_M2M_TOKEN", "EARTHDATA_TOKEN"],
            "note": "Configured." if landsat_ok else "DATA_SOURCE_UNAVAILABLE: USGS M2M / Earthdata token not set.",
        },
        {
            "provider_id": "NASA_EARTHDATA",
            "instruments": ["CMR Granule Search"],
            "nominal_resolution_m": "Varies",
            "credentials_configured": earthdata_ok,
            "status": DataProvenance.LIVE.value if earthdata_ok else DataProvenance.UNAVAILABLE.value,
            "env_vars": ["EARTHDATA_TOKEN", "NASA_EARTHDATA_TOKEN"],
            "note": "Configured." if earthdata_ok else "DATA_SOURCE_UNAVAILABLE: NASA Earthdata token not set.",
        },
    ]
