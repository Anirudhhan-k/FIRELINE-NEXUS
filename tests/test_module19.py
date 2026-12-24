from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from api.app import app
from module16.models import DataProvenance
from module19 import (
    SatelliteFusionEngine,
    analyze_burned_area_and_vegetation_change,
    compute_spectral_indices,
    get_satellite_provider_statuses,
    make_demo_spectral_pair,
)


def test_satellite_provider_statuses_never_fabricate_live() -> None:
    providers = get_satellite_provider_statuses()
    ids = {p["provider_id"] for p in providers}
    assert {"NASA_FIRMS", "MODIS", "VIIRS", "SENTINEL_2", "LANDSAT", "NASA_EARTHDATA"} <= ids
    for p in providers:
        assert p["status"] in {DataProvenance.LIVE.value, DataProvenance.CACHED.value, DataProvenance.UNAVAILABLE.value}


def test_spectral_indices_cloud_masking_and_burned_area() -> None:
    nir = np.array([[0.6, 0.2], [0.5, 0.5]])
    swir2 = np.array([[0.2, 0.4], [0.2, 0.2]])
    red = np.array([[0.1, 0.3], [0.1, 0.1]])
    cm = np.array([[0, 0], [1, 0]])
    idx = compute_spectral_indices(nir=nir, swir2=swir2, red=red, cloud_mask=cm)
    assert idx["cloud_cover_pct"] == 25.0
    assert np.isnan(idx["nbr"][1, 0])
    assert np.isclose(idx["nbr"][0, 0], (0.6 - 0.2) / (0.6 + 0.2))

    pair = make_demo_spectral_pair()
    ba = analyze_burned_area_and_vegetation_change(**pair, pixel_resolution_m=100.0)
    assert ba["estimated_burned_area_ha"] > 0.0
    assert ba["cloud_cover_pct"] > 0.0
    assert ba["is_verified_ground_truth"] is False
    assert ba["data_provenance"] == DataProvenance.SIMULATED.value
    assert ba["burn_polygons_geojson"]["type"] == "FeatureCollection"


def test_multi_satellite_fusion_preserves_confidence_and_detects_conflict(tmp_path: Path) -> None:
    eng = SatelliteFusionEngine(firms_db_path=tmp_path / "missing.sqlite3")
    hist = eng.query_history()
    assert hist["status"] == DataProvenance.UNAVAILABLE.value
    assert hist["count"] == 0

    obs = [
        {
            "observation_id": "v1",
            "source": "VIIRS_SNPP_NRT",
            "latitude": 11.41,
            "longitude": 76.70,
            "confidence": "h",
            "frp_mw": 45.0,
            "observed_at_utc": "2026-12-21T08:00:00Z",
            "fetched_at_utc": "2026-12-21T08:05:00Z",
        },
        {
            "observation_id": "v1",  # duplicate ID
            "source": "VIIRS_SNPP_NRT",
            "latitude": 11.41,
            "longitude": 76.70,
            "confidence": "h",
            "frp_mw": 45.0,
            "observed_at_utc": "2026-12-21T08:00:00Z",
            "fetched_at_utc": "2026-12-21T08:06:00Z",
        },
        {
            "observation_id": "m1",
            "source": "MODIS_NRT",
            "latitude": 11.412,
            "longitude": 76.702,
            "confidence": "l",
            "frp_mw": 12.0,
            "observed_at_utc": "2026-12-21T08:15:00Z",
            "fetched_at_utc": "2026-12-21T08:20:00Z",
        },
    ]
    fused = eng.fuse_observations(obs)
    assert fused["raw_count"] == 3
    assert fused["deduplicated_count"] == 2
    assert len(fused["fused_events"]) == 1
    assert len(fused["conflicts"]) == 1
    assert "FeatureCollection" in eng.export_geojson(obs[:1])
    assert "observation_id,source" in eng.export_csv(obs[:1])


def test_module19_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v19/sources").status_code == 200
    assert client.get("/api/v19/history?format=geojson").status_code == 200
    assert client.get("/api/v19/history?format=csv").status_code == 200
    r_ba = client.post("/api/v19/burned-area/analyze")
    assert r_ba.status_code == 200
    assert r_ba.json()["is_verified_ground_truth"] is False
    assert client.post("/api/v19/fusion").status_code == 200
