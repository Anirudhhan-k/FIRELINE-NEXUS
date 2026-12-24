from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import app
from module16.models import DataProvenance
from module18 import Module18DigitalTwin, build_3d_terrain_mesh, query_elevation_cell


def test_terrain_geometry_lod_and_elevation_inspector() -> None:
    t0 = time.perf_counter()
    mesh_full = build_3d_terrain_mesh("output", downsample_stride=1, exaggeration=2.5)
    dt = time.perf_counter() - t0
    assert mesh_full["shape"] == [64, 64]
    assert mesh_full["crs"] == "EPSG:32643"
    assert mesh_full["provenance"] == DataProvenance.CACHED.value
    assert np.all((mesh_full["hillshade"] >= 0.0) & (mesh_full["hillshade"] <= 1.0))
    assert dt < 5.0

    mesh_lod = build_3d_terrain_mesh("output", downsample_stride=2, exaggeration=2.5)
    assert mesh_lod["shape"] == [32, 32]

    cell = query_elevation_cell(30, 30)
    assert cell["landform_class"] in {"RIDGE", "VALLEY", "SLOPE_PLAIN"}
    assert 11.0 <= cell["latitude"] <= 12.0
    assert 76.0 <= cell["longitude"] <= 77.0

    with pytest.raises(ValueError):
        query_elevation_cell(99, 0)


def test_digital_twin_layers_and_fire_timeline_sync() -> None:
    twin = Module18DigitalTwin("output")
    veg = twin.get_vegetation_layer(stride=2)
    assert veg["veg_code"].shape == (32, 32)
    assert veg["provenance"]["vegetation_classification"] == DataProvenance.CACHED.value

    wx = twin.get_weather_layer(stride=2)
    assert wx["temperature_c"].shape == (32, 32)
    assert wx["provenance"] == DataProvenance.CACHED.value

    infra = twin.get_infrastructure_layer()
    assert infra["hospitals_and_buildings"]["status"] == DataProvenance.UNKNOWN.value
    assert len(infra["water_sources"]) >= 1

    sim = twin.simulate_fire_timeline(steps=4, exaggeration=2.0)
    assert sim["provenance"] == DataProvenance.SIMULATED.value
    assert len(sim["frames"]) == 5
    assert sim["frames"][0]["time_minutes"] == 0
    assert sim["frames"][4]["time_minutes"] == 40
    assert sim["frames"][4]["burned_area_ha"] >= sim["frames"][0]["burned_area_ha"]


def test_module18_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v18/metadata").status_code == 200
    r_terr = client.get("/api/v18/terrain?stride=4&exaggeration=2.0")
    assert r_terr.status_code == 200
    assert r_terr.json()["shape"] == [16, 16]

    assert client.get("/api/v18/elevation?row=30&col=30").status_code == 200
    assert client.get("/api/v18/elevation?row=99&col=30").status_code == 400
    assert client.get("/api/v18/layers/vegetation").status_code == 200
    assert client.get("/api/v18/layers/weather").status_code == 200
    assert client.get("/api/v18/layers/infrastructure").status_code == 200

    r_sim = client.post("/api/v18/simulate-timeline?steps=3")
    assert r_sim.status_code == 200
    assert len(r_sim.json()["frames"]) == 4
