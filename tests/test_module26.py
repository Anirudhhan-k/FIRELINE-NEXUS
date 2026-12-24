from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app
from firms.geography import INDIA_BOUNDS, NILGIRIS_BOUNDS
from module26 import FirelineGlobalEngine, check_64x64_grid_compatibility


def test_64x64_grid_compatibility_guard() -> None:
    assert check_64x64_grid_compatibility(NILGIRIS_BOUNDS)["grid_64x64_100m_compatible"] is True
    assert check_64x64_grid_compatibility(INDIA_BOUNDS)["grid_64x64_100m_compatible"] is False


def test_multi_region_comparison_globe_and_demo() -> None:
    eng = FirelineGlobalEngine()
    regs = eng.list_regions(scale="Country")
    assert len(regs) >= 6
    assert all(r["grid_64x64_100m_compatible"] is False for r in regs)

    demo = eng.run_global_e2e_demo(region_a="Nilgiris", region_b="California")
    assert len(demo["comparison"]["regions"]) == 2
    assert demo["compatible_local_simulation"] is not None
    assert demo["compatible_local_simulation"]["burned_area_ha"] >= 1.0

    globe = eng.get_earth_globe_data()
    assert len(globe["saved_monitoring_areas"]) >= 5

    with pytest.raises(KeyError):
        eng.compare_regions(["UnknownRegionXYZ"])


def test_module26_api_endpoints() -> None:
    client = TestClient(app)
    r_reg = client.get("/api/v26/regions?scale=Country")
    assert r_reg.status_code == 200
    assert r_reg.json()["count"] >= 6

    r_cmp = client.post("/api/v26/compare?regions=Nilgiris,California")
    assert r_cmp.status_code == 200
    assert len(r_cmp.json()["regions"]) == 2

    assert client.post("/api/v26/compare?regions=DoesNotExist").status_code == 404
    assert client.get("/api/v26/globe").status_code == 200

    r_demo = client.post("/api/v26/demo/global?region_a=Nilgiris&region_b=California")
    assert r_demo.status_code == 200
    assert r_demo.json()["compatible_local_simulation"] is not None
