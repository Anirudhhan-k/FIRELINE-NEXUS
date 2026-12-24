from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app
from module24 import MODULE_INVENTORY, UnifiedCommandCenter


def test_module_inventory_and_operational_overview() -> None:
    cc = UnifiedCommandCenter()
    inv = cc.get_module_inventory()
    assert len(inv) == len(MODULE_INVENTORY)
    assert any(m["module"] == "M24" for m in inv)

    ov = cc.get_operational_overview()
    assert ov["module_count"] == len(MODULE_INVENTORY)
    assert ov["source_status_labels"]["terrain_and_environment"] == "CACHED-SIMULATED"
    assert ov["source_status_labels"]["emergency_fleet"] == "CACHED-SIMULATED"


def test_grid_cell_inspector_and_e2e_nilgiris_demo() -> None:
    cc = UnifiedCommandCenter()
    cell = cc.inspect_grid_cell(30, 30)
    assert cell["grid_spec"]["rows"] == 64
    assert cell["grid_spec"]["resolution_m"] == 100.0
    assert cell["cell"]["provenance"] == "CACHED-SIMULATED"

    with pytest.raises(ValueError):
        cc.inspect_grid_cell(99, 0)

    demo = cc.run_nilgiris_e2e_demo(steps=4, seed=42)
    assert demo["classification"] == "DEMONSTRATION_SIMULATED_AND_CACHED"
    assert demo["is_live_operational_deployment"] is False
    assert demo["requires_human_authorization"] is True
    assert demo["emergency_and_protection"]["automated_public_evacuation_disabled"] is True
    assert demo["simulation_summary"]["final_burned_area_ha"] >= 1.0


def test_module24_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v24/overview").status_code == 200
    r_mod = client.get("/api/v24/modules")
    assert r_mod.status_code == 200
    assert r_mod.json()["count"] >= 15

    assert client.get("/api/v24/grid-cell?row=30&col=30").status_code == 200
    assert client.get("/api/v24/grid-cell?row=99&col=30").status_code == 400

    r_demo = client.post("/api/v24/demo/nilgiris?steps=3&seed=42")
    assert r_demo.status_code == 200
    assert r_demo.json()["is_live_operational_deployment"] is False
