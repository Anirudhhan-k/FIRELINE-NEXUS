import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import app
from module14 import Module14Config, Module14Engine
from module14.data_loader import Module14InputError, load_csv, validate_coordinate
from module14.infrastructure import exposure_records
from module14.resources import allocate_resources


def _module13_fixture(root: Path) -> Path:
    root.mkdir()
    scenarios = ["baseline", "high_wind", "low_humidity", "high_temperature", "drought", "combined_extreme"]
    aggregate = {"scenarios": {name: {"burned_area_ha": 1.0, "max_spread_distance_m": 0.0} for name in scenarios}}
    (root / "scenario_comparison.json").write_text(json.dumps(aggregate))
    for name in scenarios:
        path = root / f"scenario_{name}"
        path.mkdir()
        pd.DataFrame([{"simulation_time": 60, "burned_area_cells": 1, "burned_area_ha": 1.0, "spread_rate_m2_s": 0.0}]).to_csv(path / "simulation_timeline.csv", index=False)
        pd.DataFrame([{"grid_row": 0, "grid_col": 0, "latitude": 11.4, "longitude": 76.69, "fire_state": 2}]).to_csv(path / "fire_state_grid.csv", index=False)
        (path / "simulation_summary.json").write_text(json.dumps({"scenario": {"name": name}, "burned_area_ha": 1.0}))
    (root / "fire_perimeter.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [{
        "type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [[[76.689, 11.399], [76.691, 11.399], [76.691, 11.401], [76.689, 11.401], [76.689, 11.399]]]}}
    ]}))
    return root


def test_coordinate_and_schema_validation(tmp_path):
    assert validate_coordinate(11.4, 76.7) == (11.4, 76.7)
    assert validate_coordinate(100, 76.7) is None
    with pytest.raises(Module14InputError):
        load_csv(tmp_path / "missing.csv")


def test_infrastructure_exposure_is_screening_only():
    perimeter = {"type": "FeatureCollection", "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [[[76.69, 11.40], [76.691, 11.40], [76.691, 11.401], [76.69, 11.401], [76.69, 11.40]]]}}]}
    rows, invalid = exposure_records([{"id": "hospital-1", "name": "Clinic", "latitude": 11.4005, "longitude": 76.6905, "source": "fixture"}, {"id": "bad", "latitude": 100, "longitude": 0}], perimeter, Module14Config(proximity_critical_m=500), "infrastructure")
    assert invalid == 1
    assert rows[0]["exposure_status"] == "potentially_exposed_screening_only"
    assert rows[0]["exposure_category"] == "critical_proximity"


def test_resource_allocation_respects_capacity():
    allocations, unmet = allocate_resources(
        [{"resource_id": "engine-1", "latitude": 11.4, "longitude": 76.69, "capacity": 1}],
        [{"demand_id": "village-1", "latitude": 11.4, "longitude": 76.69, "demand": 2, "priority_score": 10}],
    )
    assert allocations[0]["allocated_capacity"] == 1
    assert unmet[0]["unmet_capacity"] == 1


def test_module14_end_to_end_outputs_all_required_files(tmp_path):
    module13 = _module13_fixture(tmp_path / "module13")
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    pd.DataFrame([{"id": "v1", "name": "Village", "latitude": 11.4005, "longitude": 76.6905, "population": 100, "source": "fixture"}]).to_csv(input_dir / "settlements.csv", index=False)
    result = Module14Engine(Module14Config(module13_dir=module13, input_dir=input_dir, output_dir=tmp_path / "out")).analyze()
    assert result.overview["scenario_count"] == 6
    assert result.settlement_risk[0]["exposure_status"] == "potentially_exposed_screening_only"
    expected = {"module14_summary.json", "infrastructure_exposure.csv", "impact_forecast.csv", "settlement_risk.csv",
                "evacuation_priorities.csv", "resource_allocation.csv", "alerts.json", "decision_report.json",
                "threat_zones.geojson", "module14_metadata.json"}
    assert expected.issubset({p.name for p in (tmp_path / "out").iterdir()})
    assert "record_id" in pd.read_csv(tmp_path / "out" / "infrastructure_exposure.csv").columns
    assert "scenario" in pd.read_csv(tmp_path / "out" / "impact_forecast.csv").columns
    json.loads((tmp_path / "out" / "threat_zones.geojson").read_text())


def test_module14_api_smoke():
    client = TestClient(app)
    assert client.get("/api/v14/health").status_code == 200
    assert client.post("/api/v14/analyze").status_code == 200
    assert client.get("/api/v14/overview").status_code == 200
    assert client.get("/api/v14/exports").status_code == 200
