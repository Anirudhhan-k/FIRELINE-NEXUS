import json
from pathlib import Path

import numpy as np
import pytest

from core.fire_states import FireStateManager
from core.fuel import FuelEngine
from core.landscape import Landscape
from core.propagation import FirePropagationEngine
from core.simulation import SimulationController
from core.terrain import TerrainEngine
from core.weather import WeatherEngine
from core.wind import WindEngine
from core.geospatial import GeospatialAdapter
from core.scenario_runner import ScenarioRunner, SCENARIOS


def make_controller(shape=(24, 24)):
    landscape = Landscape(
        rows=shape[0],
        cols=shape[1],
        cell_size=30,
        seed=42,
    ).generate()
    terrain = TerrainEngine(landscape.elevation, landscape.cell_size)
    terrain.calculate_gradient()
    terrain.calculate_slope()
    fuel = FuelEngine(
        landscape.fuel_type,
        fuel_load=landscape.fuel_load,
        fuel_moisture=landscape.fuel_moisture,
        is_burnable=landscape.is_burnable,
    )
    fire = FireStateManager(
        shape,
        21600,
        burnable_mask=landscape.is_burnable,
    )
    weather = WeatherEngine(scenario="NORMAL", random_seed=42)
    wind = WindEngine(scenario="MODERATE_WIND", random_seed=42)
    propagation = FirePropagationEngine(
        landscape,
        terrain,
        fuel,
        weather,
        wind,
        random_seed=42,
    )
    return SimulationController(
        landscape,
        fire,
        terrain,
        fuel,
        weather,
        wind,
        propagation,
    )


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_synthetic_scenario_runs(name):
    result = ScenarioRunner(make_controller()).run(
        name,
        duration_seconds=900,
        dt=900,
    )
    assert result["data_status"] == "synthetic"
    assert result["scenario"] == name
    assert len(result["snapshots"]) == 1
    assert result["initial_conditions"]["weather"]["temperature"] == (
        SCENARIOS[name]["temperature"]
    )
    assert result["initial_conditions"]["weather"]["humidity"] == (
        SCENARIOS[name]["humidity"]
    )
    assert result["final_ai_assessment"]["model_status"] == (
        "transparent_heuristic_not_trained"
    )
    assert result["final_decision_support"]["decision_status"] == (
        "human_approval_required"
    )
    assert result["validation_status"] == (
        "synthetic_simulation_not_independent_validation"
    )
    assert result["performance"]["step_count"] == 1
    assert len(result["risk_timeline"]) == 1


def test_changing_wind_scenario_applies_direction_profile():
    result = ScenarioRunner(make_controller()).run(
        "STEEP_CHANGING_WIND",
        duration_seconds=900,
        dt=900,
    )
    assert result["initial_conditions"]["wind"]["wind_direction"] == 135.0
    assert result["snapshots"][-1]["wind_snapshot"]["wind_direction"] == 315.0


def test_settlement_scenario_flags_asset_exposure():
    result = ScenarioRunner(make_controller()).run(
        "SETTLEMENT_APPROACH",
        duration_seconds=900,
        dt=900,
    )
    assert result["initial_ai_assessment"]["threatened_settlements"]
    assert result["initial_ai_assessment"]["current_risk_score"] >= 60


def test_scenario_runner_rejects_unknown():
    with pytest.raises(ValueError):
        ScenarioRunner(make_controller()).run("UNKNOWN")


def test_geospatial_npy_adapter(tmp_path: Path):
    elevation = np.ones((4, 5), dtype=np.float32) * 100
    elevation_path = tmp_path / "elevation.npy"
    np.save(elevation_path, elevation)
    adapter = GeospatialAdapter(
        {
            "lat_min": 11.0,
            "lat_max": 11.5,
            "lon_min": 76.0,
            "lon_max": 76.5,
        }
    )
    loaded, metadata = adapter.load_npy_elevation(elevation_path)
    assert loaded.shape == (4, 5)
    assert metadata["data_source"] == "manually_provided_npy"


def test_geospatial_lat_lon_conversion():
    adapter = GeospatialAdapter(
        {
            "lat_min": 11.0,
            "lat_max": 11.5,
            "lon_min": 76.0,
            "lon_max": 76.5,
        }
    )
    assert adapter.grid_from_lat_lon(11.25, 76.25, (4, 5)) == (2, 2)


def test_geospatial_outside_extent_rejected():
    adapter = GeospatialAdapter(
        {
            "lat_min": 11.0,
            "lat_max": 11.5,
            "lon_min": 76.0,
            "lon_max": 76.5,
        }
    )
    with pytest.raises(ValueError):
        adapter.grid_from_lat_lon(12.0, 76.25, (4, 5))
