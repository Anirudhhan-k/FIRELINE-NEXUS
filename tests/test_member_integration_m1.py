from __future__ import annotations

import copy
import inspect
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from integration import (
    MEMBER1_VEG_TO_MEMBER2_FUEL,
    DataAdapter,
    FireAdapter,
    PredictionAdapter,
    ccw_east_toward_to_met_from,
    kmh_to_ms,
    met_from_to_ccw_east_toward,
    ms_to_compass,
    ms_to_kmh,
    utm43n_to_wgs84,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEMBER1_DIR = PROJECT_ROOT / "output"
MEMBER4_DIR = PROJECT_ROOT / "THE_FIRELINE_MEMBER4"


# ---------------------------------------------------------------------------
# Unit, Wind-Convention & CRS Conversion Tests
# ---------------------------------------------------------------------------


def test_wind_speed_unit_conversions():
    assert np.isclose(kmh_to_ms(36.0), 10.0)
    assert np.isclose(ms_to_kmh(10.0), 36.0)
    arr = np.array([0.0, 18.0, 36.0], dtype=np.float32)
    np.testing.assert_allclose(ms_to_kmh(kmh_to_ms(arr)), arr, atol=1e-5)
    with pytest.raises(ValueError):
        kmh_to_ms(-5.0)
    with pytest.raises(ValueError):
        ms_to_kmh(np.nan)


@pytest.mark.parametrize(
    "toward_ccw_east,expected_met_from",
    [
        (0.0, 270.0),    # blowing East  == from West
        (90.0, 180.0),   # blowing North == from South
        (180.0, 90.0),   # blowing West  == from East
        (270.0, 0.0),    # blowing South == from North
        (45.0, 225.0),   # blowing NE    == from SW
    ],
)
def test_wind_direction_convention_conversions(toward_ccw_east, expected_met_from):
    assert np.isclose(ccw_east_toward_to_met_from(toward_ccw_east), expected_met_from)
    assert np.isclose(met_from_to_ccw_east_toward(expected_met_from), toward_ccw_east)


def test_compass_mapping():
    assert ms_to_compass(0.0) == "N"
    assert ms_to_compass(90.0) == "E"
    assert ms_to_compass(180.0) == "S"
    assert ms_to_compass(270.0) == "W"
    assert ms_to_compass(45.0) == "NE"


def test_utm43n_to_wgs84_bounds():
    lat, lon = utm43n_to_wgs84(595000.0, 1225000.0)
    assert 11.0 < lat < 11.2
    assert 75.8 < lon < 76.0


# ---------------------------------------------------------------------------
# Member 1 DataAdapter Tests (real output/ artifacts)
# ---------------------------------------------------------------------------


def test_data_adapter_loads_real_member1_exports():
    adapter = DataAdapter()
    bundle = adapter.load(
        MEMBER1_DIR,
        scenario_id="nilgiris_m1_test",
        wind_direction_ccw_east_toward=45.0,
    )
    assert bundle.grid.shape == (100, 100)
    assert bundle.grid.resolution_m == 100.0
    assert bundle.grid.crs == "EPSG:32643"
    assert bundle.provenance.scenario_id == "nilgiris_m1_test"
    assert bundle.provenance.synthetic is True
    assert bundle.provenance.outdated is True
    assert bundle.wind_direction_source == "entered_scenario"
    assert any("outdated" in w.lower() for w in bundle.provenance.warnings)

    # Verify Member 1 water (4) remapped cleanly to Member 2 non-fuel (0)
    water_mask = bundle.veg_code_m1 == 4
    assert np.any(water_mask)
    assert np.all(bundle.fuel_type_m2[water_mask] == 0)
    assert np.all(~bundle.is_burnable[water_mask])

    # Verify Member 1 sparse (0) remapped to Member 2 sparse vegetation (4)
    sparse_mask = bundle.veg_code_m1 == 0
    assert np.any(sparse_mask)
    assert np.all(bundle.fuel_type_m2[sparse_mask] == MEMBER1_VEG_TO_MEMBER2_FUEL[0])
    assert np.all(bundle.is_burnable[sparse_mask])

    # Verify wind speed unit conversion (km/h -> m/s) matches raw weather.npy / 3.6
    raw_wind_kmh = np.load(MEMBER1_DIR / "weather.npy")[2]
    np.testing.assert_allclose(bundle.wind_speed_m_s, raw_wind_kmh / 3.6, rtol=1e-5)

    # Verify validity mask preserves Member 1's 4 invalid cells
    assert int(np.count_nonzero(~bundle.validity_mask)) == 4


def test_data_adapter_flags_missing_wind_direction():
    bundle = DataAdapter().load(MEMBER1_DIR, scenario_id="no_wdir")
    assert bundle.wind_direction_source == "missing_default"
    assert any("wind direction" in w.lower() for w in bundle.provenance.warnings)


def test_data_adapter_rejects_outdated_and_invalid_when_strict():
    with pytest.raises(ValueError, match="outdated"):
        DataAdapter().load(MEMBER1_DIR, require_fresh=True)
    with pytest.raises(ValueError, match="validity_mask"):
        DataAdapter().load(MEMBER1_DIR, require_all_valid=True)


def test_data_adapter_rejects_corrupted_weather_shape(tmp_path: Path):
    # Copy real exports into tmp_path and corrupt weather.npy shape
    for name in DataAdapter.REQUIRED_FILES:
        shutil.copy(MEMBER1_DIR / name, tmp_path / name)
    np.save(tmp_path / "weather.npy", np.zeros((2, 100, 100), dtype=np.float32))
    with pytest.raises(ValueError, match="weather.npy shape"):
        DataAdapter().load(tmp_path)


def test_data_adapter_rejects_nan_terrain(tmp_path: Path):
    for name in DataAdapter.REQUIRED_FILES:
        shutil.copy(MEMBER1_DIR / name, tmp_path / name)
    arr = np.load(tmp_path / "terrain.npy")
    arr[5, 5] = np.nan
    np.save(tmp_path / "terrain.npy", arr)
    with pytest.raises(ValueError, match="NaN"):
        DataAdapter().load(tmp_path)


# ---------------------------------------------------------------------------
# Member 1 -> Member 2 -> Member 3 End-to-End Integration Test
# ---------------------------------------------------------------------------


def test_end_to_end_member1_member2_member3_pipeline():
    scenario_id = "m1_end_to_end_scenario"

    # 1. Load real Member 1 outputs via DataAdapter
    env = DataAdapter().load(
        MEMBER1_DIR,
        scenario_id=scenario_id,
        wind_direction_ccw_east_toward=45.0,
    )

    # 2. Initialize real Member 2 SimulationController from Member 1 outputs
    fire_adapter = FireAdapter(env, random_seed=42)
    assert fire_adapter.controller.landscape.elevation.shape == env.grid.shape
    assert fire_adapter.controller.landscape.cell_size == env.grid.resolution_m
    np.testing.assert_array_equal(fire_adapter.controller.landscape.elevation, env.elevation_m)
    np.testing.assert_array_equal(fire_adapter.controller.landscape.fuel_type, env.fuel_type_m2)

    valid = env.validity_mask
    assert np.isclose(
        fire_adapter.controller.weather.get_temperature(),
        float(np.mean(env.temperature_c[valid])),
        atol=1e-4,
    )
    assert np.isclose(
        fire_adapter.controller.weather.get_humidity(),
        float(np.mean(env.humidity_pct[valid])),
        atol=1e-4,
    )
    assert np.isclose(
        fire_adapter.controller.wind.get_wind_speed(),
        float(np.mean(env.wind_speed_m_s[valid])),
        atol=1e-4,
    )

    # Pick a guaranteed burnable cell near the center of Member 1's terrain
    burnable_coords = np.argwhere(env.is_burnable)
    center = np.array([50, 50])
    chosen_idx = int(np.argmin(np.linalg.norm(burnable_coords - center, axis=1)))
    ig_row, ig_col = int(burnable_coords[chosen_idx][0]), int(burnable_coords[chosen_idx][1])
    accepted = fire_adapter.ignite([(ig_row, ig_col)], current_time=0.0)
    assert accepted == [(ig_row, ig_col)]

    # Advance Member 2 physically by 300s
    fire_snap = fire_adapter.step(300.0)
    assert fire_snap.simulation_time_s == 300.0
    assert fire_snap.scenario_id == scenario_id
    assert fire_snap.grid == env.grid
    # Member 3 non-burnable encoding check
    assert np.all(fire_snap.fire_state_m3[~env.is_burnable] == 4)

    # 3. Feed real Member 1 + Member 2 outputs into real Member 3 predictive_ai
    pred_adapter = PredictionAdapter()
    pred_in = pred_adapter.build_input(env, fire_snap, crop_to_64=False)
    assert pred_in.environment["fuel"].shape == (100, 100)
    assert np.allclose(
        pred_in.environment["wind_direction"],
        ccw_east_toward_to_met_from(fire_snap.wind_direction_ccw_east_toward),
    )

    pred_out = pred_adapter.run(
        env,
        fire_snap,
        monte_carlo_runs=5,
        forecast_minutes=(10, 30, 60),
        seed=42,
    )
    assert pred_out.scenario_id == scenario_id
    assert pred_out.risk_map.shape == (100, 100)
    assert pred_out.risk_class.shape == (100, 100)
    # Non-burnable water cells must be NaN in Member 3 risk_map and "Non-burnable" in risk_class
    assert np.all(np.isnan(pred_out.risk_map[~env.is_burnable]))
    assert np.all(pred_out.risk_class[~env.is_burnable] == "Non-burnable")
    assert np.all(np.isfinite(pred_out.risk_map[env.is_burnable]))
    assert float(np.nanmin(pred_out.risk_map)) >= 0.0
    assert float(np.nanmax(pred_out.risk_map)) <= 1.0

    # Real Member 3 CA forecast & Monte Carlo outputs on exact 64x64 active-fire window
    assert pred_out.window_grid is not None
    assert pred_out.window_grid.shape == (64, 64)
    assert pred_out.window_grid.crs == env.grid.crs
    assert set(pred_out.predicted_fire) == {10, 30, 60}
    for state in pred_out.predicted_fire.values():
        assert state.shape == (64, 64)
    assert pred_out.burn_probability.shape == (64, 64)
    assert np.all((pred_out.burn_probability >= 0.0) & (pred_out.burn_probability <= 1.0))
    np.testing.assert_allclose(
        pred_out.uncertainty_map,
        pred_out.burn_probability * (1.0 - pred_out.burn_probability),
    )
    # Member 3 does NOT fabricate ML training or ground-truth evaluation
    assert pred_out.random_forest_status["status"] == "NOT TRAINED"
    assert "UNAVAILABLE" in pred_out.evaluation_metrics["status"]
    assert any("64x64" in w for w in pred_out.warnings)


def test_prediction_adapter_rejects_mismatched_scenario_or_crs():
    env = DataAdapter().load(MEMBER1_DIR, scenario_id="scen_a", wind_direction_ccw_east_toward=90.0)
    fire_snap = FireAdapter(env).export_snapshot()

    wrong_scen = copy.copy(fire_snap)
    wrong_scen.scenario_id = "scen_b"
    with pytest.raises(ValueError, match="Scenario mismatch"):
        PredictionAdapter().build_input(env, wrong_scen)

    wrong_crs_grid = copy.copy(fire_snap.grid)
    object.__setattr__(wrong_crs_grid, "crs", "EPSG:4326")
    wrong_crs_snap = copy.copy(fire_snap)
    wrong_crs_snap.grid = wrong_crs_grid
    with pytest.raises(ValueError, match="CRS mismatch"):
        PredictionAdapter().build_input(env, wrong_crs_snap)


# ---------------------------------------------------------------------------
# Read-only Member 4 Public Interface Contract Verification
# ---------------------------------------------------------------------------


def test_member4_public_interfaces_verified_untouched():
    if str(MEMBER4_DIR) not in sys.path:
        sys.path.insert(0, str(MEMBER4_DIR))
    import agents as m4_agents  # type: ignore[import-not-found]
    import models as m4_models  # type: ignore[import-not-found]
    import optimizer as m4_optimizer  # type: ignore[import-not-found]
    import resource_manager as m4_rm  # type: ignore[import-not-found]
    import simulation_engine as m4_sim  # type: ignore[import-not-found]

    for fn_name in ("create_agents", "get_available_agents", "calculate_distance", "estimate_travel_metrics"):
        assert callable(getattr(m4_agents, fn_name))
    for fn_name in (
        "calculate_fire_priority",
        "nearest_deployment",
        "optimized_deployment",
        "reallocate_agents",
        "get_deployment_results",
    ):
        assert callable(getattr(m4_optimizer, fn_name))
    assert callable(getattr(m4_rm, "update_agent_resources"))
    assert callable(getattr(m4_rm, "evaluate_mission_feasibility"))
    assert hasattr(m4_models, "FireIncident")
    assert hasattr(m4_models, "fires_from_records")

    sig = inspect.signature(m4_sim.WildfireCoordinationSimulator.__init__)
    for param in ("fires", "agents", "strategy", "weights", "config", "seed", "auto_deploy", "scenario_name"):
        assert param in sig.parameters
