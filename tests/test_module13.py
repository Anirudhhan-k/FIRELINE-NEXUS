import json
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from module13 import EnvironmentalGrid, IgnitionRequest, SCENARIOS, UnifiedSimulationConfig, UnifiedSimulationEngine, run_scenario_comparison


def make_grid(rows=4, cols=4, *, wind=0.0, direction=0.0, slope=0.0, fuel=1.0, degree_step=0.001):
    records = []
    for row in range(rows):
        for col in range(cols):
            records.append({
                "cell_id": f"C{row}{col}", "grid_row": row, "grid_col": col,
                "latitude": 11.40 + row * degree_step, "longitude": 76.69 + col * degree_step,
                "elevation_m": 2000.0 + row * slope, "slope_deg": slope,
                "vegetation_type": "scrub", "fuel_load_kg_m2": fuel,
                "air_temperature_c": 30.0, "relative_humidity_pct": 35.0,
                "wind_speed_m_s": wind, "wind_direction_deg": direction,
                "rainfall_24h_mm": 0.0, "drought_index_0_100": 60.0,
                "fire_state": "unburned", "data_provenance": "TEST_FIXTURE",
            })
    return EnvironmentalGrid.from_frame(pd.DataFrame(records))


def test_explicit_row_col_cell_id_and_geo_ignition(tmp_path):
    grid = make_grid()
    engine = UnifiedSimulationEngine(grid, config=UnifiedSimulationConfig(output_dir=str(tmp_path)))
    assert engine.resolve_ignition(IgnitionRequest(row=1, col=1)) == (1, 1)
    assert engine.resolve_ignition(IgnitionRequest(cell_id="C22")) == (2, 2)
    assert engine.resolve_ignition(IgnitionRequest(latitude=11.40101, longitude=76.69201)) == (1, 2)
    with pytest.raises(IndexError): engine.resolve_ignition(IgnitionRequest(row=99, col=0))
    with pytest.raises(ValueError): engine.resolve_ignition(IgnitionRequest(row=0, col=0, latitude=1))


def test_multiple_ignition_and_no_automatic_high_risk_ignition(tmp_path):
    engine = UnifiedSimulationEngine(make_grid(), config=UnifiedSimulationConfig(output_dir=str(tmp_path)))
    with pytest.raises(RuntimeError): engine.step(60)
    accepted = engine.initialize([{"row": 0, "col": 0}, {"row": 3, "col": 3}])
    assert set(accepted) == {(0, 0), (3, 3)}
    assert np.count_nonzero(engine.fire.get_state() == 1) == 2


def test_nonfuel_and_boundary_ignitions_rejected(tmp_path):
    frame = pd.DataFrame([{
        "grid_row": 0, "grid_col": 0, "latitude": 11.4, "longitude": 76.69,
        "elevation_m": 2000, "slope_deg": 0, "vegetation_type": "water", "fuel_load_kg_m2": 0,
        "air_temperature_c": 30, "relative_humidity_pct": 40, "wind_speed_m_s": 0,
        "wind_direction_deg": 0, "rainfall_24h_mm": 0, "drought_index_0_100": 0,
        "fire_state": "unburned",
    }, {
        "grid_row": 0, "grid_col": 1, "latitude": 11.4, "longitude": 76.691,
        "elevation_m": 2000, "slope_deg": 0, "vegetation_type": "scrub", "fuel_load_kg_m2": 1,
        "air_temperature_c": 30, "relative_humidity_pct": 40, "wind_speed_m_s": 0,
        "wind_direction_deg": 0, "rainfall_24h_mm": 0, "drought_index_0_100": 0,
        "fire_state": "unburned",
    }])
    engine = UnifiedSimulationEngine(EnvironmentalGrid.from_frame(frame), config=UnifiedSimulationConfig(output_dir=str(tmp_path)))
    with pytest.raises(ValueError): engine.initialize([{"row": 0, "col": 0}])


def test_directional_wind_and_uphill_slope_influence(tmp_path):
    downwind = UnifiedSimulationEngine(make_grid(wind=8, direction=0), config=UnifiedSimulationConfig(output_dir=str(tmp_path / "w")))
    east = downwind.propagation.calculate_ignition_probability((1, 1), (1, 2), 60)
    west = downwind.propagation.calculate_ignition_probability((1, 1), (1, 0), 60)
    assert east > west
    uphill = UnifiedSimulationEngine(make_grid(slope=5), config=UnifiedSimulationConfig(output_dir=str(tmp_path / "s")))
    uphill_factor = uphill.propagation.calculate_slope_factor((1, 1), (2, 1))
    downhill_factor = uphill.propagation.calculate_slope_factor((1, 1), (0, 1))
    assert uphill_factor > downhill_factor


def test_fuel_exhaustion_and_output_schema(tmp_path):
    engine = UnifiedSimulationEngine(make_grid(fuel=0.01), config=UnifiedSimulationConfig(dt_seconds=60, duration_seconds=60, output_dir=str(tmp_path)))
    engine.initialize([{"row": 1, "col": 1}])
    summary = engine.run()
    assert engine.fire.state[1, 1] == 2
    assert summary["status"] == "completed"
    expected = {"simulation_summary.json", "simulation_timeline.csv", "fire_state_grid.csv",
                "fire_spread_metrics.csv", "burned_area_history.csv", "fire_perimeter.geojson", "simulation_metadata.json",
                "simulation_frames.npz"}
    assert expected.issubset({path.name for path in tmp_path.iterdir()})
    geojson = json.loads((tmp_path / "fire_perimeter.geojson").read_text())
    assert geojson["type"] == "FeatureCollection"


def test_deterministic_seed_and_different_seed_api(tmp_path):
    first = UnifiedSimulationEngine(make_grid(wind=8), config=UnifiedSimulationConfig(dt_seconds=60, duration_seconds=120, random_seed=12, output_dir=str(tmp_path / "x")))
    first.run(ignition_requests=[{"row": 1, "col": 1}])
    # Re-running with the same seed and inputs gives the same state grid.
    repeat = UnifiedSimulationEngine(make_grid(wind=8), config=UnifiedSimulationConfig(dt_seconds=60, duration_seconds=120, random_seed=12, output_dir=str(tmp_path / "z")))
    repeat.run(ignition_requests=[{"row": 1, "col": 1}])
    assert np.array_equal(first.state_array_with_nonfuel(), repeat.state_array_with_nonfuel())


def test_module12_context_and_scenario_comparison(tmp_path):
    risk_path = tmp_path / "dynamic_risk_grid.csv"
    pd.DataFrame({"grid_row": [0], "grid_col": [0], "risk_index_0_100": [99]}).to_csv(risk_path, index=False)
    engine = UnifiedSimulationEngine(make_grid(), config=UnifiedSimulationConfig(output_dir=str(tmp_path / "run")), module12_path=risk_path)
    assert engine.module12 is not None
    comparison = run_scenario_comparison(make_grid(), [{"row": 1, "col": 1}], scenarios=("baseline", "high_wind"),
                                         config=UnifiedSimulationConfig(dt_seconds=60, duration_seconds=60), output_dir=tmp_path / "compare")
    assert set(comparison["scenarios"]) == {"baseline", "high_wind"}
    assert (tmp_path / "compare" / "scenario_comparison.json").exists()


def test_scenario_comparison_contains_all_scenarios_and_is_not_overwritten(tmp_path):
    comparison = run_scenario_comparison(
        make_grid(), [{"row": 1, "col": 1}],
        config=UnifiedSimulationConfig(dt_seconds=60, duration_seconds=60),
        output_dir=tmp_path / "comparison",
    )
    expected = set(SCENARIOS)
    assert set(comparison["scenarios"]) == expected
    artifact = tmp_path / "comparison" / "scenario_comparison.json"
    assert set(json.loads(artifact.read_text())["scenarios"]) == expected
    for name in expected:
        scenario_summary = json.loads((tmp_path / "comparison" / f"scenario_{name}" / "simulation_summary.json").read_text())
        assert scenario_summary["scenario"]["name"] == name

    # A later single run must not destroy the aggregate comparison artifact.
    UnifiedSimulationEngine(make_grid(), scenario="baseline",
                            config=UnifiedSimulationConfig(output_dir=str(tmp_path / "comparison"))).run(
                                ignition_requests=[{"row": 1, "col": 1}], output_dir=tmp_path / "comparison")
    assert set(json.loads(artifact.read_text())["scenarios"]) == expected


def test_missing_environment_values_are_recorded(tmp_path):
    grid = make_grid()
    grid.frame.loc[0, "air_temperature_c"] = np.nan
    rebuilt = EnvironmentalGrid.from_frame(grid.frame)
    assert rebuilt.missing_environment_count == 1
    engine = UnifiedSimulationEngine(rebuilt, config=UnifiedSimulationConfig(output_dir=str(tmp_path)))
    engine.initialize([{"row": 0, "col": 0}])
    assert engine.step(30)["simulation_time"] == 30


def test_burned_cell_remains_in_perimeter_and_fuel_is_reported(tmp_path):
    engine = UnifiedSimulationEngine(
        make_grid(fuel=0.01),
        config=UnifiedSimulationConfig(dt_seconds=60, duration_seconds=60, output_dir=str(tmp_path)),
    )
    summary = engine.run(ignition_requests=[{"row": 1, "col": 1}])
    final = summary["final_snapshot"]
    assert final["burned_area_cells"] == 1
    assert final["perimeter_length_m"] > 0
    assert final["perimeter_coordinates"] == [{"row": 1, "col": 1}]
    assert 0 < summary["fuel_consumed_kg_m2"] <= 0.01


def test_scenario_comparison_contains_actual_metrics_and_scenario_inputs(tmp_path):
    comparison = run_scenario_comparison(
        make_grid(wind=8), [{"row": 1, "col": 1}],
        scenarios=("baseline", "high_wind"),
        config=UnifiedSimulationConfig(dt_seconds=60, duration_seconds=60),
        output_dir=tmp_path / "compare",
    )
    baseline = comparison["scenarios"]["baseline"]
    high_wind = comparison["scenarios"]["high_wind"]
    assert {"burned_cells", "burned_area_ha", "fuel_consumed_kg_m2", "spread_rate_m2_s",
            "perimeter_length_m", "max_spread_distance_m", "duration_seconds"}.issubset(baseline)
    assert baseline["scenario"]["name"] == "baseline"
    assert high_wind["scenario"]["wind_speed_multiplier"] == 1.8
    assert high_wind["physics_diagnostics"]["max_probability"] > baseline["physics_diagnostics"]["max_probability"]


def test_wind_direction_changes_propagation_candidate_hazards(tmp_path):
    east_wind = UnifiedSimulationEngine(
        make_grid(wind=8, direction=0), config=UnifiedSimulationConfig(output_dir=str(tmp_path / "east")),
    )
    west_wind = UnifiedSimulationEngine(
        make_grid(wind=8, direction=180), config=UnifiedSimulationConfig(output_dir=str(tmp_path / "west")),
    )
    east_wind.initialize([{"row": 1, "col": 1}])
    west_wind.initialize([{"row": 1, "col": 1}])
    east_candidate = east_wind.propagation.calculate_spread_candidates(
        [(1, 1)], 60, state_manager=east_wind.fire,
    )
    west_candidate = west_wind.propagation.calculate_spread_candidates(
        [(1, 1)], 60, state_manager=west_wind.fire,
    )
    assert east_candidate[(1, 2)]["probability"] > east_candidate[(1, 0)]["probability"]
    assert west_candidate[(1, 0)]["probability"] > west_candidate[(1, 2)]["probability"]


def test_scenario_humidity_reaches_fuel_moisture_and_hazard(tmp_path):
    baseline = UnifiedSimulationEngine(
        make_grid(wind=8), scenario="baseline", config=UnifiedSimulationConfig(output_dir=str(tmp_path / "base")),
    )
    dry = UnifiedSimulationEngine(
        make_grid(wind=8), scenario="low_humidity", config=UnifiedSimulationConfig(output_dir=str(tmp_path / "dry")),
    )
    assert dry.fuel.fuel_moisture[1, 1] < baseline.fuel.fuel_moisture[1, 1]
    base_hazard = baseline.propagation.calculate_spread_hazard((1, 1), (1, 2), dt=60)
    dry_hazard = dry.propagation.calculate_spread_hazard((1, 1), (1, 2), dt=60)
    assert dry_hazard["fuel_factor"] > base_hazard["fuel_factor"]
    assert dry_hazard["probability"] > base_hazard["probability"]


def test_spread_diagnostics_are_persisted_per_step(tmp_path):
    engine = UnifiedSimulationEngine(
        make_grid(wind=8),
        config=UnifiedSimulationConfig(dt_seconds=10, duration_seconds=20, output_dir=str(tmp_path)),
    )
    engine.run(ignition_requests=[{"row": 1, "col": 1}])
    timeline = pd.read_csv(tmp_path / "simulation_timeline.csv")
    diagnostics = json.loads((tmp_path / "spread_diagnostics.json").read_text())
    assert {"maximum_neighbor_probability", "mean_neighbor_probability", "probability_distribution",
            "successful_spread_attempts", "new_burned_cells", "total_burned_cells"}.issubset(timeline.columns)
    assert len(diagnostics) == 2
    assert diagnostics[-1]["total_burned_cells"] == int(timeline.iloc[-1]["total_burned_cells"])


def test_environmental_sensitivity_is_seed_independent_but_spread_is_stochastic(tmp_path):
    results = []
    first_step_probabilities = []
    successful_attempts = []
    for seed in (1, 42, 99):
        engine = UnifiedSimulationEngine(
            make_grid(rows=7, cols=7, wind=8, degree_step=1e-5),
            config=UnifiedSimulationConfig(dt_seconds=10, duration_seconds=60, random_seed=seed,
                                           output_dir=str(tmp_path / str(seed))),
        )
        summary = engine.run(ignition_requests=[{"row": 3, "col": 3}])
        results.append(summary["final_snapshot"]["burned_area_cells"])
        first_step_probabilities.append(engine.controller.history[0]["maximum_neighbor_probability"])
        successful_attempts.append(sum(item["successful_spread_attempts"] for item in engine.controller.history))
    assert len(set(first_step_probabilities)) == 1
    assert len(set(successful_attempts)) > 1
    assert all(value >= 1 for value in results)
