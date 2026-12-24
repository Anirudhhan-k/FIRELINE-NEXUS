import json
from pathlib import Path

import numpy as np
import pytest

from core.fire_states import FireStateManager
from core.ignition import IgnitionManager


def make_manager(shape=(5, 6), seed=42):
    burnable = np.ones(shape, dtype=bool)
    fuel_type = np.ones(shape, dtype=np.uint8)
    remaining = np.ones(shape, dtype=np.float32)
    landscape = type(
        "LandscapeStub",
        (),
        {
            "is_burnable": burnable,
            "fuel_type": fuel_type,
            "fuel_remaining": remaining,
        },
    )()
    fire = FireStateManager(
        shape,
        30.0,
        burnable_mask=burnable,
    )
    return IgnitionManager(landscape, fire, random_seed=seed), landscape, fire


def test_valid_single_selection():
    manager, *_ = make_manager()
    result = manager.select_ignition_point(2, 3)
    assert result["success"]


@pytest.mark.parametrize("row,col", [(-1, 2), (5, 2), (2, 6)])
def test_invalid_row_and_column(row, col):
    manager, *_ = make_manager()
    assert not manager.validate_ignition_point(row, col)["success"]


@pytest.mark.parametrize("row,col", [(2.5, 2), (True, 2), (2, "3")])
def test_invalid_coordinate_types(row, col):
    manager, *_ = make_manager()
    assert not manager.validate_ignition_point(row, col)["success"]


def test_non_fuel_location():
    manager, landscape, _ = make_manager()
    landscape.fuel_type[2, 2] = 0
    landscape.is_burnable[2, 2] = False
    manager.fuel_type = landscape.fuel_type
    manager.burnable_mask = landscape.is_burnable
    result = manager.validate_ignition_point(2, 2)
    assert not result["success"]


def test_no_remaining_fuel():
    manager, landscape, _ = make_manager()
    landscape.fuel_remaining[1, 1] = 0
    assert not manager.validate_ignition_point(1, 1)["success"]


def test_already_burning_rejection():
    manager, _, fire = make_manager()
    fire.ignite(2, 2)
    assert "burning" in manager.validate_ignition_point(2, 2)["reason"].lower()


def test_already_burned_rejection():
    manager, _, fire = make_manager()
    fire.ignite(2, 2)
    fire.update_burning(30)
    assert "burned" in manager.validate_ignition_point(2, 2)["reason"].lower()


def test_multiple_selection():
    manager, *_ = make_manager()
    result = manager.select_multiple_ignition_points(
        [(1, 1), (2, 2), (3, 3)]
    )
    assert result["accepted"] == [(1, 1), (2, 2), (3, 3)]


def test_duplicate_coordinate_removal():
    manager, *_ = make_manager()
    result = manager.select_multiple_ignition_points(
        [(1, 1), (1, 1), (2, 2)]
    )
    assert result["accepted"] == [(1, 1), (2, 2)]
    assert len(result["rejected"]) == 1


def test_invalid_multiple_point_handling():
    manager, *_ = make_manager()
    result = manager.select_multiple_ignition_points(
        [(1, 1), (-1, 2), "bad"]
    )
    assert len(result["accepted"]) == 1
    assert len(result["rejected"]) == 2


def test_random_single():
    manager, *_ = make_manager()
    result = manager.select_random_ignition_point()
    assert result["success"]


def test_random_multiple():
    manager, *_ = make_manager()
    result = manager.select_random_ignition_points(5)
    assert len(result["accepted"]) == 5
    assert len(set(result["accepted"])) == 5


def test_random_seed_reproducibility():
    first, *_ = make_manager(seed=123)
    second, *_ = make_manager(seed=123)
    assert (
        first.select_random_ignition_points(10)
        == second.select_random_ignition_points(10)
    )


def test_no_burnable_cells():
    burnable = np.zeros((3, 3), dtype=bool)
    fuel_type = np.zeros((3, 3), dtype=np.uint8)
    landscape = type(
        "NoFuel",
        (),
        {"is_burnable": burnable, "fuel_type": fuel_type},
    )()
    fire = FireStateManager((3, 3), 30.0, burnable_mask=burnable)
    manager = IgnitionManager(landscape, fire)
    assert not manager.select_random_ignition_point()["success"]


def test_random_count_exceeding_available():
    manager, *_ = make_manager(shape=(2, 2))
    result = manager.select_random_ignition_points(5)
    assert result["accepted"] == []


@pytest.mark.parametrize("count", [-1, 1.5, True])
def test_invalid_random_count(count):
    manager, *_ = make_manager()
    with pytest.raises(ValueError):
        manager.select_random_ignition_points(count)


def test_successful_ignition_through_module_two():
    manager, _, fire = make_manager()
    event = manager.ignite(2, 3, simulation_time=5)
    assert event["status"] == "IGNITED"
    assert fire.get_burning_mask()[2, 3]


def test_failed_ignition_handling():
    manager, landscape, _ = make_manager()
    landscape.is_burnable[2, 3] = False
    manager.burnable_mask = landscape.is_burnable
    assert manager.ignite(2, 3)["status"] == "FAILED"


def test_ignition_history_recording():
    manager, *_ = make_manager()
    manager.ignite(1, 1)
    manager.ignite(2, 2)
    assert len(manager.get_ignition_history()) == 2


def test_simulation_time_recording():
    manager, *_ = make_manager()
    event = manager.ignite(1, 1, simulation_time=120)
    assert event["simulation_time"] == 120


@pytest.mark.parametrize(
    "scenario",
    [
        "SINGLE_POINT",
        "MULTIPLE_POINTS",
        "RANDOM_SINGLE",
        "RANDOM_MULTIPLE",
        "USER_DEFINED",
    ],
)
def test_scenario_initialization(scenario):
    manager, *_ = make_manager()
    kwargs = {}
    if scenario == "SINGLE_POINT":
        kwargs["point"] = (1, 1)
    elif scenario in ("MULTIPLE_POINTS", "USER_DEFINED"):
        kwargs["points"] = [(1, 1), (2, 2)]
    elif scenario == "RANDOM_MULTIPLE":
        kwargs["count"] = 2
    result = manager.initialize_ignition(scenario, 10, **kwargs)
    assert result["scenario"] == scenario


def test_reset_behaviour():
    manager, *_ = make_manager()
    manager.ignite(1, 1)
    manager.reset()
    assert manager.get_ignition_history() == []
    assert manager.ignition_scenario == "NONE"


def test_no_direct_state_mutation():
    manager, _, fire = make_manager()
    before = fire.get_state().copy()
    manager.ignite(1, 1)
    assert not np.array_equal(before, fire.get_state())
    assert np.asarray(fire.state).dtype == np.uint8


def test_ignition_summary():
    manager, *_ = make_manager()
    manager.ignite(1, 1)
    manager.ignite(-1, 1)
    summary = manager.get_ignition_summary()
    assert summary["successfully_ignited_cells"] == 1
    assert summary["failed_ignition_attempts"] >= 1


def test_geographic_metadata_conversion():
    manager, _, _ = make_manager()
    manager.geospatial_metadata = {
        "lat_min": 0,
        "lat_max": 10,
        "lon_min": 20,
        "lon_max": 30,
    }
    assert manager.convert_geographic_to_grid(10, 20) == (0, 0)


def test_geographic_without_metadata():
    manager, *_ = make_manager()
    with pytest.raises(RuntimeError):
        manager.convert_geographic_to_grid(1, 1)


def test_invalid_geographic_coordinate():
    manager, *_ = make_manager()
    manager.geospatial_metadata = {
        "lat_min": 0,
        "lat_max": 10,
        "lon_min": 20,
        "lon_max": 30,
    }
    with pytest.raises(ValueError):
        manager.convert_geographic_to_grid(11, 25)


def test_export_history(tmp_path: Path):
    manager, *_ = make_manager()
    manager.ignite(1, 1)
    exported = manager.export_history(tmp_path)
    assert Path(exported["csv"]).exists()
    assert Path(exported["json"]).exists()
    payload = json.loads(Path(exported["json"]).read_text(encoding="utf-8"))
    assert "summary" in payload
    assert "history" in payload


def test_summary_requested_count_is_not_double_counted():
    manager, *_ = make_manager()
    manager.ignite(1, 1)
    manager.ignite(-1, 1)
    summary = manager.get_ignition_summary()
    assert summary["total_requested_points"] == 2


@pytest.mark.parametrize("time_value", [np.nan, np.inf, -1])
def test_invalid_simulation_time_rejection(time_value):
    manager, *_ = make_manager()
    with pytest.raises(ValueError):
        manager.ignite(1, 1, simulation_time=time_value)


def test_string_geographic_coordinate_rejection():
    manager, *_ = make_manager()
    manager.geospatial_metadata = {
        "lat_min": 0,
        "lat_max": 10,
        "lon_min": 20,
        "lon_max": 30,
    }
    with pytest.raises(ValueError):
        manager.convert_geographic_to_grid("bad", 25)
