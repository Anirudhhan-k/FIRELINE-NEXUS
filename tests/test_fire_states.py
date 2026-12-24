import time

import numpy as np
import pytest

from core.fire_states import (
    BURNED,
    BURNING,
    UNBURNED,
    FireState,
    FireStateManager,
)


def test_default_initialization():
    manager = FireStateManager(shape=(10, 12), default_burn_duration=30.0)

    assert manager.shape == (10, 12)
    assert manager.state.dtype == np.uint8
    assert np.all(manager.state == UNBURNED)
    assert np.all(manager.burn_time == 0)
    assert np.all(np.isinf(manager.ignition_time))
    assert np.all(manager.burn_duration == 30.0)
    assert manager.validate()


@pytest.mark.parametrize("shape", [(1, 1), (100, 100), (20, 35)])
def test_custom_grid_dimensions(shape):
    manager = FireStateManager(shape)

    assert manager.state.shape == shape
    assert manager.ignition_time.shape == shape
    assert manager.burnable_mask.shape == shape


def test_state_constants():
    assert UNBURNED == 0
    assert BURNING == 1
    assert BURNED == 2
    assert FireState.UNBURNED == 0


def test_single_cell_ignition():
    manager = FireStateManager((3, 4))

    assert manager.ignite(1, 2, current_time=5.0)
    assert manager.state[1, 2] == BURNING
    assert manager.ignition_time[1, 2] == 5.0
    assert manager.burn_time[1, 2] == 0.0


def test_multiple_cell_ignition():
    manager = FireStateManager((4, 4))

    points = manager.ignite_multiple([(0, 0), (1, 1), (2, 2)], 3.0)

    assert points == [(0, 0), (1, 1), (2, 2)]
    assert manager.get_active_fire_count() == 3


def test_duplicate_ignition_prevention():
    manager = FireStateManager((3, 3))

    assert manager.ignite(1, 1)
    assert not manager.ignite(1, 1)
    assert manager.ignite_multiple([(1, 1), (1, 1), (0, 0)]) == [(0, 0)]


def test_non_fuel_ignition_rejection():
    burnable = np.ones((3, 3), dtype=bool)
    burnable[1, 1] = False
    manager = FireStateManager((3, 3), burnable_mask=burnable)

    assert not manager.ignite(1, 1)
    assert manager.state[1, 1] == UNBURNED
    assert np.isinf(manager.ignition_time[1, 1])


def test_already_burned_ignition_rejection():
    manager = FireStateManager((2, 2), 10.0)
    assert manager.ignite(0, 0)
    manager.update_burning(10.0)

    assert manager.state[0, 0] == BURNED
    assert not manager.ignite(0, 0)


def test_burning_duration_update():
    manager = FireStateManager((2, 2), 12.0)
    manager.ignite(0, 0)

    manager.update_burning(5.0)

    assert manager.state[0, 0] == BURNING
    assert manager.burn_time[0, 0] == 5.0
    assert manager.simulation_time == 5.0


def test_burning_to_burned_transition():
    manager = FireStateManager((2, 2), 10.0)
    manager.ignite(1, 1)

    manager.update_burning(10.0)

    assert manager.state[1, 1] == BURNED
    assert manager.get_burning_mask()[1, 1] is np.bool_(False)


def test_multiple_simultaneous_burnouts():
    manager = FireStateManager((3, 3), 10.0)
    manager.ignite_multiple([(0, 0), (0, 1), (2, 2)])

    manager.update_burning(10.0)

    assert manager.get_active_fire_count() == 0
    assert manager.get_burned_cell_count() == 3


def test_per_cell_burning_duration():
    durations = np.full((2, 2), 20.0, dtype=np.float32)
    durations[0, 0] = 5.0
    durations[1, 1] = 30.0
    manager = FireStateManager((2, 2), burn_duration=durations)
    manager.ignite_multiple([(0, 0), (1, 1)])

    manager.update_burning(5.0)

    assert manager.state[0, 0] == BURNED
    assert manager.state[1, 1] == BURNING
    manager.update_burning(25.0)
    assert manager.state[1, 1] == BURNED


def test_reset_preserves_configuration():
    burnable = np.ones((3, 3), dtype=bool)
    burnable[0, 0] = False
    manager = FireStateManager((3, 3), 8.0, burnable_mask=burnable)
    manager.ignite(1, 1)
    manager.update_burning(8.0)

    manager.reset()

    assert np.all(manager.state == UNBURNED)
    assert np.all(manager.burn_time == 0)
    assert np.all(np.isinf(manager.ignition_time))
    assert manager.simulation_time == 0.0
    assert manager.burn_duration.shape == (3, 3)
    assert not manager.burnable_mask[0, 0]
    assert manager.validate()


def test_state_queries_are_safe_copies():
    manager = FireStateManager((2, 2))
    manager.ignite(0, 0)

    state = manager.get_state()
    burning = manager.get_burning_mask()
    state[0, 0] = BURNED
    burning[0, 0] = False

    assert manager.state[0, 0] == BURNING
    assert manager.get_active_fire_count() == 1
    assert manager.get_burned_cell_count() == 0
    assert manager.get_unburned_cell_count() == 3
    assert np.array_equal(manager.get_unburned_mask(), manager.state == UNBURNED)


def test_invalid_shapes_and_masks():
    with pytest.raises(ValueError):
        FireStateManager((0, 10))
    with pytest.raises(ValueError):
        FireStateManager((3,))
    with pytest.raises(ValueError):
        FireStateManager((3, 3), burnable_mask=np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError):
        FireStateManager((2, 2), burnable_mask=np.array([[0, 2], [0, 0]]))
    manager = FireStateManager(np.array([2, 3]))
    assert manager.shape == (2, 3)


@pytest.mark.parametrize("row,col", [(-1, 0), (0, -1), (3, 0), (0, 3)])
def test_invalid_coordinates(row, col):
    manager = FireStateManager((3, 3))

    with pytest.raises(IndexError):
        manager.ignite(row, col)


@pytest.mark.parametrize("dt", [-1.0, np.nan, np.inf])
def test_negative_and_invalid_time_intervals(dt):
    manager = FireStateManager((2, 2))

    with pytest.raises(ValueError):
        manager.update_burning(dt)


@pytest.mark.parametrize("duration", [0.0, -1.0, np.nan, np.inf, True])
def test_invalid_duration_rejection(duration):
    with pytest.raises(ValueError):
        FireStateManager((2, 2), duration)


def test_state_validation_detects_mutations():
    manager = FireStateManager((2, 2))
    manager.state[0, 0] = 99

    with pytest.raises(ValueError):
        manager.validate()


def test_reproducible_deterministic_updates():
    def run():
        manager = FireStateManager((5, 5), 12.0)
        manager.ignite_multiple([(1, 1), (2, 2), (3, 3)])
        manager.update_burning(6.0)
        manager.update_burning(6.0)
        return manager.get_state(), manager.ignition_time.copy()

    first_state, first_ignition = run()
    second_state, second_ignition = run()
    np.testing.assert_array_equal(first_state, second_state)
    np.testing.assert_array_equal(first_ignition, second_ignition)


def test_arrays_remain_matching_shapes():
    manager = FireStateManager((7, 9), 15.0)
    assert manager.state.shape == (7, 9)
    assert manager.burn_time.shape == (7, 9)
    assert manager.ignition_time.shape == (7, 9)
    assert manager.burn_duration.shape == (7, 9)
    assert manager.burnable_mask.shape == (7, 9)


def test_vectorized_benchmark_smaller_than_reasonable_limit():
    size = 500
    manager = FireStateManager((size, size), 30.0)
    start = time.perf_counter()
    points = [(r, c) for r in range(0, size, 10) for c in range(0, size, 10)]
    manager.ignite_multiple(points)
    manager.update_burning(30.0)
    elapsed = time.perf_counter() - start

    assert manager.get_burned_cell_count() == len(points)
    assert elapsed < 5.0


@pytest.mark.parametrize("timestamp", [1e300, 1e-50])
def test_invalid_float32_timestamp_rejection(timestamp):
    manager = FireStateManager((2, 2))

    with pytest.raises(ValueError):
        manager.ignite(0, 0, timestamp)


def test_retroactive_ignition_rejection():
    manager = FireStateManager((2, 2))
    manager.update_burning(10.0)

    with pytest.raises(ValueError):
        manager.ignite(0, 0, current_time=5.0)


@pytest.mark.parametrize("dt", [1e300, 1e-50])
def test_float32_interval_rejection(dt):
    manager = FireStateManager((2, 2))

    with pytest.raises(ValueError):
        manager.update_burning(dt)
