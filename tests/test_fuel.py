import time

import numpy as np
import pytest

from core.fuel import FuelEngine
from core.landscape import Landscape


def test_initialization():
    fuel_type = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    engine = FuelEngine(fuel_type=fuel_type)

    assert engine.shape == (2, 2)
    assert engine.fuel_type.dtype == np.uint8
    assert engine.validate()


@pytest.mark.parametrize(
    "invalid_type",
    [
        np.array([[5]]),
        np.array([[-1]], dtype=np.int16),
        np.array([[256]], dtype=np.int32),
        np.array([[0.5]]),
    ],
)
def test_invalid_fuel_classification(invalid_type):
    with pytest.raises(ValueError):
        FuelEngine(fuel_type=invalid_type)


def test_fuel_load_generation_and_units():
    fuel_type = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    engine = FuelEngine(fuel_type=fuel_type)
    load = engine.calculate_fuel_load()

    assert load[0, 0] == 0
    assert load[0, 1] == pytest.approx(0.35)
    assert load[1, 0] == pytest.approx(0.75)
    assert load[1, 1] == pytest.approx(1.25)


def test_fuel_moisture_initialization_and_bounds():
    moisture = np.array([[0.0, 0.5], [1.0, 0.2]], dtype=np.float32)
    engine = FuelEngine(
        fuel_type=np.ones((2, 2), dtype=np.uint8),
        fuel_moisture=moisture,
    )

    np.testing.assert_array_equal(engine.calculate_fuel_moisture(), moisture)
    assert engine.validate_moisture()


@pytest.mark.parametrize("bad_moisture", [-0.1, 1.1, np.nan, np.inf])
def test_moisture_bounds(bad_moisture):
    with pytest.raises(ValueError):
        FuelEngine(
            fuel_type=np.ones((1, 1), dtype=np.uint8),
            fuel_moisture=np.array([[bad_moisture]], dtype=np.float32),
        )


def test_non_fuel_handling():
    engine = FuelEngine(
        fuel_type=np.array([[0]], dtype=np.uint8),
        fuel_load=np.array([[0]], dtype=np.float32),
        fuel_moisture=np.array([[0]], dtype=np.float32),
    )

    assert engine.calculate_fuel_load()[0, 0] == 0
    assert engine.calculate_flammability()[0, 0] == 0
    assert engine.remaining_fuel[0, 0] == 0
    assert engine.burn_duration[0, 0] == 0


def test_grass_shrub_forest_sparse_fuels():
    types = np.array([[1, 2], [3, 4]], dtype=np.uint8)
    engine = FuelEngine(fuel_type=types)

    load = engine.calculate_fuel_load()
    assert np.unique(load).tolist() == pytest.approx([0.2, 0.35, 0.75, 1.25])
    assert np.all(engine.flammability[types != 0] > 0)


def test_zero_fuel_load_flammability():
    engine = FuelEngine(
        fuel_type=np.array([[1]], dtype=np.uint8),
        fuel_load=np.array([[0]], dtype=np.float32),
    )

    assert engine.calculate_flammability()[0, 0] == 0


def test_high_moisture_reduces_flammability():
    low = FuelEngine(
        fuel_type=np.ones((2, 2), dtype=np.uint8),
        fuel_moisture=np.full((2, 2), 0.1, dtype=np.float32),
    )
    high = FuelEngine(
        fuel_type=np.ones((2, 2), dtype=np.uint8),
        fuel_moisture=np.full((2, 2), 0.8, dtype=np.float32),
    )

    assert np.mean(high.calculate_flammability()) < np.mean(
        low.calculate_flammability()
    )


def test_rainfall_increases_moisture():
    engine = FuelEngine(
        fuel_type=np.ones((3, 3), dtype=np.uint8),
        fuel_moisture=np.full((3, 3), 0.1, dtype=np.float32),
    )
    before = engine.fuel_moisture.copy()

    updated = engine.apply_rainfall(10.0)

    assert np.all(updated >= before)


def test_rainfall_is_per_cell_and_bounded():
    engine = FuelEngine(
        fuel_type=np.ones((1, 2), dtype=np.uint8),
        fuel_moisture=np.full((1, 2), 0.2, dtype=np.float32),
    )
    updated = engine.apply_rainfall(np.array([[0.0, 100.0]]))

    assert updated[0, 0] == pytest.approx(0.2)
    assert 0 <= updated[0, 1] <= 1


def test_drying_response():
    engine = FuelEngine(
        fuel_type=np.ones((2, 2), dtype=np.uint8),
        fuel_moisture=np.full((2, 2), 0.8, dtype=np.float32),
    )
    before = engine.fuel_moisture.copy()

    updated = engine.update_moisture(
        dt=100.0,
        temperature=35.0,
        relative_humidity=0.2,
    )

    assert np.all(updated < before)


def test_fuel_consumption_and_accounting():
    engine = FuelEngine(
        fuel_type=np.array([[1, 1]], dtype=np.uint8),
        fuel_load=np.array([[1.0, 2.0]], dtype=np.float32),
    )
    initial = engine.initial_fuel.copy()
    mask = np.array([[True, False]])

    consumed = engine.consume_fuel(mask, dt=10.0)

    assert consumed[0, 0] > 0
    assert consumed[0, 1] == 0
    np.testing.assert_allclose(
        engine.remaining_fuel + engine.consumed_fuel,
        initial,
        rtol=1e-6,
        atol=1e-6,
    )
    assert np.all(engine.remaining_fuel >= 0)


def test_consumption_limit():
    engine = FuelEngine(
        fuel_type=np.ones((1, 1), dtype=np.uint8),
        fuel_load=np.array([[0.01]], dtype=np.float32),
    )

    engine.consume_fuel(np.ones((1, 1), dtype=bool), dt=100.0)

    assert engine.remaining_fuel[0, 0] == 0
    assert engine.consumed_fuel[0, 0] <= engine.initial_fuel[0, 0]


def test_consumption_fraction():
    engine = FuelEngine(
        fuel_type=np.ones((1, 1), dtype=np.uint8),
        fuel_load=np.array([[1.0]], dtype=np.float32),
    )
    engine.consume_fuel(
        np.ones((1, 1), dtype=bool),
        consumption_fraction=0.25,
    )

    assert engine.remaining_fuel[0, 0] == pytest.approx(0.75)
    assert engine.consumed_fuel[0, 0] == pytest.approx(0.25)


def test_burn_duration_estimation():
    engine = FuelEngine(
        fuel_type=np.array([[0, 1], [2, 3]], dtype=np.uint8),
        fuel_moisture=np.zeros((2, 2), dtype=np.float32),
    )
    duration = engine.estimate_burn_duration()

    assert duration[0, 0] == 0
    assert duration[0, 1] > 0
    assert duration[1, 0] > duration[0, 1]
    assert duration[1, 1] > duration[1, 0]


@pytest.mark.parametrize(
    "fuel_type,fuel_load",
    [
        (np.ones((2, 2), dtype=np.uint8), np.ones((3, 3), dtype=np.float32)),
        (np.ones((2, 2), dtype=np.uint8), np.full((2, 2), -1)),
        (
            np.ones((2, 2), dtype=np.uint8),
            np.full((2, 2), np.inf, dtype=np.float32),
        ),
    ],
)
def test_invalid_input_rejection(fuel_type, fuel_load):
    with pytest.raises(ValueError):
        FuelEngine(fuel_type=fuel_type, fuel_load=fuel_load)


def test_shape_mismatch_rejection():
    with pytest.raises(ValueError):
        FuelEngine(
            fuel_type=np.ones((2, 2), dtype=np.uint8),
            fuel_moisture=np.ones((3, 3), dtype=np.float32),
        )


def test_numerical_stability():
    engine = FuelEngine(
        fuel_type=np.ones((10, 10), dtype=np.uint8),
        fuel_moisture=np.linspace(
            0.0, 1.0, 100, dtype=np.float32
        ).reshape(10, 10),
    )

    assert np.isfinite(engine.flammability).all()
    assert np.all((engine.flammability >= 0) & (engine.flammability <= 1))
    assert np.isfinite(engine.remaining_fuel).all()


def test_export(tmp_path):
    engine = FuelEngine(
        fuel_type=np.array([[0, 1], [2, 3]], dtype=np.uint8)
    )
    exported = engine.export(tmp_path)

    names = (
        "fuel_type",
        "fuel_load",
        "fuel_moisture",
        "flammability",
        "remaining_fuel",
        "consumed_fuel",
        "burn_duration",
    )
    for name in names:
        assert (tmp_path / f"{name}.npy").exists()
        np.testing.assert_array_equal(
            np.load(tmp_path / f"{name}.npy"),
            getattr(engine, name),
        )
    assert (tmp_path / "fuel_metadata.json").exists()
    assert "metadata" in exported


def test_integration_with_landscape_module():
    landscape = Landscape(rows=20, cols=25, seed=42).generate()
    engine = FuelEngine(
        fuel_type=landscape.fuel_type,
        fuel_load=landscape.fuel_load,
        fuel_moisture=landscape.fuel_moisture,
        is_burnable=landscape.is_burnable,
    )

    assert engine.shape == landscape.fuel_type.shape
    np.testing.assert_array_equal(engine.fuel_type, landscape.fuel_type)
    assert engine.validate()


def test_module_two_burning_mask_contract():
    engine = FuelEngine(
        fuel_type=np.ones((3, 3), dtype=np.uint8),
        fuel_load=np.ones((3, 3), dtype=np.float32),
    )
    burning_mask = np.zeros((3, 3), dtype=bool)
    burning_mask[1, 1] = True

    engine.consume_fuel(burning_mask, dt=1.0)

    assert engine.remaining_fuel[1, 1] < engine.initial_fuel[1, 1]
    assert np.all(engine.remaining_fuel[~burning_mask] == engine.initial_fuel[~burning_mask])


def test_vectorized_benchmark():
    size = 500
    engine = FuelEngine(
        fuel_type=np.ones((size, size), dtype=np.uint8),
        fuel_moisture=np.full((size, size), 0.2, dtype=np.float32),
    )
    start = time.perf_counter()
    engine.update_moisture(10.0, temperature=30.0, relative_humidity=0.5)
    engine.calculate_flammability()
    engine.consume_fuel(
        np.ones((size, size), dtype=bool),
        dt=1.0,
    )
    engine.estimate_burn_duration()
    elapsed = time.perf_counter() - start

    assert elapsed < 5.0


def test_full_consumption_suppresses_flammability_and_duration():
    engine = FuelEngine(
        fuel_type=np.ones((1, 1), dtype=np.uint8),
        fuel_load=np.array([[0.35]], dtype=np.float32),
        fuel_moisture=np.zeros((1, 1), dtype=np.float32),
    )
    engine.consume_fuel(
        np.ones((1, 1), dtype=bool),
        consumption_fraction=1.0,
    )

    assert engine.remaining_fuel[0, 0] == 0
    assert engine.flammability[0, 0] == 0
    assert engine.burn_duration[0, 0] == 0


def test_fire_state_manager_mask_integration():
    from core.fire_states import FireStateManager

    engine = FuelEngine(
        fuel_type=np.ones((3, 3), dtype=np.uint8),
        fuel_load=np.ones((3, 3), dtype=np.float32),
    )
    fire = FireStateManager(
        shape=engine.shape,
        default_burn_duration=30.0,
        burnable_mask=engine.is_burnable,
    )
    fire.ignite(1, 1)

    engine.consume_fuel(fire_state_manager=fire, dt=1.0)

    assert engine.remaining_fuel[1, 1] < engine.initial_fuel[1, 1]
    assert engine.remaining_fuel[0, 0] == engine.initial_fuel[0, 0]
