import json
from pathlib import Path

import numpy as np
import pytest

from core.landscape import Landscape


def test_default_landscape_generation():
    landscape = Landscape().generate()

    assert landscape.rows == 100
    assert landscape.cols == 100
    assert landscape.validate()


def test_custom_grid_dimensions():
    landscape = Landscape(rows=37, cols=51, seed=7).generate()

    assert landscape.elevation.shape == (37, 51)
    assert landscape.fuel_type.shape == (37, 51)
    assert landscape.slope.shape == (37, 51)
    assert landscape.aspect.shape == (37, 51)


def test_custom_cell_size():
    landscape = Landscape(rows=20, cols=20, cell_size=12.5).generate()

    assert landscape.cell_size == 12.5


def test_random_seed_reproducibility():
    first = Landscape(rows=25, cols=25, seed=123).generate()
    second = Landscape(rows=25, cols=25, seed=123).generate()

    for name in (
        "elevation",
        "fuel_type",
        "fuel_moisture",
        "fuel_load",
        "is_burnable",
        "slope",
        "aspect",
    ):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))


def test_elevation_validity():
    landscape = Landscape(rows=30, cols=30, seed=5).generate()

    assert landscape.elevation.dtype == np.float32
    assert np.isfinite(landscape.elevation).all()


def test_fuel_distribution():
    landscape = Landscape(rows=60, cols=60, seed=9).generate()

    present = set(np.unique(landscape.fuel_type).tolist())
    assert present.issubset(set(range(5)))
    assert 0 in present
    assert {1, 2, 3, 4}.intersection(present)


def test_moisture_range():
    landscape = Landscape(rows=30, cols=30, seed=11).generate()

    assert np.all((landscape.fuel_moisture >= 0) & (landscape.fuel_moisture <= 1))


def test_slope_and_aspect_calculations():
    landscape = Landscape(
        rows=20,
        cols=20,
        cell_size=10.0,
        base_elevation=100.0,
        elevation_amplitude=0.0,
        hill_count=0,
        seed=3,
    )
    landscape.generate_terrain()
    landscape.calculate_slope()
    landscape.calculate_aspect()

    assert landscape.slope.dtype == np.float32
    assert landscape.aspect.dtype == np.float32
    assert np.all((landscape.slope >= 0) & (landscape.slope <= 90))
    assert np.all((landscape.aspect >= 0) & (landscape.aspect < 360))
    landscape.generate_fuel()
    assert landscape.validate()


def test_slope_and_aspect_have_known_direction():
    landscape = Landscape(rows=3, cols=3, cell_size=10.0, seed=3)
    y, x = np.mgrid[0:3, 0:3]
    landscape.elevation = (10.0 * y + 20.0 * x).astype(np.float32)

    slope = landscape.calculate_slope()
    aspect = landscape.calculate_aspect()

    expected_slope = np.degrees(np.arctan(np.sqrt(5)))
    np.testing.assert_allclose(slope, expected_slope, rtol=1e-6)
    np.testing.assert_allclose(
        aspect,
        np.full((3, 3), 116.565048, dtype=np.float32),
        rtol=1e-5,
    )


def test_non_fuel_cells_have_no_fuel():
    landscape = Landscape(rows=30, cols=30, seed=4).generate()

    assert np.all(landscape.fuel_load[landscape.fuel_type == 0] == 0)
    assert np.all(landscape.fuel_moisture[landscape.fuel_type == 0] == 0)
    assert np.all(landscape.is_burnable == (landscape.fuel_type != 0))


def test_export(tmp_path: Path):
    landscape = Landscape(rows=20, cols=20, seed=2).generate()
    exported = landscape.export(tmp_path)

    expected = (
        "elevation",
        "fuel_type",
        "fuel_moisture",
        "fuel_load",
        "is_burnable",
        "slope",
        "aspect",
    )
    for name in expected:
        path = tmp_path / f"{name}.npy"
        assert path.exists()
        loaded = np.load(path)
        np.testing.assert_array_equal(loaded, getattr(landscape, name))

    metadata_path = tmp_path / "landscape_metadata.json"
    assert metadata_path.exists()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["grid"] == {"rows": 20, "cols": 20}
    assert "aspect_convention" in metadata
    assert exported["metadata"] == str(metadata_path)


@pytest.mark.parametrize("rows,cols", [(0, 10), (10, -1), (True, 10)])
def test_invalid_grid_dimensions(rows, cols):
    with pytest.raises(ValueError):
        Landscape(rows=rows, cols=cols)


def test_invalid_cell_size():
    with pytest.raises(ValueError):
        Landscape(cell_size=0)


@pytest.mark.parametrize("rows,cols", [(1, 20), (20, 1), (1, 1)])
def test_degenerate_grid_dimensions(rows, cols):
    landscape = Landscape(rows=rows, cols=cols, seed=5).generate()

    assert landscape.validate()
