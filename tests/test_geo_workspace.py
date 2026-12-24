import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from geo_workspace import build_grid_figure, cell_details, grid_array, load_grid, load_simulation_frames


def test_grid_workspace_uses_actual_grid_and_frames():
    frame = load_grid("data/nilgiris_sample/nilgiris_environmental_grid_sample.csv")
    values = grid_array(frame, "elevation_m")
    assert values.shape == (10, 10)
    assert np.isfinite(values).all()
    figure = build_grid_figure(frame, values, title="Elevation", unit="m", view="3D", elevation=values)
    assert figure.data[0].type == "surface"
    assert cell_details(frame, 5, 5)["cell_id"] == "NG_05_05"
    frames = load_simulation_frames("outputs/module13/scenario_baseline")
    assert frames is not None
    assert frames[0].shape[1:] == (10, 10)
