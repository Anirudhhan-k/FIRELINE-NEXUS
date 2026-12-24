"""Plotly/WebGL-friendly geospatial grid views backed by real project files."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go


GRID_MODES = {
    "Fuel load": ("fuel_load_kg_m2", "kg/m²"),
    "Elevation": ("elevation_m", "m"),
    "Temperature": ("air_temperature_c", "°C"),
    "Humidity": ("relative_humidity_pct", "%"),
    "Wind speed": ("wind_speed_m_s", "m/s"),
    "Risk score": ("risk_index_0_100", "0–100 experimental relative risk"),
}


def load_grid(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"grid_row", "grid_col", "latitude", "longitude"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"grid missing columns: {sorted(missing)}")
    return frame.sort_values(["grid_row", "grid_col"]).reset_index(drop=True)


def load_simulation_frames(output_dir: str | Path) -> tuple[np.ndarray, np.ndarray] | None:
    path = Path(output_dir) / "simulation_frames.npz"
    if not path.is_file():
        return None
    try:
        data = np.load(path, allow_pickle=False)
        states = np.asarray(data["states"])
        times = np.asarray(data["simulation_time"], dtype=float)
    except (OSError, KeyError, ValueError):
        return None
    if states.ndim != 3 or times.ndim != 1 or len(states) != len(times):
        return None
    return states, times


def grid_array(frame: pd.DataFrame, column: str) -> np.ndarray:
    rows = int(frame["grid_row"].max()) + 1
    cols = int(frame["grid_col"].max()) + 1
    values = np.full((rows, cols), np.nan, dtype=float)
    numeric = pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(np.nan, index=frame.index)
    for row, col, value in zip(frame.grid_row, frame.grid_col, numeric):
        values[int(row), int(col)] = value
    return values


def state_array(frame: pd.DataFrame, output_dir: str | Path, frame_index: int | None = None) -> np.ndarray:
    frames = load_simulation_frames(output_dir)
    if frames is not None and frame_index is not None:
        states, _ = frames
        if 0 <= frame_index < len(states):
            return states[frame_index]
    return grid_array(frame, "fire_state")


def build_grid_figure(frame: pd.DataFrame, values: np.ndarray, *, title: str, unit: str, view: str = "2D", elevation: np.ndarray | None = None, theme: str = "dark") -> go.Figure:
    rows = int(frame["grid_row"].max()) + 1
    cols = int(frame["grid_col"].max()) + 1
    metadata = frame.set_index(["grid_row", "grid_col"])
    custom = np.empty((rows, cols), dtype=object)
    for row in range(rows):
        for col in range(cols):
            if (row, col) in metadata.index:
                item = metadata.loc[(row, col)]
                custom[row, col] = f"{item.get('cell_id', f'cell_{row}_{col}')} | {item.latitude:.5f}, {item.longitude:.5f}"
            else:
                custom[row, col] = "missing cell"
    fig = go.Figure()
    if view == "3D":
        surface_height = elevation if elevation is not None else values
        fig.add_trace(go.Surface(z=surface_height, surfacecolor=values, customdata=custom,
                                 hovertemplate="%{customdata}<br>value=%{surfacecolor}<extra></extra>",
                                 colorbar={"title": unit}))
        fig.update_layout(scene={"xaxis_title": "Grid column", "yaxis_title": "Grid row", "zaxis_title": "Elevation (m)"}, height=620)
    else:
        fig.add_trace(go.Heatmap(z=values, customdata=custom, hovertemplate="%{customdata}<br>value=%{z}<extra></extra>",
                                 colorbar={"title": unit}, xgap=1, ygap=1))
        fig.update_layout(xaxis_title="Grid column", yaxis_title="Grid row", yaxis_autorange="reversed", height=620)
    is_light = str(theme).strip().lower() == "light"
    fig.update_layout(
        template="plotly_white" if is_light else "plotly_dark",
        paper_bgcolor="#FFFFFF" if is_light else "rgba(18, 31, 48, 0.55)",
        plot_bgcolor="#FFFFFF" if is_light else "rgba(18, 31, 48, 0.55)",
        font=dict(color="#172033" if is_light else "#F0F6FC"),
        title=title,
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    return fig


def cell_details(frame: pd.DataFrame, row: int, col: int) -> dict:
    selected = frame[(frame.grid_row == row) & (frame.grid_col == col)]
    if selected.empty:
        return {"status": "cell_not_found", "grid_row": row, "grid_col": col}
    result = selected.iloc[0].dropna().to_dict()
    result["status"] = "actual_grid_record"
    return result
