from __future__ import annotations

from typing import Any

import pandas as pd

from .config import Module14Config


def build_impact_forecast(scenarios: dict[str, dict[str, Any]], config: Module14Config) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name, data in scenarios.items():
        timeline = data.get("timeline", pd.DataFrame())
        summary = data.get("summary", {})
        if timeline.empty or "simulation_time" not in timeline:
            continue
        max_time = float(timeline["simulation_time"].max())
        state = data.get("state_grid", pd.DataFrame())
        affected = int((state.get("fire_state", pd.Series(dtype=int)).isin([1, 2])).sum())
        for horizon in config.forecast_horizons_seconds:
            supported = horizon <= max_time
            eligible = timeline[timeline["simulation_time"] <= horizon]
            snapshot = eligible.iloc[-1] if not eligible.empty else timeline.iloc[0]
            rows.append({
                "scenario": name,
                "horizon_seconds": horizon,
                "supported_by_simulation": supported,
                "simulation_time_seconds": float(snapshot["simulation_time"]),
                "burned_area_ha": float(snapshot.get("burned_area_ha", 0.0)),
                "burned_cells": int(snapshot.get("burned_area_cells", 0)),
                "spread_rate_m2_s": float(snapshot.get("spread_rate_m2_s", 0.0)),
                "potentially_affected_grid_cells": affected if supported else None,
                "uncertainty": "simulation_output" if supported else "unsupported_horizon",
                "provenance": "Module 13 simulation_timeline.csv",
                "disclaimer": "Potential impact screening; not a validated forecast or confirmed damage assessment.",
            })
        if not rows or rows[-1]["scenario"] != name:
            rows.append({"scenario": name, "horizon_seconds": None, "supported_by_simulation": False,
                         "simulation_time_seconds": max_time, "burned_area_ha": float(summary.get("burned_area_ha", 0.0)),
                         "burned_cells": affected, "spread_rate_m2_s": 0.0, "potentially_affected_grid_cells": None,
                         "uncertainty": "no_supported_horizon", "provenance": "Module 13 outputs"})
    return rows
