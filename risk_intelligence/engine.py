from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from .config import RiskModelConfig
from .features import engineer_features
from .satellite import SatelliteAssociation, associate_satellite_observations


FACTOR_COLUMNS = ("temperature", "humidity", "wind", "fuel_load", "drought", "rainfall", "terrain", "vegetation", "interaction")


@dataclass(frozen=True)
class RiskAssessment:
    cells: pd.DataFrame
    contributions: pd.DataFrame
    analysis: dict


class RiskIntelligenceEngine:
    """Deterministic relative-risk engine with explicit, inspectable outputs."""

    def __init__(self, config: RiskModelConfig | None = None, *, output_dir: str | Path = "outputs"):
        self.config = config or RiskModelConfig()
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._last_cells: pd.DataFrame | None = None

    def assess(
        self, grid: pd.DataFrame, satellite_observations: Iterable[Mapping] = (),
        *, snapshot_time: datetime | None = None, write_outputs: bool = True,
    ) -> RiskAssessment:
        timestamp = (snapshot_time or datetime.now(timezone.utc)).astimezone(timezone.utc)
        if grid[["grid_row", "grid_col"]].duplicated().any():
            raise ValueError("grid_row/grid_col pairs must be unique")
        if grid[["grid_row", "grid_col"]].isna().any().any():
            raise ValueError("grid_row/grid_col cannot be missing")
        feature_result = engineer_features(grid, self.config)
        values = feature_result.features
        contributions = pd.DataFrame(index=grid.index)
        contributions["temperature"] = values["air_temperature_c"] * self.config.weights["temperature"]
        contributions["humidity"] = values["humidity_dryness"] * self.config.weights["humidity"]
        contributions["wind"] = values["wind_speed_m_s"] * self.config.weights["wind"]
        contributions["fuel_load"] = values["fuel_load"] * self.config.weights["fuel_load"]
        contributions["drought"] = values["drought_index_0_100"] * self.config.weights["drought"]
        contributions["rainfall"] = values["rainfall_dryness"] * self.config.weights["rainfall"]
        contributions["terrain"] = values["terrain"] * self.config.weights["terrain"]
        contributions["vegetation"] = values["vegetation"] * self.config.weights["vegetation"]
        contributions["interaction"] = values["interaction"] * self.config.weights["interaction"]
        score = (contributions[list(FACTOR_COLUMNS)].sum(axis=1) * 100.0).clip(0.0, 100.0)
        cells = grid.copy()
        cells["risk_index_0_100"] = score.round(6)
        cells["risk_classification"] = score.map(self.config.classify)
        cells["risk_timestamp_utc"] = timestamp.isoformat()
        cells["relative_risk_status"] = "experimental_relative_risk_not_ignition_probability"
        cells["data_quality"] = feature_result.quality["data_quality"]
        cells["missing_field_count"] = feature_result.quality["missing_field_count"]
        cells["clipped_value_count"] = feature_result.quality["clipped_value_count"]
        cells["dominant_risk_factor"] = contributions[list(FACTOR_COLUMNS)].idxmax(axis=1)
        cells["environment_provenance"] = cells.get("data_provenance", "unspecified")
        observations = list(satellite_observations)
        associations: list[SatelliteAssociation] = []
        for _, row in cells.iterrows():
            associations.append(associate_satellite_observations(
                float(row["latitude"]), float(row["longitude"]), observations,
                snapshot_time=timestamp, config=self.config,
            ))
        sat_df = pd.DataFrame([item.to_dict() for item in associations], index=cells.index)
        cells = pd.concat([cells, sat_df], axis=1)
        contributions = pd.concat([grid[["cell_id"]] if "cell_id" in grid else grid[["grid_row", "grid_col"]], contributions], axis=1)
        contributions["risk_index_0_100"] = cells["risk_index_0_100"].to_numpy()
        contributions["risk_timestamp_utc"] = timestamp.isoformat()
        contributions["dominant_risk_factor"] = cells["dominant_risk_factor"].to_numpy()
        spatial = self._spatial_analysis(cells)
        analysis = self._analysis(cells, contributions, feature_result.quality, spatial, timestamp)
        assessment = RiskAssessment(cells=cells.reset_index(drop=True), contributions=contributions.reset_index(drop=True), analysis=analysis)
        if write_outputs:
            self._write_outputs(assessment, spatial)
        self._last_cells = assessment.cells.copy()
        return assessment

    def _spatial_analysis(self, cells: pd.DataFrame) -> dict:
        positions = {(int(row.grid_row), int(row.grid_col)): i for i, row in cells.iterrows()}
        high = {pos for pos, i in positions.items() if cells.iloc[i]["risk_classification"] in ("High", "Critical")}
        neighbors: dict[str, list[str]] = {}
        for pos in high:
            found = []
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if (dr or dc) and (pos[0] + dr, pos[1] + dc) in high:
                        found.append(f"{pos[0] + dr},{pos[1] + dc}")
            neighbors[f"{pos[0]},{pos[1]}"] = sorted(found)
        components: list[list[tuple[int, int]]] = []
        remaining = set(high)
        while remaining:
            start = remaining.pop()
            component, queue = [start], [start]
            while queue:
                row, col = queue.pop()
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nxt = (row + dr, col + dc)
                        if (dr or dc) and nxt in remaining:
                            remaining.remove(nxt); queue.append(nxt); component.append(nxt)
            components.append(sorted(component))
        rows = sorted({int(row.grid_row) for _, row in cells.iterrows()})
        cols = sorted({int(row.grid_col) for _, row in cells.iterrows()})
        risk_grid = np.full((max(rows) + 1, max(cols) + 1), np.nan, dtype=float)
        for _, row in cells.iterrows(): risk_grid[int(row.grid_row), int(row.grid_col)] = float(row.risk_index_0_100)
        filled_grid = np.nan_to_num(risk_grid, nan=0.0)
        if filled_grid.shape[0] >= 2 and filled_grid.shape[1] >= 2:
            gy, gx = np.gradient(filled_grid)
        elif filled_grid.shape[0] == 1 and filled_grid.shape[1] >= 2:
            gx = np.asarray([np.gradient(filled_grid[0])])
            gy = np.zeros_like(filled_grid)
        elif filled_grid.shape[0] >= 2 and filled_grid.shape[1] == 1:
            gy = np.asarray([np.gradient(filled_grid[:, 0])]).T
            gx = np.zeros_like(filled_grid)
        else:
            gy = gx = np.zeros_like(filled_grid)
        cells["risk_gradient_magnitude"] = [
            float(np.hypot(gx[int(r), int(c)], gy[int(r), int(c)]))
            for r, c in zip(cells.grid_row, cells.grid_col)
        ]
        return {"high_risk_cells": sorted(f"{r},{c}" for r, c in high), "high_risk_neighbors": neighbors,
                "high_risk_components": [[f"{r},{c}" for r, c in component] for component in components],
                "risk_gradient_max": float(np.nanmax(np.hypot(gx, gy))) if risk_grid.size else 0.0}

    def _analysis(self, cells: pd.DataFrame, contributions: pd.DataFrame, quality: pd.DataFrame, spatial: dict, timestamp: datetime) -> dict:
        return {"module": 12, "timestamp_utc": timestamp.isoformat(), "cell_count": len(cells),
                "risk_range": [0.0, 100.0], "experimental": True,
                "interpretation": "Relative environmental susceptibility index; not ignition probability or a confirmed incident.",
                "factor_weights": dict(self.config.weights), "classification_thresholds": dict(self.config.thresholds),
                "missing_cell_count": int((quality["missing_field_count"] > 0).sum()),
                "high_risk_cell_count": len(spatial["high_risk_cells"]), "spatial": spatial,
                "satellite_detection_note": "Satellite associations are displayed separately and remain unconfirmed detections.",
                "data_provenance": sorted({str(value) for value in (cells["data_provenance"] if "data_provenance" in cells else pd.Series(["unspecified"])).dropna()}),
                "freshness": {"snapshot_timestamp_utc": timestamp.isoformat(), "comparison_available": self._last_cells is not None}}

    def _write_outputs(self, assessment: RiskAssessment, spatial: dict) -> None:
        cells = assessment.cells.copy()
        cells.to_csv(self.output_dir / "dynamic_risk_grid.csv", index=False)
        assessment.contributions.to_csv(self.output_dir / "risk_factor_contributions.csv", index=False)
        (self.output_dir / "risk_analysis.json").write_text(json.dumps(assessment.analysis, indent=2, default=str), encoding="utf-8")
        features = []
        lat_step = _coordinate_step(cells["latitude"])
        lon_step = _coordinate_step(cells["longitude"])
        high = cells[cells["risk_classification"].isin(("High", "Critical"))]
        for _, row in high.iterrows():
            lat, lon = float(row.latitude), float(row.longitude)
            polygon = [[lon - lon_step / 2, lat - lat_step / 2], [lon + lon_step / 2, lat - lat_step / 2],
                       [lon + lon_step / 2, lat + lat_step / 2], [lon - lon_step / 2, lat + lat_step / 2],
                       [lon - lon_step / 2, lat - lat_step / 2]]
            features.append({"type": "Feature", "properties": {"grid_row": int(row.grid_row), "grid_col": int(row.grid_col),
                "risk_index_0_100": float(row.risk_index_0_100), "risk_classification": row.risk_classification,
                "dominant_risk_factor": row.dominant_risk_factor}, "geometry": {"type": "Polygon", "coordinates": [polygon]}})
        geojson = {"type": "FeatureCollection", "name": "THE_FIRELINE_Module12_high_risk_zones", "features": features}
        (self.output_dir / "high_risk_zones.geojson").write_text(json.dumps(geojson, indent=2), encoding="utf-8")
        history_path = self.output_dir / "risk_history.json"
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
        previous = self._last_cells
        deltas = []
        if previous is not None:
            key = ["grid_row", "grid_col"]
            old = previous.set_index(key)["risk_index_0_100"]
            for _, row in cells.iterrows():
                idx = (row.grid_row, row.grid_col)
                if idx in old.index: deltas.append(float(row.risk_index_0_100 - old.loc[idx]))
        history.append({"timestamp_utc": assessment.analysis["timestamp_utc"], "cell_count": len(cells),
                        "mean_risk": float(cells["risk_index_0_100"].mean()), "max_risk": float(cells["risk_index_0_100"].max()),
                        "high_risk_cell_count": int(assessment.analysis["high_risk_cell_count"]),
                        "risk_delta_min": min(deltas) if deltas else None, "risk_delta_max": max(deltas) if deltas else None,
                        "risk_delta_mean": float(np.mean(deltas)) if deltas else None})
        history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")


def _coordinate_step(values: pd.Series) -> float:
    unique = np.sort(pd.to_numeric(values, errors="coerce").dropna().unique())
    differences = np.diff(unique)
    positive = differences[differences > 0]
    return float(np.median(positive)) if positive.size else 0.001
