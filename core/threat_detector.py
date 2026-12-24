from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np


class ThreatDetector:
    """Map settlements/infrastructure to high-risk or burning cells using Euclidean distance."""

    def detect(
        self,
        high_risk_mask: np.ndarray,
        fire_grid: np.ndarray,
        settlements: Iterable[Mapping[str, object]],
        infrastructure: Iterable[Mapping[str, object]],
        *,
        cell_size_m: float = 30.0,
    ) -> dict[str, list[dict[str, object]]]:
        fire_array = np.asarray(fire_grid)
        risk_array = np.asarray(high_risk_mask)
        if fire_array.ndim != 2:
            raise ValueError("fire_grid must be 2D")
        if risk_array.ndim != 2:
            raise ValueError("high_risk_mask must be 2D")
        if risk_array.shape != fire_array.shape:
            raise ValueError("high_risk_mask shape must match fire_grid")
        if not np.isfinite(cell_size_m) or cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive")
        high_risk_mask = risk_array.astype(bool)
        fire_grid = fire_array
        shape = fire_array.shape
        fire_coords = np.argwhere(fire_grid == 1)
        risk_coords = np.argwhere(high_risk_mask)
        threatened_settlements: list[dict[str, object]] = []
        threatened_infrastructure: list[dict[str, object]] = []

        def validate_object(
            item: object,
            kind: str,
        ) -> tuple[int, int, str]:
            if not isinstance(item, Mapping):
                raise ValueError(f"{kind} entries must be mappings")
            if "row" not in item or "col" not in item:
                raise ValueError(f"{kind} entries require row and col")
            row = item["row"]
            col = item["col"]
            if (
                isinstance(row, (bool, np.bool_))
                or isinstance(col, (bool, np.bool_))
                or not isinstance(row, (int, np.integer))
                or not isinstance(col, (int, np.integer))
            ):
                raise ValueError(f"{kind} coordinates must be integers")
            row, col = int(row), int(col)
            if row < 0 or row >= shape[0] or col < 0 or col >= shape[1]:
                raise ValueError(f"{kind} coordinate outside grid")
            name = str(item.get("name", f"{kind}_{row}_{col}"))
            return row, col, name

        def assess_asset(
            row: int,
            col: int,
            radius: int,
        ) -> tuple[bool, float, float, str]:
            if fire_coords.size:
                d_fire = float(
                    np.min(np.hypot(fire_coords[:, 0] - row, fire_coords[:, 1] - col))
                )
            else:
                d_fire = float("inf")
            if risk_coords.size:
                d_risk = float(
                    np.min(np.hypot(risk_coords[:, 0] - row, risk_coords[:, 1] - col))
                )
            else:
                d_risk = float("inf")
            threatened = (d_fire <= radius) or (d_risk <= radius)
            nearest = min(d_fire, d_risk)
            if d_fire <= max(1.0, radius * 0.5):
                severity = "Critical"
            elif d_fire <= radius:
                severity = "High"
            elif d_risk <= radius:
                severity = "Moderate"
            else:
                severity = "Low"
            return threatened, d_fire, nearest, severity

        for item in settlements:
            row, col, name = validate_object(item, "settlement")
            radius = int(item.get("radius", 2))
            if radius < 0:
                raise ValueError("settlement radius must be non-negative")
            threatened, d_fire, nearest, severity = assess_asset(row, col, radius)
            if threatened:
                population = int(item.get("population", 0))
                record: dict[str, object] = {
                    "name": name,
                    "row": row,
                    "col": col,
                    "radius": radius,
                    "distance_to_fire_cells": (
                        round(d_fire, 2) if np.isfinite(d_fire) else None
                    ),
                    "distance_to_fire_m": (
                        round(d_fire * float(cell_size_m), 1)
                        if np.isfinite(d_fire)
                        else None
                    ),
                    "nearest_threat_cells": (
                        round(nearest, 2) if np.isfinite(nearest) else None
                    ),
                    "threat_severity": severity,
                }
                if population > 0:
                    record["population_exposed"] = population
                threatened_settlements.append(record)

        for item in infrastructure:
            row, col, name = validate_object(item, "infrastructure")
            radius = int(item.get("radius", 1))
            if radius < 0:
                raise ValueError("infrastructure radius must be non-negative")
            threatened, d_fire, nearest, severity = assess_asset(row, col, radius)
            if threatened:
                record = {
                    "name": name,
                    "row": row,
                    "col": col,
                    "radius": radius,
                    "criticality": str(item.get("criticality", "standard")),
                    "distance_to_fire_cells": (
                        round(d_fire, 2) if np.isfinite(d_fire) else None
                    ),
                    "distance_to_fire_m": (
                        round(d_fire * float(cell_size_m), 1)
                        if np.isfinite(d_fire)
                        else None
                    ),
                    "nearest_threat_cells": (
                        round(nearest, 2) if np.isfinite(nearest) else None
                    ),
                    "threat_severity": severity,
                }
                threatened_infrastructure.append(record)

        return {
            "settlements": threatened_settlements,
            "infrastructure": threatened_infrastructure,
        }
