from __future__ import annotations

from typing import Any

from .infrastructure import exposure_records
from .config import Module14Config


def assess_evacuation(roads: list[dict[str, Any]], perimeter: dict[str, Any], config: Module14Config) -> tuple[list[dict[str, Any]], int]:
    rows, invalid = exposure_records(roads, perimeter, config, "road")
    for row in rows:
        row["route_assessment"] = "potentially_threatened" if row["exposure_category"] != "outside_screening_band" else "not_assessed_safe"
        row["recommendation"] = "Validate current road condition, closure status, and hazards before routing." 
    return rows, invalid
