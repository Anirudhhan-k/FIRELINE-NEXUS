from __future__ import annotations

from math import asin, cos, radians, sin, sqrt
from typing import Any, Iterable

from .config import Module14Config
from .data_loader import validate_coordinate


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_000.0
    dlat, dlon = radians(lat2 - lat1), radians(lon2 - lon1)
    a = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * radius * asin(min(1.0, sqrt(a)))


def record_coordinate(record: dict[str, Any]) -> tuple[float, float] | None:
    if "latitude" in record and "longitude" in record:
        return validate_coordinate(record["latitude"], record["longitude"])
    geometry = record.get("geometry") or {}
    if geometry.get("type") == "Point":
        coords = geometry.get("coordinates", [])
        if len(coords) >= 2:
            return validate_coordinate(coords[1], coords[0])
    return None


def perimeter_points(geojson: dict[str, Any]) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for feature in geojson.get("features", []):
        geometry = feature.get("geometry") or {}
        coordinates = geometry.get("coordinates", [])
        if geometry.get("type") == "Polygon":
            rings = coordinates
        elif geometry.get("type") == "MultiPolygon":
            rings = [ring for polygon in coordinates for ring in polygon]
        else:
            rings = []
        for ring in rings:
            for pair in ring:
                if len(pair) >= 2:
                    point = validate_coordinate(pair[1], pair[0])
                    if point:
                        points.append(point)
    return points


def exposure_records(records: Iterable[dict[str, Any]], perimeter: dict[str, Any], config: Module14Config, kind: str) -> tuple[list[dict[str, Any]], int]:
    points = perimeter_points(perimeter)
    output: list[dict[str, Any]] = []
    invalid = 0
    for index, record in enumerate(records):
        coordinate = record_coordinate(record)
        if coordinate is None:
            invalid += 1
            continue
        distance = min((haversine_m(coordinate[0], coordinate[1], p[0], p[1]) for p in points), default=float("inf"))
        if distance <= config.proximity_critical_m:
            category = "critical_proximity"
        elif distance <= config.proximity_high_m:
            category = "high_proximity"
        else:
            category = "outside_screening_band"
        output.append({
            "record_id": str(record.get("id", record.get("asset_id", record.get("name", f"{kind}_{index}")))),
            "name": str(record.get("name", record.get("asset_id", f"{kind}_{index}"))),
            "kind": kind,
            "latitude": coordinate[0],
            "longitude": coordinate[1],
            "distance_to_simulated_perimeter_m": distance,
            "exposure_category": category,
            "source": str(record.get("source", "optional_external_dataset")),
            "confidence": record.get("confidence"),
            "exposure_status": "potentially_exposed_screening_only",
            "population": record.get("population") if "population" in record else None,
            "population_data_status": "provided_external_dataset" if "population" in record else "not_available",
        })
    return output, invalid
