from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

NILGIRIS_BOUNDS = {"west": 76.60, "south": 11.30, "east": 76.85, "north": 11.50}
SOUTH_INDIA_BOUNDS = {"west": 74.00, "south": 8.00, "east": 81.00, "north": 16.00}
INDIA_BOUNDS = {"west": 68.00, "south": 6.00, "east": 97.50, "north": 37.50}
GLOBAL_BOUNDS = {"west": -180.0, "south": -90.0, "east": 180.0, "north": 90.0}

CONTINENT_BOUNDS: dict[str, dict[str, float]] = {
    "Asia": {"west": 25.0, "south": -10.0, "east": 180.0, "north": 80.0},
    "Europe": {"west": -25.0, "south": 34.0, "east": 45.0, "north": 72.0},
    "North America": {"west": -170.0, "south": 7.0, "east": -50.0, "north": 83.0},
    "South America": {"west": -82.0, "south": -56.0, "east": -34.0, "north": 13.0},
    "Africa": {"west": -18.0, "south": -35.0, "east": 52.0, "north": 37.5},
    "Australia": {"west": 112.0, "south": -44.0, "east": 154.0, "north": -10.0},
    "Antarctica": {"west": -180.0, "south": -90.0, "east": 180.0, "north": -60.0},
}

PRESET_MONITORING_BOUNDS: dict[str, dict[str, float]] = {
    "Amazon Rainforest": {"west": -75.0, "south": -15.0, "east": -48.0, "north": 5.0},
    "California": {"west": -124.5, "south": 32.5, "east": -114.1, "north": 42.0},
    "Australian Bushfire": {"west": 140.0, "south": -39.0, "east": 153.6, "north": -24.0},
    "Mediterranean": {"west": -9.5, "south": 35.0, "east": 36.0, "north": 45.5},
}

REGION_BOUNDS: dict[str, dict[str, float]] = {
    "Global Earth": GLOBAL_BOUNDS,
    "Nilgiris": NILGIRIS_BOUNDS,
    "South India / Western Ghats": SOUTH_INDIA_BOUNDS,
    "India": INDIA_BOUNDS,
    **CONTINENT_BOUNDS,
    **PRESET_MONITORING_BOUNDS,
}


@dataclass(frozen=True)
class BoundingBox:
    west: float
    south: float
    east: float
    north: float

    def as_api_area(self) -> str:
        validate_bounds(self)
        return f"{self.west:g},{self.south:g},{self.east:g},{self.north:g}"


def validate_bounds(bounds: BoundingBox | dict[str, float]) -> BoundingBox:
    if isinstance(bounds, dict):
        try:
            bounds = BoundingBox(*(float(bounds[k]) for k in ("west", "south", "east", "north")))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("bounds must contain numeric west, south, east, north") from exc
    if not (-180 <= bounds.west < bounds.east <= 180 and -90 <= bounds.south < bounds.north <= 90):
        raise ValueError("invalid geographic bounds")
    return bounds


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0088
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return r * 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def partition_global_bounds() -> list[tuple[str, BoundingBox]]:
    """Return continental partitions respecting NASA FIRMS Area API boundaries."""
    return [(name, validate_bounds(box)) for name, box in CONTINENT_BOUNDS.items()]


def point_in_polygon(lat: float, lon: float, polygon: Sequence[tuple[float, float]]) -> bool:
    """Ray-casting point-in-polygon check where each vertex is (lat, lon)."""
    if len(polygon) < 3:
        return False
    inside = False
    j = len(polygon) - 1
    for i in range(len(polygon)):
        yi, xi = polygon[i]
        yj, xj = polygon[j]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def filter_bounds(observations: Iterable[object], bounds: BoundingBox | dict[str, float]) -> list[object]:
    """Keep observations inside the given geographic bounding box."""
    b = validate_bounds(bounds)
    result = []
    for observation in observations:
        lat = float(observation["latitude"] if isinstance(observation, dict) else observation.latitude)
        lon = float(observation["longitude"] if isinstance(observation, dict) else observation.longitude)
        if b.south <= lat <= b.north and b.west <= lon <= b.east:
            result.append(observation)
    return result


def filter_radius(
    observations: Iterable[object], center_lat: float, center_lon: float, radius_km: float
) -> list[object]:
    """Keep observations within radius_km of (center_lat, center_lon)."""
    if radius_km <= 0:
        raise ValueError("radius_km must be positive")
    result = []
    for obs in observations:
        lat = float(obs["latitude"] if isinstance(obs, dict) else obs.latitude)
        lon = float(obs["longitude"] if isinstance(obs, dict) else obs.longitude)
        if haversine_km(center_lat, center_lon, lat, lon) <= radius_km:
            result.append(obs)
    return result


def filter_polygon(observations: Iterable[object], polygon: Sequence[tuple[float, float]]) -> list[object]:
    """Keep observations inside a custom (lat, lon) polygon."""
    result = []
    for obs in observations:
        lat = float(obs["latitude"] if isinstance(obs, dict) else obs.latitude)
        lon = float(obs["longitude"] if isinstance(obs, dict) else obs.longitude)
        if point_in_polygon(lat, lon, polygon):
            result.append(obs)
    return result


def filter_nilgiris(observations: Iterable[object]) -> list[object]:
    """Keep observations inside the documented Nilgiris reference boundary."""
    return filter_bounds(observations, NILGIRIS_BOUNDS)
