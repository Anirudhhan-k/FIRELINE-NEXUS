from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from math import asin, cos, radians, sin, sqrt
from typing import Iterable, Mapping

import pandas as pd

from .config import RiskModelConfig


@dataclass(frozen=True)
class SatelliteAssociation:
    detection_count: int
    fresh_detection_count: int
    max_frp_mw: float | None
    latest_observation_utc: str | None
    satellites: tuple[str, ...]
    instruments: tuple[str, ...]
    detection_status: str
    nearest_distance_km: float | None

    def to_dict(self) -> dict:
        return {
            "detection_count": self.detection_count,
            "fresh_detection_count": self.fresh_detection_count,
            "max_frp_mw": self.max_frp_mw,
            "latest_observation_utc": self.latest_observation_utc,
            "satellites": list(self.satellites),
            "instruments": list(self.instruments),
            "detection_status": self.detection_status,
            "nearest_distance_km": self.nearest_distance_km,
        }


def _distance_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (lat1, lon1, lat2, lon2))
    value = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 6371.0088 * 2 * asin(min(1.0, sqrt(value)))


def _observation_time(row: Mapping) -> datetime | None:
    raw = row.get("observed_at_utc")
    if raw:
        value = pd.to_datetime(raw, utc=True, errors="coerce")
    else:
        date_value, time_value = row.get("acquisition_date"), row.get("acquisition_time")
        value = pd.to_datetime(f"{date_value} {time_value}", utc=True, errors="coerce")
    if pd.isna(value):
        return None
    return value.to_pydatetime()


def associate_satellite_observations(
    latitude: float, longitude: float, observations: Iterable[Mapping],
    *, snapshot_time: datetime, config: RiskModelConfig,
) -> SatelliteAssociation:
    snapshot_time = snapshot_time.astimezone(timezone.utc)
    matches: list[tuple[Mapping, float, datetime | None]] = []
    for row in observations:
        try:
            distance = _distance_km(latitude, longitude, float(row["latitude"]), float(row["longitude"]))
        except (KeyError, TypeError, ValueError):
            continue
        if distance <= config.satellite_tolerance_km:
            matches.append((row, distance, _observation_time(row)))
    fresh = [item for item in matches if item[2] is not None and 0 <= (snapshot_time - item[2]).total_seconds() <= config.satellite_freshness_hours * 3600]
    times = [item[2] for item in matches if item[2] is not None]
    frps = []
    for item in matches:
        raw_frp = item[0].get("frp_mw", item[0].get("frp"))
        if raw_frp not in (None, ""):
            try:
                frps.append(float(raw_frp))
            except (TypeError, ValueError):
                pass
    return SatelliteAssociation(
        detection_count=len(matches), fresh_detection_count=len(fresh),
        max_frp_mw=max(frps) if frps else None,
        latest_observation_utc=max(times).isoformat() if times else None,
        satellites=tuple(sorted({str(item[0].get("satellite", "unknown")) for item in matches})),
        instruments=tuple(sorted({str(item[0].get("instrument", "unknown")) for item in matches})),
        detection_status="satellite_detection_unconfirmed" if matches else "no_associated_detection",
        nearest_distance_km=min((item[1] for item in matches), default=None),
    )
