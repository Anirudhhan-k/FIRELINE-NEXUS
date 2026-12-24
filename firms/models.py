from __future__ import annotations

import csv
import hashlib
import io
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timezone
from typing import Any


def _float(value: Any) -> float | None:
    if value in (None, "", "N/A", "null"):
        return None
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"non-finite numeric value: {value}")
    return val


def _confidence(value: Any) -> float | str | None:
    if value in (None, "", "N/A"):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value).lower()


@dataclass(frozen=True)
class SatelliteObservation:
    latitude: float
    longitude: float
    acquisition_date: date
    acquisition_time: time
    confidence: float | str | None
    brightness_temperature_k: float | None
    frp_mw: float | None
    satellite: str
    instrument: str
    source: str
    observed_at_utc: datetime
    ingested_at_utc: datetime
    source_provenance: str = "NASA FIRMS Area API"
    raw_record: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def observation_id(self) -> str:
        stable = "|".join((
            self.source,
            self.satellite,
            self.instrument,
            self.acquisition_date.isoformat(),
            self.acquisition_time.strftime("%H:%M"),
            f"{self.latitude:.5f}",
            f"{self.longitude:.5f}",
        ))
        return hashlib.sha256(stable.encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("acquisition_date", "acquisition_time", "observed_at_utc", "ingested_at_utc"):
            data[key] = data[key].isoformat()
        data["observation_id"] = self.observation_id
        data["classification"] = "satellite_detection_unconfirmed"
        data["daynight"] = self.raw_record.get("daynight")
        data["original_observation_id"] = self.raw_record.get("observation_id") or self.raw_record.get("id")
        data.pop("raw_record", None)
        return data


def _parse_row(row: dict[str, str], source: str, ingested_at: datetime) -> SatelliteObservation:
    lat = float(row["latitude"])
    lon = float(row["longitude"])
    if not (math.isfinite(lat) and -90.0 <= lat <= 90.0):
        raise ValueError(f"invalid FIRMS latitude: {lat}")
    if not (math.isfinite(lon) and -180.0 <= lon <= 180.0):
        raise ValueError(f"invalid FIRMS longitude: {lon}")
    acq_date = date.fromisoformat(str(row["acq_date"]).strip())
    raw_time = str(row.get("acq_time", "0")).strip().zfill(4)
    if len(raw_time) != 4 or not raw_time.isdigit():
        raise ValueError(f"invalid acq_time: {row.get('acq_time')}")
    acq_time = time(int(raw_time[:2]), int(raw_time[2:4]))
    brightness = row.get("bright_ti4") or row.get("brightness") or row.get("bright_t31")
    return SatelliteObservation(
        latitude=lat,
        longitude=lon,
        acquisition_date=acq_date,
        acquisition_time=acq_time,
        confidence=_confidence(row.get("confidence")),
        brightness_temperature_k=_float(brightness),
        frp_mw=_float(row.get("frp")),
        satellite=str(row.get("satellite", "unknown")),
        instrument=str(row.get("instrument", "unknown")),
        source=source,
        observed_at_utc=datetime.combine(acq_date, acq_time, tzinfo=timezone.utc),
        ingested_at_utc=ingested_at,
        raw_record=dict(row),
    )


def parse_firms_csv(
    payload: str | bytes,
    source: str,
    ingested_at: datetime | None = None,
) -> list[SatelliteObservation]:
    ingested_at = ingested_at or datetime.now(timezone.utc)
    text = payload.decode("utf-8-sig") if isinstance(payload, bytes) else payload
    if not text or not text.strip():
        return []
    reader = csv.DictReader(io.StringIO(text))
    required = {"latitude", "longitude", "acq_date", "acq_time"}
    if not required.issubset(set(reader.fieldnames or ())):
        raise ValueError(
            f"FIRMS response missing required columns: {sorted(required - set(reader.fieldnames or ()))}"
        )
    observations = []
    for row in reader:
        if not any(row.values()):
            continue
        observations.append(_parse_row(row, source, ingested_at))
    return observations
