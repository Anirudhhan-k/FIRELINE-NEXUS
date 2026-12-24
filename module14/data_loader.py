from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd


class Module14InputError(ValueError):
    pass


def load_json(path: Path, *, required: bool = True) -> dict[str, Any] | list[Any] | None:
    if not path.is_file():
        if required:
            raise Module14InputError(f"missing required JSON input: {path}")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise Module14InputError(f"invalid JSON input: {path}: {exc}") from exc


def load_csv(path: Path, *, required_columns: set[str] = set(), required: bool = True) -> pd.DataFrame:
    if not path.is_file():
        if required:
            raise Module14InputError(f"missing required CSV input: {path}")
        return pd.DataFrame()
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError) as exc:
        raise Module14InputError(f"invalid CSV input: {path}: {exc}") from exc
    missing = required_columns - set(frame.columns)
    if missing:
        raise Module14InputError(f"{path} missing columns: {sorted(missing)}")
    return frame


def load_geojson(path: Path, *, required: bool = False) -> dict[str, Any] | None:
    data = load_json(path, required=required)
    if data is None:
        return None
    if not isinstance(data, dict) or data.get("type") != "FeatureCollection":
        raise Module14InputError(f"{path} must be a GeoJSON FeatureCollection")
    return data


def validate_coordinate(latitude: Any, longitude: Any) -> tuple[float, float] | None:
    try:
        lat, lon = float(latitude), float(longitude)
    except (TypeError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    return lat, lon


def load_optional_records(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    if path.suffix.lower() == ".csv":
        return load_csv(path, required=False).to_dict(orient="records")
    if path.suffix.lower() in {".geojson", ".json"}:
        data = load_geojson(path, required=False)
        return [dict(feature.get("properties", {}), geometry=feature.get("geometry")) for feature in (data or {}).get("features", [])]
    raise Module14InputError(f"unsupported Module 14 input format: {path}")


def freshness(timestamp: Any, stale_after_seconds: int) -> dict[str, Any]:
    if timestamp is None or timestamp == "":
        return {"status": "unknown", "timestamp": None}
    try:
        value = pd.to_datetime(timestamp, utc=True).to_pydatetime()
    except (TypeError, ValueError):
        return {"status": "invalid", "timestamp": str(timestamp)}
    age = max(0.0, (datetime.now(timezone.utc) - value).total_seconds())
    return {"status": "stale" if age > stale_after_seconds else "fresh", "timestamp": value.isoformat(), "age_seconds": age}
