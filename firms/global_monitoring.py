"""Global Earth wildfire monitoring, saved monitoring areas, alerting, and hotspot clustering."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .client import FIRMSClient
from .geography import (
    CONTINENT_BOUNDS,
    GLOBAL_BOUNDS,
    NILGIRIS_BOUNDS,
    PRESET_MONITORING_BOUNDS,
    filter_bounds,
    filter_polygon,
    filter_radius,
    haversine_km,
    partition_global_bounds,
)
from .models import parse_firms_csv
from .storage import ObservationStore

GLOBAL_DATA_AVAILABLE = "GLOBAL_DATA_AVAILABLE"
GLOBAL_PARTIAL_DATA = "GLOBAL_PARTIAL_DATA"
GLOBAL_NO_DETECTIONS = "GLOBAL_NO_DETECTIONS"
GLOBAL_DATA_UNAVAILABLE = "GLOBAL_DATA_UNAVAILABLE"
GLOBAL_STALE_DATA = "GLOBAL_STALE_DATA"
GLOBAL_LOADING = "GLOBAL_LOADING"

SUPPORTED_GLOBAL_SOURCES = ("VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT", "MODIS_NRT")

DEFAULT_SAVED_AREAS = [
    {
        "area_id": "area-nilgiris",
        "name": "Nilgiris Forest Monitoring",
        "bounds": NILGIRIS_BOUNDS,
        "radius_km": 25.0,
        "sources": list(SUPPORTED_GLOBAL_SOURCES),
        "window_days": 7,
        "min_confidence": 0.0,
        "min_frp": 0.0,
        "alert_threshold_count": 1,
    },
    {
        "area_id": "area-amazon",
        "name": "Amazon Rainforest Monitoring",
        "bounds": PRESET_MONITORING_BOUNDS["Amazon Rainforest"],
        "radius_km": None,
        "sources": list(SUPPORTED_GLOBAL_SOURCES),
        "window_days": 7,
        "min_confidence": 30.0,
        "min_frp": 5.0,
        "alert_threshold_count": 5,
    },
    {
        "area_id": "area-california",
        "name": "California Wildfire Watch",
        "bounds": PRESET_MONITORING_BOUNDS["California"],
        "radius_km": None,
        "sources": list(SUPPORTED_GLOBAL_SOURCES),
        "window_days": 7,
        "min_confidence": 30.0,
        "min_frp": 5.0,
        "alert_threshold_count": 3,
    },
    {
        "area_id": "area-australia",
        "name": "Australian Bushfire Monitoring",
        "bounds": PRESET_MONITORING_BOUNDS["Australian Bushfire"],
        "radius_km": None,
        "sources": list(SUPPORTED_GLOBAL_SOURCES),
        "window_days": 7,
        "min_confidence": 30.0,
        "min_frp": 5.0,
        "alert_threshold_count": 3,
    },
    {
        "area_id": "area-mediterranean",
        "name": "Mediterranean Forest Monitoring",
        "bounds": PRESET_MONITORING_BOUNDS["Mediterranean"],
        "radius_km": None,
        "sources": list(SUPPORTED_GLOBAL_SOURCES),
        "window_days": 7,
        "min_confidence": 30.0,
        "min_frp": 5.0,
        "alert_threshold_count": 3,
    },
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def cluster_hotspots_to_incidents(
    observations: list[dict[str, Any]],
    *,
    spatial_radius_km: float = 2.5,
) -> list[dict[str, Any]]:
    """Cluster nearby multi-satellite detections without double-counting."""
    clusters: list[dict[str, Any]] = []
    for obs in observations:
        lat = float(obs["latitude"])
        lon = float(obs["longitude"])
        src = str(obs.get("source", "UNKNOWN"))
        frp = float(obs["frp_mw"]) if obs.get("frp_mw") is not None else None
        matched = None
        for cl in clusters:
            if haversine_km(lat, lon, cl["latitude"], cl["longitude"]) <= spatial_radius_km:
                matched = cl
                break
        if matched is None:
            clusters.append(
                {
                    "cluster_id": f"CL-{len(clusters) + 1:04d}",
                    "latitude": lat,
                    "longitude": lon,
                    "observation_count": 1,
                    "sources": {src},
                    "max_frp_mw": frp,
                    "latest_observed_at_utc": obs.get("observed_at_utc"),
                    "observation_ids": [obs.get("observation_id")],
                }
            )
        else:
            n = matched["observation_count"]
            matched["latitude"] = round((matched["latitude"] * n + lat) / (n + 1), 6)
            matched["longitude"] = round((matched["longitude"] * n + lon) / (n + 1), 6)
            matched["observation_count"] = n + 1
            matched["sources"].add(src)
            if frp is not None:
                matched["max_frp_mw"] = frp if matched["max_frp_mw"] is None else max(matched["max_frp_mw"], frp)
            matched["observation_ids"].append(obs.get("observation_id"))

    incidents: list[dict[str, Any]] = []
    for cl in clusters:
        n_sources = len(cl["sources"])
        classification = (
            "CORROBORATED_WILDFIRE"
            if n_sources >= 2
            else ("POTENTIAL_WILDFIRE" if (cl["max_frp_mw"] or 0.0) >= 25.0 or cl["observation_count"] >= 2 else "UNVERIFIED_HOTSPOT")
        )
        incidents.append(
            {
                "cluster_id": cl["cluster_id"],
                "latitude": cl["latitude"],
                "longitude": cl["longitude"],
                "observation_count": cl["observation_count"],
                "sources": sorted(cl["sources"]),
                "source_count": n_sources,
                "max_frp_mw": cl["max_frp_mw"],
                "latest_observed_at_utc": cl["latest_observed_at_utc"],
                "classification": classification,
                "is_confirmed_wildfire": False,
                "provenance": "NASA FIRMS clustered detections (unconfirmed)",
            }
        )
    return incidents


class GlobalMonitoringService:
    """Partitioned global NASA FIRMS ingestion with explicit global state machine."""

    def __init__(self, client: FIRMSClient, store: ObservationStore) -> None:
        self.client = client
        self.store = store

    def fetch_global(
        self,
        *,
        sources: list[str] | None = None,
        continents: list[str] | None = None,
        day_range: int = 1,
    ) -> dict[str, Any]:
        req_sources = sources or list(SUPPORTED_GLOBAL_SOURCES)
        partitions = [
            (name, box)
            for name, box in partition_global_bounds()
            if continents is None or name in continents
        ]
        succeeded = 0
        failed = 0
        total_fetched = 0
        errors: dict[str, str] = {}
        per_continent: dict[str, int] = {name: 0 for name, _ in partitions}

        for cname, box in partitions:
            for src in req_sources:
                try:
                    payload = self.client.fetch_area(src, box, day_range=day_range)
                    fetched_at = _utc_now_iso()
                    self.store.preserve_payload(src, fetched_at, payload)
                    parsed = parse_firms_csv(payload, src)
                    accepted = filter_bounds(parsed, box)
                    self.store.add_many(accepted)
                    total_fetched += len(accepted)
                    per_continent[cname] += len(accepted)
                    succeeded += 1
                except Exception as exc:
                    failed += 1
                    errors[f"{cname}:{src}"] = str(exc)

        cached = self.store.list_recent(limit=2500)
        if succeeded > 0 and failed == 0:
            status = GLOBAL_DATA_AVAILABLE if total_fetched > 0 else GLOBAL_NO_DETECTIONS
        elif succeeded > 0 and failed > 0:
            status = GLOBAL_PARTIAL_DATA
        elif cached:
            status = GLOBAL_STALE_DATA
        else:
            status = GLOBAL_DATA_UNAVAILABLE

        return {
            "status": status,
            "partitions_queried": [name for name, _ in partitions],
            "sources_queried": req_sources,
            "succeeded_requests": succeeded,
            "failed_requests": failed,
            "fetched_observations": total_fetched,
            "per_continent_counts": per_continent,
            "cached_observation_count": len(cached),
            "errors": errors,
            "timestamp_utc": _utc_now_iso(),
            "note": "An empty global dataset does not prove zero wildfires exist.",
        }

    def query_viewport(
        self,
        *,
        bounds: dict[str, float] | None = None,
        center_lat: float | None = None,
        center_lon: float | None = None,
        radius_km: float | None = None,
        polygon: list[tuple[float, float]] | None = None,
        limit: int = 2000,
    ) -> dict[str, Any]:
        rows = self.store.list_recent(limit=max(limit, 2500))
        if bounds is not None:
            rows = filter_bounds(rows, bounds)
        if center_lat is not None and center_lon is not None and radius_km is not None:
            rows = filter_radius(rows, center_lat, center_lon, radius_km)
        if polygon:
            rows = filter_polygon(rows, polygon)
        rows = rows[:limit]
        incidents = cluster_hotspots_to_incidents(rows)
        return {
            "count": len(rows),
            "observations": rows,
            "clustered_incidents": incidents,
            "bounds": bounds or GLOBAL_BOUNDS,
        }


class MonitoringAreaStore:
    """SQLite persistence for user-defined monitoring areas and configurable alerts."""

    def __init__(self, db_path: str | Path = "data/firms_observations.sqlite3") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_defaults()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS monitoring_areas (
                area_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                bounds_json TEXT NOT NULL,
                radius_km REAL,
                polygon_json TEXT,
                sources_json TEXT NOT NULL,
                window_days INTEGER NOT NULL DEFAULT 7,
                min_confidence REAL NOT NULL DEFAULT 0.0,
                min_frp REAL NOT NULL DEFAULT 0.0,
                alert_threshold_count INTEGER NOT NULL DEFAULT 1,
                created_at_utc TEXT NOT NULL,
                updated_at_utc TEXT NOT NULL
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS monitoring_alerts (
                alert_id TEXT PRIMARY KEY,
                area_id TEXT NOT NULL,
                area_name TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                message TEXT NOT NULL,
                observation_count INTEGER NOT NULL DEFAULT 0,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                acknowledged_by TEXT,
                acknowledged_at_utc TEXT,
                created_at_utc TEXT NOT NULL
            )
            """
        )
        self.conn.commit()

    def _seed_defaults(self) -> None:
        cur = self.conn.execute("SELECT COUNT(*) FROM monitoring_areas")
        if int(cur.fetchone()[0]) == 0:
            now = _utc_now_iso()
            for item in DEFAULT_SAVED_AREAS:
                self.conn.execute(
                    """
                    INSERT INTO monitoring_areas
                    (area_id, name, bounds_json, radius_km, polygon_json, sources_json, window_days,
                     min_confidence, min_frp, alert_threshold_count, created_at_utc, updated_at_utc)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["area_id"],
                        item["name"],
                        json.dumps(item["bounds"]),
                        item["radius_km"],
                        None,
                        json.dumps(item["sources"]),
                        item["window_days"],
                        item["min_confidence"],
                        item["min_frp"],
                        item["alert_threshold_count"],
                        now,
                        now,
                    ),
                )
            self.conn.commit()

    def list_areas(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM monitoring_areas ORDER BY created_at_utc ASC").fetchall()
        return [
            {
                "area_id": r["area_id"],
                "name": r["name"],
                "bounds": json.loads(r["bounds_json"]),
                "radius_km": r["radius_km"],
                "polygon": json.loads(r["polygon_json"]) if r["polygon_json"] else None,
                "sources": json.loads(r["sources_json"]),
                "window_days": r["window_days"],
                "min_confidence": r["min_confidence"],
                "min_frp": r["min_frp"],
                "alert_threshold_count": r["alert_threshold_count"],
                "created_at_utc": r["created_at_utc"],
                "updated_at_utc": r["updated_at_utc"],
            }
            for r in rows
        ]

    def create_area(
        self,
        *,
        name: str,
        bounds: dict[str, float],
        radius_km: float | None = None,
        polygon: list[tuple[float, float]] | None = None,
        sources: list[str] | None = None,
        window_days: int = 7,
        min_confidence: float = 0.0,
        min_frp: float = 0.0,
        alert_threshold_count: int = 1,
    ) -> dict[str, Any]:
        area_id = f"area-{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        self.conn.execute(
            """
            INSERT INTO monitoring_areas
            (area_id, name, bounds_json, radius_km, polygon_json, sources_json, window_days,
             min_confidence, min_frp, alert_threshold_count, created_at_utc, updated_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                area_id,
                name,
                json.dumps(bounds),
                radius_km,
                json.dumps(polygon) if polygon else None,
                json.dumps(sources or list(SUPPORTED_GLOBAL_SOURCES)),
                int(window_days),
                float(min_confidence),
                float(min_frp),
                int(alert_threshold_count),
                now,
                now,
            ),
        )
        self.conn.commit()
        return next(a for a in self.list_areas() if a["area_id"] == area_id)

    def update_area(self, area_id: str, **updates: Any) -> dict[str, Any]:
        existing = [a for a in self.list_areas() if a["area_id"] == area_id]
        if not existing:
            raise KeyError(f"Unknown monitoring area: {area_id}")
        cur = existing[0]
        name = updates.get("name", cur["name"])
        bounds = updates.get("bounds", cur["bounds"])
        min_frp = float(updates.get("min_frp", cur["min_frp"]))
        min_conf = float(updates.get("min_confidence", cur["min_confidence"]))
        thresh = int(updates.get("alert_threshold_count", cur["alert_threshold_count"]))
        self.conn.execute(
            """
            UPDATE monitoring_areas
            SET name = ?, bounds_json = ?, min_frp = ?, min_confidence = ?, alert_threshold_count = ?, updated_at_utc = ?
            WHERE area_id = ?
            """,
            (name, json.dumps(bounds), min_frp, min_conf, thresh, _utc_now_iso(), area_id),
        )
        self.conn.commit()
        return next(a for a in self.list_areas() if a["area_id"] == area_id)

    def delete_area(self, area_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM monitoring_areas WHERE area_id = ?", (area_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def evaluate_area_alerts(self, area_id: str, observations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        areas = [a for a in self.list_areas() if a["area_id"] == area_id]
        if not areas:
            raise KeyError(f"Unknown monitoring area: {area_id}")
        area = areas[0]
        regional = filter_bounds(observations, area["bounds"])
        if area.get("polygon"):
            regional = filter_polygon(regional, area["polygon"])
        if len(regional) < int(area["alert_threshold_count"]):
            return []

        incidents = cluster_hotspots_to_incidents(regional)
        corroborated = [i for i in incidents if i["source_count"] >= 2]
        alert_type = "MULTI_SOURCE_CORROBORATION" if corroborated else "NEW_SATELLITE_DETECTION"
        severity = "high" if corroborated else "moderate"
        alert_id = f"ALT-{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        msg = f"{area['name']}: {len(regional)} detections ({len(corroborated)} corroborated clusters)."
        self.conn.execute(
            """
            INSERT INTO monitoring_alerts
            (alert_id, area_id, area_name, alert_type, severity, message, observation_count, acknowledged, created_at_utc)
            VALUES (?, ?, ?, ?, ?, ?, ?, 0, ?)
            """,
            (alert_id, area_id, area["name"], alert_type, severity, msg, len(regional), now),
        )
        self.conn.commit()
        return [a for a in self.list_alerts() if a["alert_id"] == alert_id]

    def list_alerts(self, *, unacknowledged_only: bool = False) -> list[dict[str, Any]]:
        sql = "SELECT * FROM monitoring_alerts"
        if unacknowledged_only:
            sql += " WHERE acknowledged = 0"
        sql += " ORDER BY created_at_utc DESC"
        rows = self.conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def acknowledge_alert(self, alert_id: str, *, operator_id: str) -> dict[str, Any]:
        cur = self.conn.execute(
            """
            UPDATE monitoring_alerts
            SET acknowledged = 1, acknowledged_by = ?, acknowledged_at_utc = ?
            WHERE alert_id = ?
            """,
            (operator_id, _utc_now_iso(), alert_id),
        )
        self.conn.commit()
        if cur.rowcount == 0:
            raise KeyError(f"Unknown alert: {alert_id}")
        return next(a for a in self.list_alerts() if a["alert_id"] == alert_id)

    def close(self) -> None:
        self.conn.close()
