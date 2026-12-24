"""Multi-satellite data fusion, historical queries, GeoJSON/CSV export, and downstream integration."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from firms.geography import filter_bounds, haversine_km
from firms.global_monitoring import cluster_hotspots_to_incidents
from firms.storage import ObservationStore
from module16.models import DataProvenance

from .connectors import get_satellite_provider_statuses

RESOLUTION_BY_SOURCE_M: dict[str, float] = {
    "MODIS_NRT": 1000.0,
    "VIIRS_SNPP_NRT": 375.0,
    "VIIRS_NOAA20_NRT": 375.0,
    "VIIRS_NOAA21_NRT": 375.0,
}


class SatelliteFusionEngine:
    """Multi-sensor normalization, conflict detection, and historical database query engine."""

    def __init__(self, firms_db_path: str | Path = "data/firms_observations.sqlite3") -> None:
        self.firms_db_path = Path(firms_db_path)

    def query_history(
        self,
        *,
        bounds: dict[str, float] | None = None,
        start_utc: str | None = None,
        end_utc: str | None = None,
        limit: int = 2000,
    ) -> dict[str, Any]:
        if not self.firms_db_path.is_file():
            return {
                "status": DataProvenance.UNAVAILABLE.value,
                "count": 0,
                "observations": [],
                "note": "Observation SQLite database not found; zero cached records does not prove zero fires.",
            }
        store = ObservationStore(self.firms_db_path)
        try:
            rows = store.list_recent(limit=limit)
            meta = store.last_ingestion_status()
        finally:
            store.close()

        if bounds is not None:
            rows = filter_bounds(rows, bounds)
        if start_utc:
            rows = [r for r in rows if str(r.get("observed_at_utc", "")) >= start_utc]
        if end_utc:
            rows = [r for r in rows if str(r.get("observed_at_utc", "")) <= end_utc]

        return {
            "status": DataProvenance.CACHED.value if rows else DataProvenance.UNAVAILABLE.value,
            "count": len(rows),
            "last_fetched_at_utc": meta.get("last_fetched_at_utc"),
            "observations": rows,
        }

    def fuse_observations(self, observations: list[dict[str, Any]]) -> dict[str, Any]:
        """Fuse multi-satellite observations without averaging incompatible confidence schemas."""
        if not observations:
            return {
                "status": DataProvenance.UNAVAILABLE.value,
                "raw_count": 0,
                "deduplicated_count": 0,
                "fused_events": [],
                "conflicts": [],
                "note": "Empty observation set; does not prove zero wildfires exist.",
            }

        seen_ids: set[str] = set()
        normalized: list[dict[str, Any]] = []
        for obs in observations:
            oid = str(obs.get("observation_id", ""))
            if oid and oid in seen_ids:
                continue
            if oid:
                seen_ids.add(oid)
            src = str(obs.get("source", "UNKNOWN"))
            normalized.append(
                {
                    **obs,
                    "sensor_resolution_m": RESOLUTION_BY_SOURCE_M.get(src),
                    "source_confidence_raw": obs.get("confidence"),
                    "confidence_schema": "MODIS_0_100" if "MODIS" in src else "VIIRS_CATEGORICAL_OR_NUMERIC",
                }
            )

        clusters = cluster_hotspots_to_incidents(normalized, spatial_radius_km=2.0)

        # Detect cross-sensor confidence/FRP conflicts within 2 km
        conflicts: list[dict[str, Any]] = []
        for cl in clusters:
            members = [
                n
                for n in normalized
                if haversine_km(float(n["latitude"]), float(n["longitude"]), cl["latitude"], cl["longitude"]) <= 2.0
            ]
            confs = {str(m.get("source_confidence_raw", "")).lower() for m in members}
            if len(members) >= 2 and ("h" in confs or "high" in confs) and ("l" in confs or "low" in confs):
                conflicts.append(
                    {
                        "cluster_id": cl["cluster_id"],
                        "sources": cl["sources"],
                        "reason": "Cross-sensor confidence disagreement (high vs low within 2 km).",
                    }
                )

        return {
            "status": DataProvenance.CACHED.value,
            "raw_count": len(observations),
            "deduplicated_count": len(normalized),
            "fused_events": clusters,
            "conflicts": conflicts,
            "providers": get_satellite_provider_statuses(),
        }

    @staticmethod
    def export_geojson(observations: list[dict[str, Any]]) -> str:
        features = [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(o["longitude"]), float(o["latitude"])]},
                "properties": {
                    "observation_id": o.get("observation_id"),
                    "source": o.get("source"),
                    "observed_at_utc": o.get("observed_at_utc"),
                    "fetched_at_utc": o.get("fetched_at_utc"),
                    "confidence": o.get("confidence"),
                    "frp_mw": o.get("frp_mw"),
                },
            }
            for o in observations
        ]
        return json.dumps({"type": "FeatureCollection", "features": features}, indent=2)

    @staticmethod
    def export_csv(observations: list[dict[str, Any]]) -> str:
        buf = io.StringIO()
        fields = ["observation_id", "source", "latitude", "longitude", "observed_at_utc", "fetched_at_utc", "confidence", "frp_mw"]
        writer = csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in observations:
            writer.writerow(row)
        return buf.getvalue()
