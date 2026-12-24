"""Module 34 — Advanced Satellite & Drone Intelligence Engine."""

from __future__ import annotations

import hashlib
import io
import math
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from firms.geography import haversine_km
from module16.models import DataProvenance
from module19 import (
    analyze_burned_area_and_vegetation_change,
    get_module19_engine,
    get_satellite_provider_statuses,
    make_demo_spectral_pair,
)
from module31.models import CommandRole
from module32.evidence import extract_image_metadata, suggest_visual_indicators

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ALLOWED_DRONE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
MAX_DRONE_BYTES = 10 * 1024 * 1024


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _polygon_area_ha(coords_lonlat: list[list[float]]) -> float:
    """Approximate planar geodesic area in hectares for small wildfire polygons."""
    if len(coords_lonlat) < 4:
        return 0.0
    lat0 = sum(p[1] for p in coords_lonlat[:-1]) / (len(coords_lonlat) - 1)
    m_per_deg_lat = 111132.0
    m_per_deg_lon = 111320.0 * math.cos(math.radians(lat0))
    pts = [(p[0] * m_per_deg_lon, p[1] * m_per_deg_lat) for p in coords_lonlat]
    area_m2 = 0.0
    for i in range(len(pts) - 1):
        area_m2 += pts[i][0] * pts[i + 1][1] - pts[i + 1][0] * pts[i][1]
    return round(abs(area_m2) * 0.5 / 10000.0, 3)


class SatelliteDroneIntelligenceEngine:
    """Unified Satellite, Thermal, Drone, CV Detection, Change, Perimeter & Fusion Engine."""

    def __init__(self, *, firms_db_path: Path | None = None, drone_dir: Path | None = None) -> None:
        self.firms_db_path = firms_db_path or (PROJECT_ROOT / "data" / "firms_observations.sqlite3")
        self.drone_dir = drone_dir or (PROJECT_ROOT / "data" / "drone_imagery")
        self.m19 = get_module19_engine()
        if firms_db_path is not None:
            from module19.fusion import SatelliteFusionEngine

            self.m19 = SatelliteFusionEngine(firms_db_path=self.firms_db_path)

        self._drone_images: dict[str, dict[str, Any]] = {}
        self._drone_hashes: dict[str, str] = {}
        self._detections: dict[str, dict[str, Any]] = {}
        self._perimeters: dict[str, dict[str, Any]] = {}
        self._jobs: list[dict[str, Any]] = []
        self._audit_log: list[dict[str, Any]] = []

    def _audit(self, action: str, actor: str, resource: str, detail: str = "") -> None:
        self._audit_log.append(
            {
                "audit_id": f"M34A-{len(self._audit_log) + 1:05d}",
                "timestamp_utc": _utc_now_iso(),
                "action": action,
                "actor": actor,
                "resource": resource,
                "detail": detail,
            }
        )

    # --- Satellite & Thermal ---
    def get_provider_health(self) -> list[dict[str, Any]]:
        return get_satellite_provider_statuses()

    def query_satellite_observations(
        self,
        *,
        source: str | None = None,
        bounds: dict[str, float] | None = None,
        start_utc: str | None = None,
        end_utc: str | None = None,
        limit: int = 500,
    ) -> dict[str, Any]:
        hist = self.m19.query_history(bounds=bounds, start_utc=start_utc, end_utc=end_utc, limit=limit)
        obs = hist["observations"]
        if source and source != "All":
            obs = [o for o in obs if o.get("source") == source or o.get("satellite") == source]
        return {
            "status": DataProvenance.CACHED.value if obs else DataProvenance.UNAVAILABLE.value,
            "count": len(obs),
            "last_fetched_at_utc": hist.get("last_fetched_at_utc"),
            "observations": obs,
            "note": "Empty observation set does not prove zero wildfires; satellite revisit and cloud cover apply.",
        }

    def list_thermal_anomalies(
        self,
        *,
        source: str | None = None,
        min_frp: float = 0.0,
        limit: int = 500,
    ) -> dict[str, Any]:
        sat = self.query_satellite_observations(source=source, limit=limit)
        anomalies: list[dict[str, Any]] = []
        for o in sat["observations"]:
            frp = float(o.get("frp_mw") or 0.0)
            if frp < min_frp:
                continue
            cand_class = "HIGH_FRP_CANDIDATE" if frp >= 50.0 else ("MODERATE_THERMAL_CANDIDATE" if frp >= 10.0 else "LOW_THERMAL_ANOMALY")
            anomalies.append(
                {
                    **o,
                    "candidate_class": cand_class,
                    "classification": "thermal_anomaly_unconfirmed",
                    "false_positive_caveat": "Thermal anomalies may include industrial flares, agricultural burns, or sun glint.",
                }
            )
        return {
            "status": sat["status"],
            "count": len(anomalies),
            "anomalies": anomalies,
            "disclaimer": "Thermal anomalies are NOT confirmed wildfires.",
        }

    # --- Drone Intelligence ---
    def ingest_drone_imagery(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        flight_id: str = "UAV-FLIGHT-01",
        drone_id: str = "UAV-01",
        sensor_type: str = "RGB",
        latitude: float | None = None,
        longitude: float | None = None,
        altitude_m: float | None = None,
        captured_at_utc: str | None = None,
        is_synthetic: bool = False,
        operator_id: str = "drone_op_01",
    ) -> dict[str, Any]:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_DRONE_EXT:
            raise ValueError(f"Unsupported drone imagery format '{ext}'.")
        if not raw_bytes:
            raise ValueError("Uploaded drone imagery is empty.")
        if len(raw_bytes) > MAX_DRONE_BYTES:
            raise ValueError("Drone imagery exceeds 10 MB limit.")

        self.drone_dir.mkdir(parents=True, exist_ok=True)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        img_id = f"DRN-{uuid.uuid4().hex[:8].upper()}"
        out_path = self.drone_dir / f"{img_id}{ext}"
        out_path.write_bytes(raw_bytes)

        meta = extract_image_metadata(raw_bytes)
        lat = latitude if latitude is not None else meta.get("exif_latitude")
        lon = longitude if longitude is not None else meta.get("exif_longitude")
        dup_of = self._drone_hashes.get(sha256)
        if dup_of is None:
            self._drone_hashes[sha256] = img_id

        rec = {
            "drone_image_id": img_id,
            "original_filename": Path(filename).name,
            "stored_path": str(out_path),
            "sha256": sha256,
            "duplicate_of_image_id": dup_of,
            "flight_id": flight_id,
            "drone_id": drone_id,
            "sensor_type": sensor_type.upper(),
            "latitude": lat,
            "longitude": lon,
            "altitude_m": altitude_m,
            "captured_at_utc": captured_at_utc or meta.get("exif_timestamp") or _utc_now_iso(),
            "ingested_at_utc": _utc_now_iso(),
            "is_synthetic": bool(is_synthetic),
            "data_provenance": DataProvenance.SIMULATED.value if is_synthetic else DataProvenance.CACHED.value,
            "live_telemetry_connected": False,
            "metadata": meta,
        }
        self._drone_images[img_id] = rec
        self._audit("DRONE_IMAGERY_INGESTED", operator_id, img_id, f"flight={flight_id}, sensor={sensor_type}")
        return rec

    def load_demo_drone_dataset(self) -> dict[str, Any]:
        """Load an explicitly labeled simulated drone dataset for demonstration/testing."""
        img = Image.new("RGB", (640, 480), color=(225, 115, 35))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return self.ingest_drone_imagery(
            filename="nilgiris_uav_demo.png",
            raw_bytes=buf.getvalue(),
            flight_id="DEMO-NILGIRIS-UAV-01",
            drone_id="SIM-UAV-01",
            sensor_type="RGB",
            latitude=11.412,
            longitude=76.698,
            altitude_m=180.0,
            is_synthetic=True,
            operator_id="demo_operator",
        )

    def list_drone_imagery(self) -> list[dict[str, Any]]:
        return list(self._drone_images.values())

    # --- AI Fire Detection & Image Processing ---
    def run_ai_detection(self, drone_image_id: str) -> dict[str, Any]:
        if drone_image_id not in self._drone_images:
            raise KeyError(f"Drone image '{drone_image_id}' not found.")
        rec = self._drone_images[drone_image_id]
        raw = Path(rec["stored_path"]).read_bytes()
        indicators = suggest_visual_indicators(raw)
        det_id = f"DET-{uuid.uuid4().hex[:8].upper()}"
        det = {
            "detection_id": det_id,
            "drone_image_id": drone_image_id,
            "latitude": rec["latitude"],
            "longitude": rec["longitude"],
            "suggested_indicators": indicators["suggested_indicators"],
            "confidence_note": "Heuristic visual score only; NOT a statistically calibrated wildfire probability.",
            "verification_status": "PENDING_HUMAN_REVIEW",
            "requires_human_verification": True,
            "is_synthetic": rec["is_synthetic"],
            "created_at_utc": _utc_now_iso(),
        }
        self._detections[det_id] = det
        self._jobs.append({"job_id": f"JOB-{len(self._jobs) + 1:04d}", "type": "AI_DETECTION", "target": drone_image_id, "status": "COMPLETED", "completed_at_utc": _utc_now_iso()})
        return det

    def verify_detection(self, detection_id: str, *, decision: str, operator_id: str, role: CommandRole | str, notes: str = "") -> dict[str, Any]:
        r = CommandRole(role)
        if r == CommandRole.READ_ONLY_OBSERVER:
            raise PermissionError("Read-only Observer cannot verify AI fire candidates.")
        if detection_id not in self._detections:
            raise KeyError(f"Detection '{detection_id}' not found.")
        det = self._detections[detection_id]
        det["verification_status"] = decision.upper()
        det["verified_by"] = operator_id
        det["verified_at_utc"] = _utc_now_iso()
        det["verification_notes"] = notes
        self._audit("AI_DETECTION_REVIEWED", operator_id, detection_id, f"status={det['verification_status']}")
        return det

    # --- Change Detection (Reuses Module 19) ---
    def run_change_detection(self) -> dict[str, Any]:
        res = analyze_burned_area_and_vegetation_change(**make_demo_spectral_pair())
        serializable = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in res.items()}
        self._jobs.append({"job_id": f"JOB-{len(self._jobs) + 1:04d}", "type": "CHANGE_DETECTION", "target": "spectral_pair", "status": "COMPLETED", "completed_at_utc": _utc_now_iso()})
        return serializable

    # --- Fire Perimeter Extraction ---
    def extract_fire_perimeter(
        self,
        *,
        perimeter_type: str = "AI_ESTIMATED",
        center_lat: float = 11.410,
        center_lon: float = 76.696,
        radius_km: float = 1.2,
        vertices: int = 12,
    ) -> dict[str, Any]:
        allowed = {"OBSERVED", "MANUALLY_VERIFIED", "AI_ESTIMATED", "SIMULATED"}
        ptype = perimeter_type.upper()
        if ptype not in allowed:
            raise ValueError(f"perimeter_type must be one of {sorted(allowed)}")
        n = max(4, min(64, int(vertices)))
        deg_lat = radius_km / 111.132
        deg_lon = radius_km / (111.320 * math.cos(math.radians(center_lat)))
        ring: list[list[float]] = []
        for i in range(n):
            ang = 2.0 * math.pi * i / n
            ring.append([round(center_lon + deg_lon * math.cos(ang), 6), round(center_lat + deg_lat * math.sin(ang), 6)])
        ring.append(list(ring[0]))
        area_ha = _polygon_area_ha(ring)
        pid = f"PER-{uuid.uuid4().hex[:8].upper()}"
        geojson = {
            "type": "FeatureCollection",
            "crs": "EPSG:4326",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Polygon", "coordinates": [ring]},
                    "properties": {
                        "perimeter_id": pid,
                        "perimeter_type": ptype,
                        "estimated_area_ha": area_ha,
                        "created_at_utc": _utc_now_iso(),
                    },
                }
            ],
        }
        rec = {"perimeter_id": pid, "perimeter_type": ptype, "area_ha": area_ha, "geojson": geojson}
        self._perimeters[pid] = rec
        return rec

    # --- Multi-Source Sensor Fusion ---
    def run_multi_source_fusion(self, *, radius_km: float = 15.0) -> dict[str, Any]:
        sat_hist = self.query_satellite_observations(limit=500)
        sat_fused = self.m19.fuse_observations(sat_hist["observations"])
        drone_list = list(self._drone_images.values())

        fused_items: list[dict[str, Any]] = []
        for ev in sat_fused.get("fused_events", []):
            ev_lat = ev.get("centroid_latitude") or ev.get("latitude")
            ev_lon = ev.get("centroid_longitude") or ev.get("longitude")
            matched_drones = []
            if ev_lat is not None and ev_lon is not None:
                for d in drone_list:
                    if d["latitude"] is not None and d["longitude"] is not None:
                        if haversine_km(float(ev_lat), float(ev_lon), float(d["latitude"]), float(d["longitude"])) <= radius_km:
                            matched_drones.append(d["drone_image_id"])
            fused_items.append(
                {
                    "fusion_id": f"FUS-{len(fused_items) + 1:04d}",
                    "satellite_sources": ev.get("sources", []),
                    "drone_image_ids": matched_drones,
                    "latitude": ev_lat,
                    "longitude": ev_lon,
                    "source_provenance": DataProvenance.CACHED.value,
                }
            )
        return {
            "generated_at_utc": _utc_now_iso(),
            "satellite_raw_count": sat_fused.get("raw_count", 0),
            "satellite_deduplicated_count": sat_fused.get("deduplicated_count", 0),
            "drone_imagery_count": len(drone_list),
            "fused_clusters": fused_items,
            "double_counting_prevented": True,
        }

    def list_audit_log(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return list(self._audit_log[-limit:])
