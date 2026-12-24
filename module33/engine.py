"""Module 33 — Geospatial Digital Twin & Terrain Intelligence Engine."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from emergency_response import NILGIRIS_WATER_SOURCES
from firms.geography import NILGIRIS_BOUNDS, haversine_km
from firms.storage import ObservationStore
from mission01.data_pipeline import build_mission01_environment
from module16.models import DataProvenance
from module18 import get_module18_twin, query_elevation_cell
from module20 import CRITICAL_INFRASTRUCTURE_CATALOG, POPULATION_SETTLEMENTS
from synthetic_firms.wildfire_truth import grid_cell_lat_lon

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_terrain_cell(elevation_m: float, slope_deg: float, curvature: float) -> str:
    if curvature >= 8.0:
        return "RIDGE_CREST"
    if curvature <= -8.0:
        return "VALLEY_CONCAVE"
    if slope_deg >= 25.0:
        return "STEEP_SLOPE"
    if slope_deg >= 10.0:
        return "MODERATE_SLOPE"
    return "GENTLE_OR_FLAT"


class GeospatialDigitalTwinEngine:
    """Unified Geospatial Digital Twin reusing Mission 01, Module 18, Module 20, and FIRMS."""

    def __init__(self, data_dir: str = "output", firms_db_path: Path | None = None) -> None:
        self.data_dir = str(data_dir)
        self.firms_db_path = firms_db_path or (PROJECT_ROOT / "data" / "firms_observations.sqlite3")
        self.m18 = get_module18_twin()

    def validate_coordinates(self, latitude: float, longitude: float) -> dict[str, Any]:
        if not (-90.0 <= float(latitude) <= 90.0 and -180.0 <= float(longitude) <= 180.0):
            raise ValueError("Invalid geographic coordinates.")
        in_nilgiris = (
            NILGIRIS_BOUNDS["south"] <= latitude <= NILGIRIS_BOUNDS["north"]
            and NILGIRIS_BOUNDS["west"] <= longitude <= NILGIRIS_BOUNDS["east"]
        )
        # Nearest 64x64 grid cell
        best_r, best_c, best_d = 0, 0, float("inf")
        for r in range(64):
            for c in range(64):
                la, lo = grid_cell_lat_lon(r, c)
                d = (la - latitude) ** 2 + (lo - longitude) ** 2
                if d < best_d:
                    best_d = d
                    best_r, best_c = r, c
        return {
            "latitude": float(latitude),
            "longitude": float(longitude),
            "in_nilgiris_bounds": in_nilgiris,
            "nearest_grid_row": best_r,
            "nearest_grid_col": best_c,
            "crs": "EPSG:4326 -> EPSG:32643 (64x64x100m)",
        }

    def get_terrain_overview(self, *, stride: int = 2, exaggeration: float = 2.0) -> dict[str, Any]:
        mesh = self.m18.get_terrain(stride=stride, exaggeration=exaggeration)
        elev = mesh["elevation_m"]
        slope = mesh["slope_deg"]
        curv = mesh["curvature"]
        rows, cols = elev.shape
        classes = [[classify_terrain_cell(float(elev[r, c]), float(slope[r, c]), float(curv[r, c])) for c in range(cols)] for r in range(rows)]
        return {
            "crs": mesh["crs"],
            "resolution_m": mesh["resolution_m"],
            "stride": mesh["stride"],
            "exaggeration": mesh["exaggeration"],
            "shape": mesh["shape"],
            "min_elevation_m": mesh["min_elevation_m"],
            "max_elevation_m": mesh["max_elevation_m"],
            "mean_slope_deg": mesh["mean_slope_deg"],
            "lat_grid": mesh["lat_grid"].tolist(),
            "lon_grid": mesh["lon_grid"].tolist(),
            "elevation_m": elev.tolist(),
            "z_exaggerated": mesh["z_exaggerated"].tolist(),
            "slope_deg": slope.tolist(),
            "aspect_deg": mesh["aspect_deg"].tolist(),
            "hillshade": mesh["hillshade"].tolist(),
            "terrain_classes": classes,
            "provenance": mesh["provenance"],
        }

    def generate_elevation_profile(
        self,
        *,
        start_row: int = 10,
        start_col: int = 10,
        end_row: int = 54,
        end_col: int = 54,
        samples: int = 25,
    ) -> dict[str, Any]:
        for v in (start_row, start_col, end_row, end_col):
            if not (0 <= int(v) < 64):
                raise ValueError("Grid coordinates must be in [0, 63].")
        n = max(2, min(100, int(samples)))
        env = build_mission01_environment(self.data_dir)
        b = env.bundle
        rs = np.linspace(start_row, end_row, n)
        cs = np.linspace(start_col, end_col, n)
        profile: list[dict[str, Any]] = []
        lat0, lon0 = grid_cell_lat_lon(start_row, start_col)
        for i, (r_f, c_f) in enumerate(zip(rs, cs)):
            r, c = int(round(r_f)), int(round(c_f))
            la, lo = grid_cell_lat_lon(r, c)
            dist_km = haversine_km(lat0, lon0, la, lo)
            elev = float(b.elevation_m[r, c])
            slp = float(b.slope_deg[r, c])
            asp = float(b.aspect_deg[r, c])
            profile.append(
                {
                    "sample_index": i,
                    "row": r,
                    "col": c,
                    "latitude": round(la, 6),
                    "longitude": round(lo, 6),
                    "distance_km": round(dist_km, 3),
                    "elevation_m": round(elev, 2),
                    "slope_deg": round(slp, 2),
                    "aspect_deg": round(asp, 2),
                }
            )
        elevs = [p["elevation_m"] for p in profile]
        return {
            "start": {"row": start_row, "col": start_col},
            "end": {"row": end_row, "col": end_col},
            "samples": n,
            "total_distance_km": profile[-1]["distance_km"],
            "elevation_gain_m": round(max(elevs) - min(elevs), 2),
            "profile": profile,
            "provenance": DataProvenance.CACHED.value,
        }

    def get_vegetation_and_fuel(self, *, stride: int = 2) -> dict[str, Any]:
        veg = self.m18.get_vegetation_layer(stride=stride)
        dens = veg["fuel_density_norm"].astype(np.float64)
        load = veg["fuel_load_kg_m2"].astype(np.float64)
        # 3x3 neighborhood fuel continuity index
        padded = np.pad(dens, 1, mode="edge")
        continuity = (
            padded[:-2, :-2] + padded[:-2, 1:-1] + padded[:-2, 2:]
            + padded[1:-1, :-2] + dens + padded[1:-1, 2:]
            + padded[2:, :-2] + padded[2:, 1:-1] + padded[2:, 2:]
        ) / 9.0
        risk_score = np.clip(0.55 * continuity + 0.45 * (load / max(float(np.max(load)), 1e-6)), 0.0, 1.0)
        return {
            "shape": list(dens.shape),
            "veg_code": veg["veg_code"].tolist(),
            "fuel_load_kg_m2": np.round(load, 3).tolist(),
            "fuel_density_norm": np.round(dens, 3).tolist(),
            "fuel_moisture": np.round(veg["fuel_moisture"], 3).tolist(),
            "fuel_continuity_index": np.round(continuity, 3).tolist(),
            "spatial_fuel_risk": np.round(risk_score, 3).tolist(),
            "mean_fuel_load_kg_m2": round(float(np.mean(load)), 3),
            "mean_continuity": round(float(np.mean(continuity)), 3),
            "provenance": veg["provenance"],
            "assumptions_note": "Fuel moisture and continuity are estimated from Mission 01 land-cover grids; live in-situ fuel moisture sensors are unavailable.",
        }

    def get_infrastructure_exposure(
        self,
        *,
        fire_lat: float = 11.410,
        fire_lon: float = 76.696,
        radius_km: float = 5.0,
    ) -> dict[str, Any]:
        assets: list[dict[str, Any]] = []
        for s in POPULATION_SETTLEMENTS:
            d = haversine_km(fire_lat, fire_lon, s["latitude"], s["longitude"])
            assets.append(
                {
                    "asset_id": s["settlement_id"],
                    "name": s["name"],
                    "category": "SETTLEMENT",
                    "latitude": s["latitude"],
                    "longitude": s["longitude"],
                    "distance_km": round(d, 2),
                    "exposed": d <= radius_km,
                    "data_provenance": s["data_provenance"],
                }
            )
        for fac in CRITICAL_INFRASTRUCTURE_CATALOG:
            d = haversine_km(fire_lat, fire_lon, fac["latitude"], fac["longitude"])
            assets.append(
                {
                    "asset_id": fac["facility_id"],
                    "name": fac["name"],
                    "category": fac["category"].value if hasattr(fac["category"], "value") else str(fac["category"]),
                    "latitude": fac["latitude"],
                    "longitude": fac["longitude"],
                    "distance_km": round(d, 2),
                    "exposed": d <= radius_km,
                    "data_provenance": fac["data_provenance"],
                }
            )
        for ws in NILGIRIS_WATER_SOURCES:
            d = haversine_km(fire_lat, fire_lon, ws["latitude"], ws["longitude"])
            assets.append(
                {
                    "asset_id": ws["source_id"],
                    "name": ws["name"],
                    "category": "WATER_SOURCE",
                    "latitude": ws["latitude"],
                    "longitude": ws["longitude"],
                    "distance_km": round(d, 2),
                    "exposed": d <= radius_km,
                    "data_provenance": DataProvenance.CACHED.value,
                }
            )
        assets.sort(key=lambda x: x["distance_km"])
        return {
            "reference_point": {"latitude": fire_lat, "longitude": fire_lon},
            "exposure_radius_km": radius_km,
            "total_assets": len(assets),
            "exposed_count": sum(1 for a in assets if a["exposed"]),
            "assets": assets,
            "unavailable_layers": {
                "detailed_buildings_and_roads": DataProvenance.UNKNOWN.value,
                "note": "Granular building footprints and live road-closure telemetry are not bundled and are not fabricated.",
            },
        }

    def analyze_terrain_fire_influence(self, *, row: int = 30, col: int = 30, wind_dir_deg: float = 225.0) -> dict[str, Any]:
        cell = query_elevation_cell(row, col, data_dir=self.data_dir)
        slope = float(cell["slope_deg"])
        aspect = float(cell["aspect_deg"])
        # Diagnostic terrain modifier (not added on top of Member 2 CA, which already models slope & wind)
        slope_factor = round(min(3.0, math.exp(0.05 * slope)), 3)
        # Solar pre-heating is higher on S/SW aspects (180-240 deg in N hemisphere)
        aspect_rad = math.radians(aspect - 210.0)
        aspect_solar_factor = round(1.0 + 0.15 * math.cos(aspect_rad), 3)
        wind_alignment = round(math.cos(math.radians(aspect - wind_dir_deg)), 3)
        uncertainty = round(min(0.95, 0.15 + 0.012 * slope), 3)
        return {
            "cell": cell,
            "diagnostic_slope_factor": slope_factor,
            "diagnostic_aspect_solar_factor": aspect_solar_factor,
            "wind_aspect_alignment": wind_alignment,
            "terrain_uncertainty": uncertainty,
            "double_counting_guard": "Diagnostic analysis only; Member 2 CA physics already integrates terrain slope and wind.",
        }

    def compute_spatial_risk_grid(self, *, stride: int = 2) -> dict[str, Any]:
        terr = self.m18.get_terrain(stride=stride, exaggeration=1.0)
        veg = self.get_vegetation_and_fuel(stride=stride)
        slope_norm = np.clip(terr["slope_deg"] / 45.0, 0.0, 1.0)
        fuel_risk = np.array(veg["spatial_fuel_risk"], dtype=np.float64)
        combined = np.clip(0.40 * slope_norm + 0.60 * fuel_risk, 0.0, 1.0)
        return {
            "shape": list(combined.shape),
            "risk_grid": np.round(combined, 3).tolist(),
            "mean_risk": round(float(np.mean(combined)), 3),
            "max_risk": round(float(np.max(combined)), 3),
            "provenance": DataProvenance.ESTIMATED.value,
        }

    def _load_firms_hotspots(self, limit: int = 200) -> tuple[list[dict[str, Any]], str]:
        if not self.firms_db_path.is_file():
            return [], DataProvenance.UNAVAILABLE.value
        store = ObservationStore(self.firms_db_path)
        try:
            rows = store.list_recent(limit=limit)
        finally:
            store.close()
        return rows, (DataProvenance.CACHED.value if rows else DataProvenance.UNAVAILABLE.value)

    def get_digital_twin_state(self, *, steps: int = 6, stride: int = 2, exaggeration: float = 2.0) -> dict[str, Any]:
        terr = self.get_terrain_overview(stride=stride, exaggeration=exaggeration)
        sim = self.m18.simulate_fire_timeline(steps=steps, exaggeration=exaggeration)
        hotspots, hs_prov = self._load_firms_hotspots(limit=200)
        infra = self.get_infrastructure_exposure(radius_km=5.0)
        return {
            "generated_at_utc": _utc_now_iso(),
            "terrain_summary": {
                "crs": terr["crs"],
                "resolution_m": terr["resolution_m"],
                "min_elevation_m": terr["min_elevation_m"],
                "max_elevation_m": terr["max_elevation_m"],
                "mean_slope_deg": terr["mean_slope_deg"],
                "provenance": terr["provenance"],
            },
            "simulated_fire": {
                "steps": steps,
                "frames": sim["frames"],
                "provenance": DataProvenance.SIMULATED.value,
                "notice": "Simulated fire boundaries (Member 2 CA) — NOT actual satellite observations.",
            },
            "observed_satellite_hotspots": {
                "count": len(hotspots),
                "hotspots": hotspots[:50],
                "provenance": hs_prov,
            },
            "infrastructure_exposure": {
                "total_assets": infra["total_assets"],
                "exposed_count": infra["exposed_count"],
            },
        }

    def export_geojson(self, *, steps: int = 4) -> dict[str, Any]:
        features: list[dict[str, Any]] = []
        infra = self.get_infrastructure_exposure(radius_km=5.0)
        for a in infra["assets"]:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [a["longitude"], a["latitude"]]},
                    "properties": {
                        "layer": "infrastructure",
                        "id": a["asset_id"],
                        "name": a["name"],
                        "category": a["category"],
                        "exposed": a["exposed"],
                        "data_provenance": a["data_provenance"],
                    },
                }
            )
        sim = self.m18.simulate_fire_timeline(steps=steps, exaggeration=1.0)
        last_frame = sim["frames"][-1]
        for pt in last_frame.get("burning_points_3d", [])[:150]:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [pt["longitude"], pt["latitude"]]},
                    "properties": {
                        "layer": "simulated_fire_front",
                        "step": last_frame["step"],
                        "data_provenance": DataProvenance.SIMULATED.value,
                    },
                }
            )
        hotspots, hs_prov = self._load_firms_hotspots(limit=50)
        for h in hotspots:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [h["longitude"], h["latitude"]]},
                    "properties": {
                        "layer": "satellite_hotspot",
                        "satellite": h.get("satellite"),
                        "observed_at_utc": h.get("observed_at_utc"),
                        "data_provenance": hs_prov,
                    },
                }
            )
        return {"type": "FeatureCollection", "features": features}
