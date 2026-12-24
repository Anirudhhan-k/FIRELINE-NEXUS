"""Module 26 — FIRELINE GLOBAL: Earth-scale multi-region monitoring, 3D globe & compatibility guard."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from emergency_response import discover_nearby_resources, get_emergency_response_manager
from firms.geography import (
    CONTINENT_BOUNDS,
    GLOBAL_BOUNDS,
    NILGIRIS_BOUNDS,
    PRESET_MONITORING_BOUNDS,
    REGION_BOUNDS,
    filter_bounds,
    haversine_km,
)
from firms.global_monitoring import MonitoringAreaStore, cluster_hotspots_to_incidents
from firms.storage import ObservationStore
from module16.models import DataProvenance
from module21 import ScenarioConfig, get_module21_lab

COUNTRY_BOUNDS: dict[str, dict[str, float]] = {
    "India": {"west": 68.0, "south": 6.0, "east": 97.5, "north": 37.5},
    "Brazil": {"west": -74.0, "south": -33.8, "east": -34.7, "north": 5.3},
    "United States": {"west": -125.0, "south": 24.5, "east": -66.9, "north": 49.4},
    "Australia": {"west": 112.9, "south": -43.7, "east": 153.6, "north": -10.0},
    "Greece": {"west": 19.3, "south": 34.8, "east": 28.3, "north": 41.8},
    "Indonesia": {"west": 95.0, "south": -11.0, "east": 141.0, "north": 6.1},
    "Canada": {"west": -141.0, "south": 41.7, "east": -52.6, "north": 83.1},
    "South Africa": {"west": 16.4, "south": -34.9, "east": 32.9, "north": -22.1},
}

ALL_GLOBAL_REGIONS: dict[str, dict[str, Any]] = {
    "Global Earth": {"scale": "Global", "bounds": GLOBAL_BOUNDS},
    **{k: {"scale": "Continental", "bounds": v} for k, v in CONTINENT_BOUNDS.items()},
    **{k: {"scale": "Country", "bounds": v} for k, v in COUNTRY_BOUNDS.items()},
    **{k: {"scale": "Regional", "bounds": v} for k, v in PRESET_MONITORING_BOUNDS.items()},
    "South India / Western Ghats": {"scale": "Regional", "bounds": REGION_BOUNDS["South India / Western Ghats"]},
    "Nilgiris": {"scale": "Local", "bounds": NILGIRIS_BOUNDS},
}


def check_64x64_grid_compatibility(bounds: dict[str, float]) -> dict[str, Any]:
    """Verify whether a bounding box can be represented by the 64x64x100m (6.4 km x 6.4 km) grid."""
    width_km = haversine_km(
        (bounds["south"] + bounds["north"]) / 2.0,
        bounds["west"],
        (bounds["south"] + bounds["north"]) / 2.0,
        bounds["east"],
    )
    height_km = haversine_km(bounds["south"], bounds["west"], bounds["north"], bounds["west"])
    compatible = max(width_km, height_km) <= 40.0
    return {
        "width_km": round(width_km, 1),
        "height_km": round(height_km, 1),
        "grid_64x64_100m_compatible": compatible,
        "note": (
            "Compatible with local 64x64x100m simulation grid."
            if compatible
            else "Region exceeds 40 km span; 64x64x100m grid cannot directly represent entire countries/continents without tiling."
        ),
    }


class FirelineGlobalEngine:
    """Earth-scale monitoring, multi-region comparison, 3D globe & global E2E demo."""

    def __init__(self, firms_db_path: str | Path = "data/firms_observations.sqlite3") -> None:
        self.firms_db_path = Path(firms_db_path)

    def list_regions(self, *, scale: str | None = None) -> list[dict[str, Any]]:
        out = []
        for name, info in ALL_GLOBAL_REGIONS.items():
            if scale and info["scale"].lower() != scale.lower():
                continue
            compat = check_64x64_grid_compatibility(info["bounds"])
            out.append({"region_name": name, "scale": info["scale"], "bounds": info["bounds"], **compat})
        return out

    def _load_cached_observations(self) -> tuple[list[dict[str, Any]], str]:
        if not self.firms_db_path.is_file():
            return [], DataProvenance.UNAVAILABLE.value
        store = ObservationStore(self.firms_db_path)
        try:
            rows = store.list_recent(limit=2500)
        finally:
            store.close()
        return rows, (DataProvenance.CACHED.value if rows else DataProvenance.UNAVAILABLE.value)

    def compare_regions(self, region_names: list[str]) -> dict[str, Any]:
        rows, obs_prov = self._load_cached_observations()
        vehicles = get_emergency_response_manager().list_vehicles()
        comparisons: list[dict[str, Any]] = []

        for rname in region_names:
            info = ALL_GLOBAL_REGIONS.get(rname)
            if info is None:
                raise KeyError(f"Unknown region: {rname}")
            b = info["bounds"]
            reg_obs = filter_bounds(rows, b)
            clusters = cluster_hotspots_to_incidents(reg_obs) if reg_obs else []
            c_lat = (b["south"] + b["north"]) / 2.0
            c_lon = (b["west"] + b["east"]) / 2.0
            res_disc = discover_nearby_resources(c_lat, c_lon, radius_km=250.0, vehicles=vehicles)
            compat = check_64x64_grid_compatibility(b)

            comparisons.append(
                {
                    "region_name": rname,
                    "scale": info["scale"],
                    "center": {"latitude": round(c_lat, 4), "longitude": round(c_lon, 4)},
                    "cached_observations": len(reg_obs),
                    "clustered_incidents": len(clusters),
                    "cataloged_water_sources": len(res_disc["water_sources"]),
                    "simulated_vehicles_nearby": len(res_disc["vehicles_and_crews"]),
                    "grid_64x64_100m_compatible": compat["grid_64x64_100m_compatible"],
                    "resolution_note": compat["note"],
                    "observation_provenance": obs_prov,
                }
            )

        return {
            "compared_at_utc": datetime.now(timezone.utc).isoformat(),
            "regions": comparisons,
            "note": "Empty observation counts reflect cached FIRMS store only and do not prove zero wildfires.",
        }

    def get_earth_globe_data(self) -> dict[str, Any]:
        rows, obs_prov = self._load_cached_observations()
        ma = MonitoringAreaStore(self.firms_db_path)
        try:
            saved_areas = ma.list_areas()
        finally:
            ma.close()

        area_markers = [
            {
                "area_id": a["area_id"],
                "name": a["name"],
                "latitude": round((a["bounds"]["south"] + a["bounds"]["north"]) / 2.0, 4),
                "longitude": round((a["bounds"]["west"] + a["bounds"]["east"]) / 2.0, 4),
            }
            for a in saved_areas
        ]
        return {
            "saved_monitoring_areas": area_markers,
            "hotspot_sample": rows[:300],
            "observation_provenance": obs_prov,
        }

    def run_global_e2e_demo(self, *, region_a: str = "Nilgiris", region_b: str = "California") -> dict[str, Any]:
        comp = self.compare_regions([region_a, region_b])
        sim_result = None
        for r in comp["regions"]:
            if r["region_name"] == "Nilgiris" and r["grid_64x64_100m_compatible"]:
                sim_result = get_module21_lab().run_single_scenario(
                    ScenarioConfig(name="Global-E2E-Nilgiris-Subgrid", steps=4, seed=42)
                )
                break
        return {
            "demo_id": "GLOBAL-E2E-DEMO",
            "classification": "DEMONSTRATION_CACHED_AND_SIMULATED",
            "comparison": comp,
            "compatible_local_simulation": sim_result,
        }
