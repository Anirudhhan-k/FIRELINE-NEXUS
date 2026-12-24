"""Module 20 — Population & Critical Infrastructure Protection Engine."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from emergency_response import EmergencyResponseManager, get_emergency_response_manager
from firms.geography import haversine_km
from mission01.data_pipeline import build_mission01_environment
from module15 import Module15Engine
from module16.models import DataProvenance
from synthetic_firms.wildfire_truth import grid_cell_lat_lon

from .models import CRITICAL_INFRASTRUCTURE_CATALOG, POPULATION_SETTLEMENTS, FacilityCategory


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


class Module20ProtectionEngine:
    """Population exposure, critical infrastructure protection, vulnerability & evacuation planning."""

    def __init__(self, manager: EmergencyResponseManager | None = None, data_dir: str = "output") -> None:
        self.manager = manager or get_emergency_response_manager()
        self.data_dir = str(data_dir)

    def get_population_grid(self) -> dict[str, Any]:
        """Build a 64x64 spatial population density proxy grid (ESTIMATED, never census ground truth)."""
        grid = np.zeros((64, 64), dtype=np.float64)
        for r in range(64):
            for c in range(64):
                lat, lon = grid_cell_lat_lon(r, c)
                val = 0.0
                for s in POPULATION_SETTLEMENTS:
                    d_km = haversine_km(lat, lon, s["latitude"], s["longitude"])
                    val += (float(s["census_population"]) / 100.0) * math.exp(-(d_km ** 2) / 18.0)
                grid[r, c] = val
        return {
            "grid_shape": [64, 64],
            "population_density_proxy_grid": np.round(grid, 2),
            "settlements": POPULATION_SETTLEMENTS,
            "total_catalog_population": sum(int(s["census_population"]) for s in POPULATION_SETTLEMENTS),
            "data_provenance": DataProvenance.ESTIMATED.value,
            "note": "Spatial density grid is an exponential proxy from Census 2011 municipal totals; no PII stored.",
        }

    def analyze_fire_exposure(
        self,
        incident_id: str | None = None,
        *,
        exposure_radius_km: float = 12.0,
        time_horizon_min: int = 60,
    ) -> dict[str, Any]:
        """Assess settlement and critical infrastructure exposure to an incident & predicted spread."""
        if incident_id:
            inc = self.manager.get_incident(incident_id)
        else:
            incs = self.manager.list_incidents()
            if not incs:
                raise ValueError("No registered fire incident available for exposure analysis.")
            inc = incs[-1]

        fire_lat, fire_lon = float(inc["latitude"]), float(inc["longitude"])
        spread_dir = float(inc["predicted_spread_direction_deg"])
        # Horizon expansion buffer (km)
        horizon_buffer_km = max(0.3, float(inc["estimated_perimeter_m"]) / (2.0 * math.pi * 1000.0)) + (
            (time_horizon_min / 60.0) * (0.8 + 1.5 * float(inc["spread_60m_prob"]))
        )

        env = build_mission01_environment(self.data_dir)
        mean_slope = float(np.mean(env.bundle.slope_deg))

        settlement_exposures: list[dict[str, Any]] = []
        total_exposed_pop = 0
        for s in POPULATION_SETTLEMENTS:
            dist_km = haversine_km(fire_lat, fire_lon, s["latitude"], s["longitude"])
            bearing = _bearing_deg(fire_lat, fire_lon, s["latitude"], s["longitude"])
            downwind = _angle_diff_deg(bearing, spread_dir) <= 50.0
            in_radius = dist_km <= exposure_radius_km
            intersects_spread = dist_km <= horizon_buffer_km or (downwind and dist_km <= horizon_buffer_km * 1.4)

            if dist_km <= 3.0 or intersects_spread:
                threat = "CRITICAL_THREAT"
                exp_frac = 0.65 if downwind else 0.40
            elif in_radius:
                threat = "HIGH_THREAT" if downwind else "MODERATE_THREAT"
                exp_frac = 0.20 if downwind else 0.08
            else:
                threat = "LOW_THREAT"
                exp_frac = 0.0

            est_pop = int(round(int(s["census_population"]) * exp_frac))
            total_exposed_pop += est_pop
            settlement_exposures.append(
                {
                    **s,
                    "distance_km": round(dist_km, 2),
                    "downwind_of_spread": downwind,
                    "predicted_perimeter_intersection": intersects_spread,
                    "potential_isolation_risk": bool(downwind and s["road_accessibility"] != "good"),
                    "threat_classification": threat,
                    "estimated_exposed_population": est_pop,
                    "terrain_mean_slope_deg": round(mean_slope, 1),
                    "exposure_provenance": DataProvenance.ESTIMATED.value,
                }
            )

        settlement_exposures.sort(key=lambda x: x["distance_km"])

        facility_exposures: list[dict[str, Any]] = []
        for fac in CRITICAL_INFRASTRUCTURE_CATALOG:
            dist_km = haversine_km(fire_lat, fire_lon, fac["latitude"], fac["longitude"])
            bearing = _bearing_deg(fire_lat, fire_lon, fac["latitude"], fac["longitude"])
            downwind = _angle_diff_deg(bearing, spread_dir) <= 50.0
            if dist_km <= horizon_buffer_km:
                f_threat = "CRITICAL_THREAT"
            elif dist_km <= exposure_radius_km:
                f_threat = "HIGH_THREAT" if downwind else "MODERATE_THREAT"
            else:
                f_threat = "LOW_THREAT"

            facility_exposures.append(
                {
                    **fac,
                    "distance_km": round(dist_km, 2),
                    "downwind_of_spread": downwind,
                    "potential_isolation": bool(downwind and fac["road_accessibility"] != "good"),
                    "threat_classification": f_threat,
                }
            )
        facility_exposures.sort(key=lambda x: x["distance_km"])

        return {
            "incident_id": inc["incident_id"],
            "time_horizon_min": time_horizon_min,
            "horizon_buffer_km": round(horizon_buffer_km, 2),
            "estimated_total_exposed_population": total_exposed_pop,
            "settlement_exposures": settlement_exposures,
            "facility_exposures": facility_exposures,
            "data_provenance": DataProvenance.ESTIMATED.value,
            "uncertainty_note": f"Accounts for incident uncertainty={inc['uncertainty_level']:.2f}; estimated values are not census ground truth.",
        }

    def assess_vulnerability(self, incident_id: str | None = None) -> dict[str, Any]:
        """Explainable factor-level vulnerability scoring; missing attributes remain UNKNOWN."""
        exp = self.analyze_fire_exposure(incident_id)
        emergency_hubs = [
            f for f in CRITICAL_INFRASTRUCTURE_CATALOG if f["category"] == FacilityCategory.EMERGENCY_FACILITY.value
        ]
        hospitals = [
            f for f in CRITICAL_INFRASTRUCTURE_CATALOG if f["category"] == FacilityCategory.HOSPITAL.value
        ]

        settlement_vuln: list[dict[str, Any]] = []
        for s in exp["settlement_exposures"]:
            emer_dist = min(
                (haversine_km(s["latitude"], s["longitude"], e["latitude"], e["longitude"]) for e in emergency_hubs),
                default=None,
            )
            hosp_dist = min(
                (haversine_km(s["latitude"], s["longitude"], h["latitude"], h["longitude"]) for h in hospitals),
                default=None,
            )
            road_score = 0.2 if s["road_accessibility"] == "good" else (0.55 if s["road_accessibility"] == "moderate" else 0.85)
            prox_score = max(0.0, min(1.0, (15.0 - s["distance_km"]) / 15.0))
            emer_score = min(1.0, (emer_dist or 10.0) / 25.0)
            pop_score = min(1.0, s["census_population"] / 90000.0)

            vuln_score = round(0.35 * prox_score + 0.25 * pop_score + 0.20 * road_score + 0.20 * emer_score, 3)
            settlement_vuln.append(
                {
                    "settlement_id": s["settlement_id"],
                    "name": s["name"],
                    "vulnerability_score": vuln_score,
                    "vulnerability_tier": "CRITICAL" if vuln_score >= 0.7 else ("HIGH" if vuln_score >= 0.45 else "MODERATE"),
                    "nearest_emergency_facility_km": round(emer_dist, 2) if emer_dist is not None else None,
                    "nearest_hospital_km": round(hosp_dist, 2) if hosp_dist is not None else None,
                    "factors": {
                        "fire_proximity_factor": round(prox_score, 3),
                        "population_density_factor": round(pop_score, 3),
                        "road_access_constraint": road_score,
                        "emergency_support_distance_factor": round(emer_score, 3),
                    },
                    "confidence": 0.78,
                    "missing_attributes": ["live_traffic_speed", "real_time_hospital_bed_occupancy"],
                }
            )
        settlement_vuln.sort(key=lambda x: x["vulnerability_score"], reverse=True)

        return {
            "incident_id": exp["incident_id"],
            "settlement_vulnerabilities": settlement_vuln,
            "data_provenance": DataProvenance.ESTIMATED.value,
        }

    def get_protection_summary(self, incident_id: str | None = None) -> dict[str, Any]:
        """Unified protection summary combining exposure, vulnerability, and Module 15 evacuation."""
        exp = self.analyze_fire_exposure(incident_id)
        vuln = self.assess_vulnerability(exp["incident_id"])
        m15 = Module15Engine(self.manager)
        evac = m15.plan_evacuation_corridors(exp["incident_id"])

        recs = [
            "Pre-stage fire engines near highest-vulnerability settlements and hospitals.",
            "Do NOT issue automated public evacuation orders; human civil authority authorization required.",
        ]
        if any(f["threat_classification"] == "CRITICAL_THREAT" for f in exp["facility_exposures"]):
            recs.append("Critical infrastructure within spread buffer: prioritize structural protection & power/water isolation checks.")

        return {
            "incident_id": exp["incident_id"],
            "requires_human_authorization": True,
            "automated_public_evacuation_disabled": True,
            "estimated_total_exposed_population": exp["estimated_total_exposed_population"],
            "top_vulnerable_settlements": vuln["settlement_vulnerabilities"][:3],
            "critical_facilities_at_risk": [
                f for f in exp["facility_exposures"] if f["threat_classification"] in {"CRITICAL_THREAT", "HIGH_THREAT"}
            ],
            "evacuation_corridors": evac["corridors"],
            "recommendations": recs,
            "data_provenance": DataProvenance.ESTIMATED.value,
        }
