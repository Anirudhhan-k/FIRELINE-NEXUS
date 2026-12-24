"""Module 36 — Infrastructure & Critical Asset Protection Engine."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from core.operational_store import OperationalStateStore
from firms.geography import haversine_km
from module16.models import DataProvenance
from module20 import CRITICAL_INFRASTRUCTURE_CATALOG, POPULATION_SETTLEMENTS, FacilityCategory
from module31.models import CommandRole
from module33 import get_module33_engine
from module35 import get_module35_engine


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


ALLOWED_ASSET_CATEGORIES = {
    FacilityCategory.SETTLEMENT.value,
    FacilityCategory.HOSPITAL.value,
    FacilityCategory.HEALTHCARE.value,
    FacilityCategory.SCHOOL_COLLEGE.value,
    FacilityCategory.ELECTRICITY.value,
    FacilityCategory.WATER_INFRASTRUCTURE.value,
    FacilityCategory.EMERGENCY_FACILITY.value,
    FacilityCategory.TRANSPORT_CORRIDOR.value,
    FacilityCategory.SHELTER.value,
    "BUILDING",
    "POWER_INFRASTRUCTURE",
    "COMMUNICATION",
    "ROAD_BRIDGE",
}


class InfrastructureProtectionEngine:
    """Critical asset registry, exposure analysis, explainable prioritization & protection planning."""

    def __init__(self, *, store: OperationalStateStore | None = None) -> None:
        self._store = store
        self.m33 = get_module33_engine()
        self.m35 = get_module35_engine()
        self._assets: dict[str, dict[str, Any]] = {}
        self._plans: dict[str, dict[str, Any]] = {}
        self._audit_log: list[dict[str, Any]] = []
        self._seed_from_module20()
        self._load_from_store()

    def _load_from_store(self) -> None:
        if self._store is None:
            return
        snap = self._store.load_namespace("module36")
        if snap:
            if snap.get("assets"):
                self._assets.update(dict(snap["assets"]))
            self._plans = dict(snap.get("plans") or {})
            self._audit_log = list(snap.get("audit_log") or [])

    def _persist_to_store(self) -> None:
        if self._store is None:
            return
        self._store.save_namespace(
            "module36",
            {"assets": self._assets, "plans": self._plans, "audit_log": self._audit_log},
        )

    def _audit(self, action: str, actor: str, resource: str, detail: str = "") -> None:
        self._audit_log.append(
            {
                "audit_id": f"M36A-{len(self._audit_log) + 1:05d}",
                "timestamp_utc": _utc_now_iso(),
                "action": action,
                "actor": actor,
                "resource": resource,
                "detail": detail,
            }
        )
        self._persist_to_store()

    def _require_write_perm(self, role: CommandRole | str, actor: str, resource: str) -> CommandRole:
        r = CommandRole(role)
        if r == CommandRole.READ_ONLY_OBSERVER:
            self._audit("PERMISSION_DENIED", actor, resource, f"role={r.value}")
            raise PermissionError(f"Role '{r.value}' cannot modify infrastructure assets or plans.")
        return r

    def _seed_from_module20(self) -> None:
        now_iso = _utc_now_iso()
        for s in POPULATION_SETTLEMENTS:
            self._assets[s["settlement_id"]] = {
                "asset_id": s["settlement_id"],
                "name": s["name"],
                "category": FacilityCategory.SETTLEMENT.value,
                "latitude": float(s["latitude"]),
                "longitude": float(s["longitude"]),
                "importance_weight": 0.85,
                "road_accessibility": s.get("road_accessibility", "unknown"),
                "verification_status": "CENSUS_BASELINE",
                "data_provenance": s["data_provenance"],
                "updated_at_utc": now_iso,
            }
        for fac in CRITICAL_INFRASTRUCTURE_CATALOG:
            cat = fac["category"].value if hasattr(fac["category"], "value") else str(fac["category"])
            self._assets[fac["facility_id"]] = {
                "asset_id": fac["facility_id"],
                "name": fac["name"],
                "category": cat,
                "latitude": float(fac["latitude"]),
                "longitude": float(fac["longitude"]),
                "importance_weight": float(fac.get("criticality_weight", 0.8)),
                "road_accessibility": fac.get("road_accessibility", "unknown"),
                "verification_status": fac.get("verification_status", "REFERENCE_CATALOG"),
                "data_provenance": fac["data_provenance"],
                "updated_at_utc": now_iso,
            }

    # --- Registry ---
    def register_asset(
        self,
        *,
        name: str,
        category: str,
        latitude: float,
        longitude: float,
        importance_weight: float = 0.75,
        road_accessibility: str = "unknown",
        data_provenance: str = DataProvenance.CACHED.value,
        verification_status: str = "SUBMITTED",
        operator_id: str = "gis_analyst",
        role: CommandRole | str = CommandRole.ANALYST,
    ) -> dict[str, Any]:
        self._require_write_perm(role, operator_id, name)
        cat = category.upper()
        if cat not in ALLOWED_ASSET_CATEGORIES:
            raise ValueError(f"Unsupported asset category '{category}'.")
        if not (-90.0 <= float(latitude) <= 90.0 and -180.0 <= float(longitude) <= 180.0):
            raise ValueError("Invalid geographic coordinates.")
        if not name.strip():
            raise ValueError("Asset name is required.")

        dups = [
            a["asset_id"]
            for a in self._assets.values()
            if a["category"] == cat and haversine_km(latitude, longitude, a["latitude"], a["longitude"]) <= 0.1
        ]
        aid = f"AST-{uuid.uuid4().hex[:8].upper()}"
        asset = {
            "asset_id": aid,
            "name": name.strip(),
            "category": cat,
            "latitude": float(latitude),
            "longitude": float(longitude),
            "importance_weight": round(max(0.0, min(1.0, float(importance_weight))), 2),
            "road_accessibility": road_accessibility,
            "verification_status": verification_status,
            "data_provenance": data_provenance,
            "possible_duplicate_ids": dups,
            "updated_at_utc": _utc_now_iso(),
        }
        self._assets[aid] = asset
        self._audit("ASSET_REGISTERED", operator_id, aid, f"category={cat}, dups={len(dups)}")
        return asset

    def import_geojson(
        self,
        geojson_obj: dict[str, Any],
        *,
        operator_id: str = "gis_analyst",
        role: CommandRole | str = CommandRole.ANALYST,
    ) -> dict[str, Any]:
        self._require_write_perm(role, operator_id, "geojson_import")
        if geojson_obj.get("type") != "FeatureCollection" or not isinstance(geojson_obj.get("features"), list):
            raise ValueError("Invalid GeoJSON FeatureCollection.")
        imported: list[str] = []
        for feat in geojson_obj["features"]:
            geom = feat.get("geometry") or {}
            if geom.get("type") != "Point" or len(geom.get("coordinates", [])) < 2:
                continue
            lon, lat = geom["coordinates"][0], geom["coordinates"][1]
            props = feat.get("properties") or {}
            rec = self.register_asset(
                name=str(props.get("name") or "Imported Asset"),
                category=str(props.get("category") or "BUILDING"),
                latitude=float(lat),
                longitude=float(lon),
                data_provenance=str(props.get("data_provenance") or DataProvenance.CACHED.value),
                operator_id=operator_id,
                role=role,
            )
            imported.append(rec["asset_id"])
        return {"imported_count": len(imported), "asset_ids": imported}

    def search_assets(self, *, category: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
        rows = list(self._assets.values())
        if category and category != "All":
            rows = [a for a in rows if a["category"] == category]
        if query and query.strip():
            q = query.strip().lower()
            rows = [a for a in rows if q in a["name"].lower() or q in a["asset_id"].lower() or q in a["category"].lower()]
        return rows

    def export_geojson(self) -> dict[str, Any]:
        return {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [a["longitude"], a["latitude"]]},
                    "properties": {
                        "asset_id": a["asset_id"],
                        "name": a["name"],
                        "category": a["category"],
                        "verification_status": a["verification_status"],
                        "data_provenance": a["data_provenance"],
                    },
                }
                for a in self._assets.values()
            ],
        }

    # --- Exposure, Vulnerability & Prioritization ---
    def analyze_exposure(
        self,
        *,
        fire_lat: float = 11.410,
        fire_lon: float = 76.696,
        radius_km: float = 5.0,
        exposure_source: str = "SIMULATED_PERIMETER",
        include_uncertainty: bool = False,
    ) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for a in self._assets.values():
            d = haversine_km(fire_lat, fire_lon, a["latitude"], a["longitude"])
            items.append(
                {
                    "asset_id": a["asset_id"],
                    "name": a["name"],
                    "category": a["category"],
                    "distance_km": round(d, 2),
                    "exposed": d <= radius_km,
                    "road_accessibility": a["road_accessibility"],
                    "importance_weight": a["importance_weight"],
                    "data_provenance": a["data_provenance"],
                }
            )
        items.sort(key=lambda x: x["distance_km"])
        uq_summary = None
        if include_uncertainty:
            ens = self.m35.run_ensemble_simulation(n_runs=2, base_seed=42, steps=3)
            uq_summary = {"experiment_id": ens["experiment_id"], "mean_spatial_variance": ens["mean_spatial_variance"]}
        return {
            "reference_point": {"latitude": fire_lat, "longitude": fire_lon},
            "exposure_radius_km": radius_km,
            "exposure_source": exposure_source,
            "total_assets": len(items),
            "exposed_count": sum(1 for i in items if i["exposed"]),
            "uncertainty_context": uq_summary,
            "assets": items,
        }

    def prioritize_assets(self, *, fire_lat: float = 11.410, fire_lon: float = 76.696, radius_km: float = 5.0) -> dict[str, Any]:
        exp = self.analyze_exposure(fire_lat=fire_lat, fire_lon=fire_lon, radius_km=radius_km)
        ranked: list[dict[str, Any]] = []
        access_penalty = {"good": 0.1, "moderate": 0.3, "poor": 0.6, "unknown": 0.4}
        for item in exp["assets"]:
            prox_score = max(0.0, 1.0 - (item["distance_km"] / max(radius_km * 2.0, 1.0)))
            acc_pen = access_penalty.get(str(item["road_accessibility"]).lower(), 0.4)
            composite = round(0.45 * prox_score + 0.35 * item["importance_weight"] + 0.20 * acc_pen, 3)
            tier = "REVIEW_PRIORITY_HIGH" if composite >= 0.65 else ("REVIEW_PRIORITY_MODERATE" if composite >= 0.40 else "REVIEW_PRIORITY_LOW")
            ranked.append(
                {
                    **item,
                    "priority_score": composite,
                    "review_priority": tier,
                    "contributing_factors": {
                        "proximity_factor": round(prox_score, 3),
                        "importance_weight": item["importance_weight"],
                        "access_constraint_factor": acc_pen,
                    },
                }
            )
        ranked.sort(key=lambda x: x["priority_score"], reverse=True)
        return {
            "ranked_assets": ranked,
            "methodology_disclaimer": (
                "Explainable decision-support ranking only; NOT an official emergency risk classification or damage prediction."
            ),
        }

    def analyze_critical_services(self, *, fire_lat: float = 11.410, fire_lon: float = 76.696, radius_km: float = 5.0) -> dict[str, Any]:
        exp = self.analyze_exposure(fire_lat=fire_lat, fire_lon=fire_lon, radius_km=radius_km)["assets"]
        sectors = {
            "healthcare": [FacilityCategory.HOSPITAL.value, FacilityCategory.HEALTHCARE.value],
            "power": [FacilityCategory.ELECTRICITY.value, "POWER_INFRASTRUCTURE"],
            "water": [FacilityCategory.WATER_INFRASTRUCTURE.value],
            "transportation": [FacilityCategory.TRANSPORT_CORRIDOR.value, "ROAD_BRIDGE"],
        }
        summary: dict[str, Any] = {}
        for sec, cats in sectors.items():
            matched = [a for a in exp if a["category"] in cats]
            summary[sec] = {
                "asset_count": len(matched),
                "exposed_count": sum(1 for a in matched if a["exposed"]),
                "nearest_km": matched[0]["distance_km"] if matched else None,
            }
        return {
            "sectors": summary,
            "network_limitation": "Full power-grid topology and live road-closure graphs are not bundled; analysis reflects registered asset proximity only.",
        }

    # --- Protection Planning ---
    def create_protection_plan(
        self,
        *,
        asset_id: str,
        recommended_measures: list[str],
        rationale: str,
        operator_id: str = "ops_01",
        role: CommandRole | str = CommandRole.OPERATIONS_COORDINATOR,
    ) -> dict[str, Any]:
        self._require_write_perm(role, operator_id, asset_id)
        if asset_id not in self._assets:
            raise KeyError(f"Asset '{asset_id}' not found.")
        pid = f"PLN36-{uuid.uuid4().hex[:8].upper()}"
        plan = {
            "plan_id": pid,
            "asset_id": asset_id,
            "asset_name": self._assets[asset_id]["name"],
            "recommended_measures": list(recommended_measures),
            "rationale": rationale,
            "status": "PENDING_HUMAN_REVIEW",
            "auto_dispatched": False,
            "created_by": operator_id,
            "created_at_utc": _utc_now_iso(),
        }
        self._plans[pid] = plan
        self._audit("PROTECTION_PLAN_CREATED", operator_id, pid, asset_id)
        return plan

    def list_protection_plans(self) -> list[dict[str, Any]]:
        return list(self._plans.values())

    def list_audit_log(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return list(self._audit_log[-limit:])
