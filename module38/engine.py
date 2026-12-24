"""Module 38 — Post-Fire Damage Assessment & Recovery Intelligence Engine."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np

from core.operational_store import OperationalStateStore
from module16.models import DataProvenance
from module19 import analyze_burned_area_and_vegetation_change, make_demo_spectral_pair
from module31.models import CommandRole
from module33 import get_module33_engine
from module34 import get_module34_engine
from module36 import get_module36_engine

DAMAGE_EVIDENCE_CLASSES = {
    "DIRECTLY_OBSERVED_DAMAGE",
    "SATELLITE_CANDIDATE",
    "MODEL_ESTIMATED",
    "UNVERIFIED_REPORT",
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class PostFireRecoveryEngine:
    """Burn-scar, damage verification, ecological/soil/watershed proxies, recovery & restoration engine."""

    def __init__(self, *, store: OperationalStateStore | None = None) -> None:
        self._store = store
        self.m33 = get_module33_engine()
        self.m34 = get_module34_engine()
        self.m36 = get_module36_engine()
        self._damage_reports: dict[str, dict[str, Any]] = {}
        self._restoration_plans: list[dict[str, Any]] = []
        self._audit_log: list[dict[str, Any]] = []
        self._load_from_store()

    def _load_from_store(self) -> None:
        if self._store is None:
            return
        snap = self._store.load_namespace("module38")
        if snap:
            self._damage_reports = dict(snap.get("damage_reports") or {})
            self._restoration_plans = list(snap.get("restoration_plans") or [])
            self._audit_log = list(snap.get("audit_log") or [])

    def _persist_to_store(self) -> None:
        if self._store is None:
            return
        self._store.save_namespace(
            "module38",
            {
                "damage_reports": self._damage_reports,
                "restoration_plans": self._restoration_plans,
                "audit_log": self._audit_log,
            },
        )

    def _audit(self, action: str, actor: str, resource: str, detail: str = "") -> None:
        self._audit_log.append(
            {
                "audit_id": f"M38A-{len(self._audit_log) + 1:05d}",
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
            raise PermissionError(f"Role '{r.value}' cannot submit or verify damage assessments.")
        return r

    def run_burn_scar_ecological_soil_watershed(
        self,
        *,
        center_lat: float = 11.410,
        center_lon: float = 76.696,
    ) -> dict[str, Any]:
        """Run spectral burn-scar, ecological proxy, slope×burn soil proxy, and watershed exposure."""
        ba = analyze_burned_area_and_vegetation_change(**make_demo_spectral_pair())
        dnbr = np.asarray(ba["dnbr_grid"], dtype=np.float64)
        mean_dnbr = round(float(np.mean(dnbr)), 4)
        high_sev_frac = round(float(np.mean(dnbr >= 0.44)), 4)

        # Intersect with Module 33 terrain slope (resized/matched via stride=1 or mean slope)
        terr = self.m33.get_terrain_overview(stride=2, exaggeration=1.0)
        slope = np.asarray(terr["slope_deg"], dtype=np.float64)
        # Align shapes if spectral demo grid differs from terrain stride grid
        min_r = min(dnbr.shape[0], slope.shape[0])
        min_c = min(dnbr.shape[1], slope.shape[1])
        dnbr_sub = dnbr[:min_r, :min_c]
        slope_sub = slope[:min_r, :min_c]
        erosion_proxy_frac = round(float(np.mean((dnbr_sub >= 0.27) & (slope_sub >= 15.0))), 4)

        perim = self.m34.extract_fire_perimeter(
            perimeter_type="AI_ESTIMATED",
            center_lat=center_lat,
            center_lon=center_lon,
            radius_km=max(0.5, float(np.sqrt(max(ba["estimated_burned_area_ha"], 1.0) / 314.16))),
        )
        svc = self.m36.analyze_critical_services(fire_lat=center_lat, fire_lon=center_lon, radius_km=5.0)
        water_exposed = svc["sectors"]["water"]["exposed_count"]

        return {
            "generated_at_utc": _utc_now_iso(),
            "burn_scar": {
                "estimated_burned_area_ha": ba["estimated_burned_area_ha"],
                "mean_dnbr": mean_dnbr,
                "high_severity_fraction": high_sev_frac,
                "data_provenance": ba["data_provenance"],
                "geojson": perim["geojson"],
                "caveat": "Spectral vegetation change (dNBR/NDVI) does not by itself confirm structural or wildfire damage.",
            },
            "ecological_impact_proxy": {
                "habitat_disturbance_index": round(min(1.0, 0.5 * high_sev_frac + 0.5 * max(0.0, mean_dnbr)), 3),
                "distinction_note": "Proxy derived from spectral change; not a direct biodiversity or field ecological survey.",
            },
            "soil_erosion_proxy": {
                "high_susceptibility_fraction": erosion_proxy_frac,
                "methodology": "Terrain slope >= 15 deg intersected with dNBR >= 0.27.",
                "limitation": "Proxy only; does not represent direct in-situ soil degradation or sediment measurements.",
            },
            "watershed_exposure": {
                "water_assets_within_5km": water_exposed,
                "limitation": "Reflects spatial proximity to registered water assets; does not measure water contamination.",
            },
        }

    # --- Post-Fire Damage Assessment ---
    def submit_damage_report(
        self,
        *,
        asset_id: str,
        evidence_class: str = "UNVERIFIED_REPORT",
        severity_note: str = "Observed scorched perimeter",
        operator_id: str = "field_01",
        role: CommandRole | str = CommandRole.FIELD_TEAM_LEADER,
    ) -> dict[str, Any]:
        self._require_write_perm(role, operator_id, asset_id)
        eclass = evidence_class.upper()
        if eclass not in DAMAGE_EVIDENCE_CLASSES:
            raise ValueError(f"evidence_class must be one of {sorted(DAMAGE_EVIDENCE_CLASSES)}")
        assets = {a["asset_id"]: a for a in self.m36.search_assets()}
        if asset_id not in assets:
            raise KeyError(f"Asset '{asset_id}' not found in Module 36 registry.")

        rid = f"DMG-{uuid.uuid4().hex[:8].upper()}"
        rep = {
            "report_id": rid,
            "asset_id": asset_id,
            "asset_name": assets[asset_id]["name"],
            "evidence_class": eclass,
            "severity_note": severity_note.strip(),
            "verification_status": "PENDING_VERIFICATION",
            "submitted_by": operator_id,
            "submitted_at_utc": _utc_now_iso(),
        }
        self._damage_reports[rid] = rep
        self._audit("DAMAGE_REPORT_SUBMITTED", operator_id, rid, f"asset={asset_id}, class={eclass}")
        return rep

    def verify_damage_report(
        self,
        report_id: str,
        *,
        decision: str = "VERIFIED",
        operator_id: str = "cmd_01",
        role: CommandRole | str = CommandRole.INCIDENT_COMMANDER,
        notes: str = "",
    ) -> dict[str, Any]:
        self._require_write_perm(role, operator_id, report_id)
        if report_id not in self._damage_reports:
            raise KeyError(f"Damage report '{report_id}' not found.")
        rep = self._damage_reports[report_id]
        rep["verification_status"] = decision.upper()
        rep["verified_by"] = operator_id
        rep["verified_at_utc"] = _utc_now_iso()
        rep["verification_notes"] = notes
        self._audit("DAMAGE_REPORT_VERIFIED", operator_id, report_id, f"status={rep['verification_status']}")
        return rep

    def list_damage_reports(self) -> list[dict[str, Any]]:
        return list(self._damage_reports.values())

    # --- Vegetation Recovery & Restoration Prioritization ---
    def analyze_recovery_timeseries(self, *, months: int = 6) -> dict[str, Any]:
        n = max(2, min(24, int(months)))
        series = [
            {
                "month_offset": m,
                "ndvi_proxy": round(0.28 + 0.04 * m, 3),
                "data_provenance": DataProvenance.SIMULATED.value,
            }
            for m in range(n)
        ]
        return {
            "months": n,
            "series": series,
            "seasonal_caveat": "Demonstration recovery trajectory; seasonal greening must not be equated with permanent ecological restoration.",
        }

    def prioritize_restoration(self, *, fire_lat: float = 11.410, fire_lon: float = 76.696) -> dict[str, Any]:
        analysis = self.run_burn_scar_ecological_soil_watershed(center_lat=fire_lat, center_lon=fire_lon)
        pri = self.m36.prioritize_assets(fire_lat=fire_lat, fire_lon=fire_lon, radius_km=5.0)
        soil_frac = analysis["soil_erosion_proxy"]["high_susceptibility_fraction"]
        recommendations: list[dict[str, Any]] = []
        for a in pri["ranked_assets"][:10]:
            score = round(min(1.0, 0.6 * a["priority_score"] + 0.4 * soil_frac), 3)
            tier = "RESTORATION_PRIORITY_HIGH" if score >= 0.55 else "RESTORATION_PRIORITY_MODERATE"
            recommendations.append(
                {
                    "asset_id": a["asset_id"],
                    "name": a["name"],
                    "restoration_score": score,
                    "priority_tier": tier,
                    "suggested_action": "Field erosion & watershed buffer inspection",
                    "auto_authorized": False,
                }
            )
        return {
            "generated_at_utc": _utc_now_iso(),
            "recommendations": recommendations,
            "auto_authorized": False,
            "note": "Restoration priorities require human authorization and field inspection.",
        }

    def list_audit_log(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return list(self._audit_log[-limit:])
