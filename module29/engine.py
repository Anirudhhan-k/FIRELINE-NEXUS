"""Module 29 — Evacuation Zones, Route Verification, Shelter Registry, Scenario Sim & Approvals."""

from __future__ import annotations

import copy
import os
import uuid
from datetime import datetime, timezone
from typing import Any

from emergency_response import DetectionSourceType, EmergencyResponseManager, get_emergency_response_manager
from firms.geography import haversine_km
from module15 import Module15Engine
from module16 import DataProvenance
from module20 import Module20ProtectionEngine

from .models import (
    SHELTER_REGISTRY_DEFAULTS,
    EvacuationZoneStatus,
    PlanApprovalStatus,
    RouteVerificationStatus,
    ShelterStatus,
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_polygon(polygon: list[list[float]] | list[tuple[float, float]]) -> list[list[float]]:
    if len(polygon) < 3:
        raise ValueError("Evacuation zone polygon must contain at least 3 coordinate vertices.")
    clean: list[list[float]] = []
    for pt in polygon:
        if len(pt) != 2:
            raise ValueError("Each polygon vertex must be [lat, lon].")
        lat, lon = float(pt[0]), float(pt[1])
        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
            raise ValueError(f"Invalid coordinates in polygon: ({lat}, {lon})")
        clean.append([lat, lon])
    return clean


class EvacuationIntelligenceEngine:
    """Decision-support evacuation planning engine integrated with Modules 15, 20, 23, 28."""

    def __init__(self, manager: EmergencyResponseManager | None = None) -> None:
        self.manager = manager or get_emergency_response_manager()
        self._zones: dict[str, dict[str, Any]] = {}
        self._shelters: dict[str, dict[str, Any]] = {
            s["shelter_id"]: copy.deepcopy(s) for s in SHELTER_REGISTRY_DEFAULTS
        }
        self._plans: dict[str, dict[str, Any]] = {}
        self._messages: list[dict[str, Any]] = []
        self._scenarios: list[dict[str, Any]] = []

    # --- Zone Management ---
    def create_zone(
        self,
        *,
        name: str,
        polygon: list[list[float]] | list[tuple[float, float]],
        incident_id: str | None = None,
        status: EvacuationZoneStatus | str = EvacuationZoneStatus.MONITORING,
        operator_id: str = "system",
        rationale: str = "Initial draft zone",
    ) -> dict[str, Any]:
        clean_poly = _validate_polygon(polygon)
        st = EvacuationZoneStatus(status)
        zid = f"EVZ-{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        zone = {
            "zone_id": zid,
            "name": name,
            "polygon": clean_poly,
            "incident_id": incident_id,
            "status": st.value,
            "is_government_order": False,
            "created_at_utc": now,
            "updated_at_utc": now,
            "history": [{"timestamp_utc": now, "actor": operator_id, "status": st.value, "rationale": rationale}],
        }
        self._zones[zid] = zone
        return zone

    def update_zone_status(
        self, zone_id: str, *, status: EvacuationZoneStatus | str, operator_id: str, rationale: str
    ) -> dict[str, Any]:
        z = self._zones.get(zone_id)
        if z is None:
            raise KeyError(f"Unknown evacuation zone: {zone_id}")
        if not operator_id.strip():
            raise ValueError("operator_id is required.")
        st = EvacuationZoneStatus(status)
        now = _utc_now_iso()
        z["status"] = st.value
        z["updated_at_utc"] = now
        z["history"].append({"timestamp_utc": now, "actor": operator_id, "status": st.value, "rationale": rationale})
        return z

    def delete_zone(self, zone_id: str) -> bool:
        return self._zones.pop(zone_id, None) is not None

    def list_zones(self) -> list[dict[str, Any]]:
        return list(self._zones.values())

    # --- Shelter Intelligence ---
    def list_shelters(self) -> list[dict[str, Any]]:
        return list(self._shelters.values())

    def verify_shelter(
        self,
        shelter_id: str,
        *,
        operating_status: ShelterStatus | str,
        operator_id: str,
        verified_capacity: int | None = None,
        verified_occupancy: int | None = None,
    ) -> dict[str, Any]:
        sh = self._shelters.get(shelter_id)
        if sh is None:
            raise KeyError(f"Unknown shelter: {shelter_id}")
        st = ShelterStatus(operating_status)
        sh["operating_status"] = st.value
        sh["verified_capacity"] = int(verified_capacity) if verified_capacity is not None else sh["verified_capacity"]
        sh["verified_occupancy"] = int(verified_occupancy) if verified_occupancy is not None else sh["verified_occupancy"]
        sh["verified_by"] = operator_id
        sh["verified_at_utc"] = _utc_now_iso()
        return sh

    # --- Route Assessment ---
    def assess_routes(
        self,
        *,
        origin_lat: float,
        origin_lon: float,
        shelter_id: str,
        incident_id: str | None = None,
        has_live_road_traffic: bool = False,
    ) -> dict[str, Any]:
        sh = self._shelters.get(shelter_id)
        if sh is None:
            raise KeyError(f"Unknown shelter: {shelter_id}")
        dist_km = round(haversine_km(origin_lat, origin_lon, sh["latitude"], sh["longitude"]) * 1.25, 2)
        hazard_intersect = False
        if incident_id:
            inc = self.manager.get_incident(incident_id)
            mid_lat = (origin_lat + sh["latitude"]) / 2.0
            mid_lon = (origin_lon + sh["longitude"]) / 2.0
            if haversine_km(mid_lat, mid_lon, inc["latitude"], inc["longitude"]) <= 2.0:
                hazard_intersect = True

        if hazard_intersect:
            status = RouteVerificationStatus.BLOCKED_OR_UNSAFE.value
        elif not has_live_road_traffic:
            status = RouteVerificationStatus.UNVERIFIED.value
        else:
            status = RouteVerificationStatus.UNVERIFIED.value

        return {
            "origin": {"latitude": origin_lat, "longitude": origin_lon},
            "destination_shelter": sh,
            "estimated_distance_km": dist_km,
            "hazard_intersection_detected": hazard_intersect,
            "route_verification_status": status,
            "has_live_traffic_data": has_live_road_traffic,
            "assessed_at_utc": _utc_now_iso(),
            "limitations": [
                "No live road-traffic or bridge-closure telemetry connected; route is UNVERIFIED.",
                "Never classify an unverified route as confirmed safe.",
            ],
        }

    # --- Evacuation Scenario Simulator ---
    def simulate_evacuation_scenario(
        self,
        *,
        zone_id: str,
        estimated_demand_people: int = 1200,
        departure_rate_per_hr: int = 450,
    ) -> dict[str, Any]:
        if zone_id not in self._zones:
            raise KeyError(f"Unknown evacuation zone: {zone_id}")
        total_verified_cap = sum(
            int(s["verified_capacity"])
            for s in self._shelters.values()
            if s["verified_capacity"] is not None and s["operating_status"] == ShelterStatus.VERIFIED_OPEN.value
        )
        duration_hr = round(estimated_demand_people / max(1, departure_rate_per_hr), 2)
        unserved = max(0, estimated_demand_people - total_verified_cap) if total_verified_cap > 0 else None
        sim = {
            "scenario_id": f"EVS-{uuid.uuid4().hex[:8]}",
            "classification": "SIMULATION / DEMONSTRATION ONLY",
            "zone_id": zone_id,
            "estimated_demand_people": int(estimated_demand_people),
            "departure_rate_per_hr": int(departure_rate_per_hr),
            "estimated_evacuation_duration_hr": duration_hr,
            "verified_open_shelter_capacity": total_verified_cap,
            "unserved_demand_people": unserved,
            "capacity_warning": "No verified shelter capacities recorded; unserved demand is UNKNOWN." if total_verified_cap == 0 else None,
            "data_provenance": DataProvenance.SIMULATED.value,
            "created_at_utc": _utc_now_iso(),
        }
        self._scenarios.append(sim)
        return sim

    # --- Plans, Approvals & Community Messaging ---
    def create_plan(self, *, zone_id: str, incident_id: str | None = None, created_by: str = "planner") -> dict[str, Any]:
        if zone_id not in self._zones:
            raise KeyError(f"Unknown evacuation zone: {zone_id}")
        pid = f"EVP-{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        plan = {
            "plan_id": pid,
            "zone_id": zone_id,
            "incident_id": incident_id,
            "approval_status": PlanApprovalStatus.DRAFT.value,
            "is_public_order_issued": False,
            "created_by": created_by,
            "created_at_utc": now,
            "updated_at_utc": now,
            "audit_trail": [{"timestamp_utc": now, "actor": created_by, "action": "PLAN_CREATED"}],
        }
        self._plans[pid] = plan
        return plan

    def review_plan(
        self, plan_id: str, *, action: str, operator_id: str, rationale: str = ""
    ) -> dict[str, Any]:
        plan = self._plans.get(plan_id)
        if plan is None:
            raise KeyError(f"Unknown evacuation plan: {plan_id}")
        if not operator_id.strip():
            raise ValueError("Authorized operator_id is required.")
        act = action.lower().strip()
        if act == "submit":
            plan["approval_status"] = PlanApprovalStatus.PENDING_REVIEW.value
        elif act == "approve":
            plan["approval_status"] = PlanApprovalStatus.APPROVED.value
            plan["approved_by"] = operator_id
        elif act == "reject":
            plan["approval_status"] = PlanApprovalStatus.REJECTED.value
        elif act == "request_changes":
            plan["approval_status"] = PlanApprovalStatus.CHANGES_REQUESTED.value
        else:
            raise ValueError(f"Unsupported plan action: {action}")
        now = _utc_now_iso()
        plan["updated_at_utc"] = now
        plan["audit_trail"].append({"timestamp_utc": now, "actor": operator_id, "action": f"PLAN_{act.upper()}", "rationale": rationale})
        return plan

    def draft_and_send_message(
        self,
        *,
        plan_id: str,
        language: str = "en",
        channel: str = "in_app",
        operator_id: str = "officer",
        approved: bool = False,
    ) -> dict[str, Any]:
        plan = self._plans.get(plan_id)
        if plan is None:
            raise KeyError(f"Unknown evacuation plan: {plan_id}")
        if channel != "in_app" and (not approved or plan["approval_status"] != PlanApprovalStatus.APPROVED.value):
            raise PermissionError("External public messaging requires an APPROVED plan and explicit approval.")

        provider_ok = channel == "in_app" or bool(os.getenv("SMTP_HOST") or os.getenv("TWILIO_SID"))
        delivery_status = (
            "IN_APP_DRAFT_RECORDED"
            if channel == "in_app"
            else ("QUEUED_TO_PROVIDER" if provider_ok else "FAILED_PROVIDER_UNCONFIGURED")
        )
        msg = {
            "message_id": f"EVM-{uuid.uuid4().hex[:8]}",
            "plan_id": plan_id,
            "language": language,
            "channel": channel,
            "body": f"[{language.upper()}] Advisory for plan {plan_id}: Follow official civil instructions and unblocked assembly routes.",
            "delivery_status": delivery_status,
            "operator_id": operator_id,
            "timestamp_utc": _utc_now_iso(),
        }
        self._messages.append(msg)
        return msg

    def get_overview_and_analytics(self) -> dict[str, Any]:
        return {
            "zones_count": len(self._zones),
            "shelters_count": len(self._shelters),
            "plans_count": len(self._plans),
            "scenarios_count": len(self._scenarios),
            "messages_count": len(self._messages),
        }

    def list_plans(self) -> list[dict[str, Any]]:
        return list(self._plans.values())

    def list_messages(self) -> list[dict[str, Any]]:
        return list(self._messages)

    def run_nilgiris_evacuation_demo(self) -> dict[str, Any]:
        reg = self.manager.register_detection(
            latitude=11.410,
            longitude=76.696,
            detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
            observation_confidence=0.84,
            fire_probability=0.85,
            is_synthetic=True,
            notes="Module 29 Nilgiris Evacuation Demo",
        )
        inc_id = reg["incident"]["incident_id"]
        prot = Module20ProtectionEngine(self.manager).get_protection_summary(inc_id)
        zone = self.create_zone(
            name="Nilgiris Demo Evacuation Zone",
            polygon=[[11.39, 76.68], [11.39, 76.72], [11.43, 76.72], [11.43, 76.68]],
            incident_id=inc_id,
            status=EvacuationZoneStatus.PREPARATION,
            operator_id="demo_officer",
        )
        route = self.assess_routes(origin_lat=11.410, origin_lon=76.696, shelter_id="SHL-OOTY-RACE", incident_id=inc_id)
        sim = self.simulate_evacuation_scenario(zone_id=zone["zone_id"], estimated_demand_people=900)
        plan = self.create_plan(zone_id=zone["zone_id"], incident_id=inc_id, created_by="demo_officer")
        self.review_plan(plan["plan_id"], action="submit", operator_id="demo_officer")
        approved = self.review_plan(plan["plan_id"], action="approve", operator_id="demo_commander", rationale="Demo sign-off")
        return {
            "classification": "SIMULATION / DEMONSTRATION ONLY",
            "incident_id": inc_id,
            "exposed_population_estimate": prot["estimated_total_exposed_population"],
            "zone": zone,
            "route_assessment": route,
            "simulation": sim,
            "approved_plan": approved,
        }
