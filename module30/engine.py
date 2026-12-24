"""Module 30 — Unified Resource Registry, Explainable Allocation, Assignments & Tasks."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from core.operational_store import OperationalStateStore
from emergency_response import (
    DEFAULT_EQUIPMENT_INVENTORY,
    NILGIRIS_WATER_SOURCES,
    DetectionSourceType,
    EmergencyResponseManager,
    get_emergency_response_manager,
)
from firms.geography import haversine_km
from module16 import DataProvenance

from .models import LocationProvenance, ResourceStatus, TaskStatus


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ResourceDeploymentEngine:
    """Centralized resource registry, allocation intelligence, assignments & task coordination."""

    def __init__(self, manager: EmergencyResponseManager | None = None, *, store: OperationalStateStore | None = None) -> None:
        self._store = store
        self.manager = manager or get_emergency_response_manager()
        self._resources: dict[str, dict[str, Any]] = {}
        self._assignments: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, dict[str, Any]] = {}
        self._audit_log: list[dict[str, Any]] = []
        self._seed_from_existing()
        self._load_from_store()

    def _load_from_store(self) -> None:
        if self._store is None:
            return
        snap = self._store.load_namespace("module30")
        if snap:
            if snap.get("resources"):
                self._resources.update(dict(snap["resources"]))
            self._assignments = dict(snap.get("assignments") or {})
            self._tasks = dict(snap.get("tasks") or {})
            self._audit_log = list(snap.get("audit_log") or [])

    def _persist_to_store(self) -> None:
        if self._store is None:
            return
        self._store.save_namespace(
            "module30",
            {
                "resources": self._resources,
                "assignments": self._assignments,
                "tasks": self._tasks,
                "audit_log": self._audit_log,
            },
        )

    def _log(self, action: str, actor: str, resource_id: str, detail: str = "") -> None:
        self._audit_log.append(
            {
                "audit_id": f"M30-{len(self._audit_log) + 1:05d}",
                "timestamp_utc": _utc_now_iso(),
                "action": action,
                "actor": actor,
                "resource_id": resource_id,
                "detail": detail,
            }
        )
        self._persist_to_store()

    def _seed_from_existing(self) -> None:
        now = _utc_now_iso()
        # 1. Seed Member 4 simulated fleet via EmergencyResponseManager
        for ag in self.manager._agents:
            lat = float(ag.position.latitude)
            lon = float(ag.position.longitude)
            cap = float(ag.water_capacity) if ag.water_capacity > 0 else None
            avail_str = str(getattr(ag.availability, "value", ag.availability))
            type_str = str(getattr(ag.agent_type, "value", ag.agent_type))
            avail_ok = avail_str == "available"
            self._resources[ag.agent_id] = {
                "resource_id": ag.agent_id,
                "name": ag.name,
                "category": "fire_vehicle",
                "resource_type": type_str,
                "status": ResourceStatus.AVAILABLE.value if avail_ok else ResourceStatus.UNAVAILABLE.value,
                "latitude": lat,
                "longitude": lon,
                "location_provenance": LocationProvenance.SIMULATED_LOCATION.value,
                "organization": "THE_FIRELINE_MEMBER4 (Simulated)",
                "quantity": 1,
                "capacity": cap,
                "water_capacity_known": cap is not None,
                "assigned_incident_id": None,
                "data_provenance": DataProvenance.SIMULATED.value,
                "updated_at_utc": now,
                "history": [{"timestamp_utc": now, "status": ResourceStatus.AVAILABLE.value, "note": "Seeded from Member 4 fleet"}],
            }

        # 2. Seed Nilgiris water sources
        for ws in NILGIRIS_WATER_SOURCES:
            cap = ws.get("capacity_liters")
            self._resources[ws["source_id"]] = {
                "resource_id": ws["source_id"],
                "name": ws["name"],
                "category": "water_source",
                "resource_type": "hydrant_or_reservoir",
                "status": ResourceStatus.AVAILABLE.value,
                "latitude": ws["latitude"],
                "longitude": ws["longitude"],
                "location_provenance": LocationProvenance.STATIC_REGISTERED_LOCATION.value,
                "organization": "Nilgiris Reference Water Catalog",
                "quantity": 1,
                "capacity": cap,
                "water_capacity_known": cap is not None,
                "assigned_incident_id": None,
                "data_provenance": DataProvenance.CACHED.value,
                "updated_at_utc": now,
                "history": [{"timestamp_utc": now, "status": ResourceStatus.AVAILABLE.value, "note": "Seeded from water catalog"}],
            }

        # 3. Seed equipment inventory
        for eq_name, spec in DEFAULT_EQUIPMENT_INVENTORY.items():
            rid = f"EQ-{eq_name.upper()}"
            self._resources[rid] = {
                "resource_id": rid,
                "name": eq_name.replace("_", " ").title(),
                "category": "equipment",
                "resource_type": eq_name,
                "status": ResourceStatus.AVAILABLE.value,
                "latitude": None,
                "longitude": None,
                "location_provenance": LocationProvenance.LOCATION_UNAVAILABLE.value,
                "organization": "Central Depot (Simulated)",
                "quantity": int(spec["total"]),
                "capacity": None,
                "water_capacity_known": False,
                "assigned_incident_id": None,
                "data_provenance": DataProvenance.SIMULATED.value,
                "updated_at_utc": now,
                "history": [{"timestamp_utc": now, "status": ResourceStatus.AVAILABLE.value, "note": "Seeded from equipment inventory"}],
            }

    # --- Registry CRUD ---
    def register_resource(
        self,
        *,
        resource_id: str,
        name: str,
        category: str,
        resource_type: str,
        quantity: int = 1,
        capacity: float | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        location_provenance: LocationProvenance | str = LocationProvenance.STATIC_REGISTERED_LOCATION,
        data_provenance: DataProvenance | str = DataProvenance.SIMULATED,
        actor: str = "operator",
    ) -> dict[str, Any]:
        rid = resource_id.strip()
        if rid in self._resources:
            raise ValueError(f"Duplicate resource_id: {rid}")
        loc_prov = LocationProvenance(location_provenance) if (latitude is not None and longitude is not None) else LocationProvenance.LOCATION_UNAVAILABLE
        now = _utc_now_iso()
        rec = {
            "resource_id": rid,
            "name": name,
            "category": category,
            "resource_type": resource_type,
            "status": ResourceStatus.AVAILABLE.value,
            "latitude": latitude,
            "longitude": longitude,
            "location_provenance": loc_prov.value,
            "organization": "Registered Operator Asset",
            "quantity": int(quantity),
            "capacity": capacity,
            "water_capacity_known": capacity is not None,
            "assigned_incident_id": None,
            "data_provenance": DataProvenance(data_provenance).value,
            "updated_at_utc": now,
            "history": [{"timestamp_utc": now, "status": ResourceStatus.AVAILABLE.value, "note": "Registered"}],
        }
        self._resources[rid] = rec
        self._log("RESOURCE_REGISTERED", actor, rid, f"category={category}")
        return rec

    def get_resource(self, resource_id: str) -> dict[str, Any]:
        r = self._resources.get(resource_id)
        if r is None:
            raise KeyError(f"Unknown resource: {resource_id}")
        return r

    def search_resources(self, *, category: str | None = None, status: str | None = None, query: str | None = None) -> list[dict[str, Any]]:
        rows = list(self._resources.values())
        if category:
            rows = [r for r in rows if r["category"] == category]
        if status:
            rows = [r for r in rows if r["status"] == status]
        if query:
            q = query.lower()
            rows = [r for r in rows if q in r["name"].lower() or q in r["resource_id"].lower()]
        return rows

    # --- Explainable Recommendations ---
    def recommend_for_incident(self, incident_id: str, *, category: str = "fire_vehicle") -> dict[str, Any]:
        inc = self.manager.get_incident(incident_id)
        ranked: list[dict[str, Any]] = []
        excluded: list[dict[str, Any]] = []

        for r in self._resources.values():
            if r["category"] != category:
                continue
            if r["status"] != ResourceStatus.AVAILABLE.value or r["assigned_incident_id"] is not None:
                excluded.append({"resource_id": r["resource_id"], "reason": f"Status={r['status']}, assigned={r['assigned_incident_id']}"})
                continue
            if r["latitude"] is None or r["longitude"] is None:
                excluded.append({"resource_id": r["resource_id"], "reason": "LOCATION_UNAVAILABLE"})
                continue
            dist_km = round(haversine_km(inc["latitude"], inc["longitude"], r["latitude"], r["longitude"]), 2)
            score = round(max(0.0, 100.0 - dist_km * 3.0 + (15.0 if r["water_capacity_known"] else 0.0)), 2)
            ranked.append(
                {
                    "resource_id": r["resource_id"],
                    "name": r["name"],
                    "distance_km": dist_km,
                    "location_provenance": r["location_provenance"],
                    "water_capacity_known": r["water_capacity_known"],
                    "score": score,
                    "explanation": f"Available {r['resource_type']} at ~{dist_km} km ({r['location_provenance']}).",
                }
            )
        ranked.sort(key=lambda x: x["score"], reverse=True)
        return {
            "incident_id": incident_id,
            "is_recommendation_only": True,
            "requires_human_authorization": True,
            "recommendations": ranked,
            "excluded": excluded,
            "assumptions": ["Ranking uses straight-line Haversine distance; live road traffic is not connected."],
        }

    # --- Assignments & Human Authorization ---
    def create_assignment(self, *, incident_id: str, resource_id: str, task_desc: str, operator_id: str) -> dict[str, Any]:
        self.manager.get_incident(incident_id)
        r = self.get_resource(resource_id)
        if r["status"] != ResourceStatus.AVAILABLE.value or r["assigned_incident_id"] is not None:
            raise ValueError(f"Resource {resource_id} is unavailable or already assigned.")
        aid = f"ASN-{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        asn = {
            "assignment_id": aid,
            "incident_id": incident_id,
            "resource_id": resource_id,
            "task": task_desc,
            "status": "PROPOSED_PENDING_APPROVAL",
            "approved_by": None,
            "created_by": operator_id,
            "created_at_utc": now,
            "updated_at_utc": now,
        }
        r["status"] = ResourceStatus.ASSIGNED.value
        r["assigned_incident_id"] = incident_id
        r["history"].append({"timestamp_utc": now, "status": ResourceStatus.ASSIGNED.value, "note": f"Proposed for {incident_id}"})
        self._assignments[aid] = asn
        self._log("ASSIGNMENT_PROPOSED", operator_id, resource_id, f"assignment={aid}, incident={incident_id}")
        return asn

    def approve_assignment(self, assignment_id: str, *, operator_id: str) -> dict[str, Any]:
        asn = self._assignments.get(assignment_id)
        if asn is None:
            raise KeyError(f"Unknown assignment: {assignment_id}")
        if not operator_id.strip():
            raise ValueError("operator_id is required for approval.")
        asn["status"] = "APPROVED_SIMULATED"
        asn["approved_by"] = operator_id
        asn["updated_at_utc"] = _utc_now_iso()
        self._log("ASSIGNMENT_APPROVED", operator_id, asn["resource_id"], f"assignment={assignment_id}")
        return asn

    # --- Emergency Tasks ---
    def create_task(self, *, incident_id: str, description: str, priority: str = "HIGH", operator_id: str = "officer") -> dict[str, Any]:
        self.manager.get_incident(incident_id)
        tid = f"TSK-{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        task = {
            "task_id": tid,
            "incident_id": incident_id,
            "description": description,
            "priority": priority,
            "status": TaskStatus.PENDING_APPROVAL.value,
            "created_by": operator_id,
            "created_at_utc": now,
            "updated_at_utc": now,
            "history": [{"timestamp_utc": now, "actor": operator_id, "status": TaskStatus.PENDING_APPROVAL.value}],
        }
        self._tasks[tid] = task
        self._log("TASK_CREATED", operator_id, tid, description)
        return task

    def transition_task(self, task_id: str, *, status: TaskStatus | str, operator_id: str, evidence: str = "") -> dict[str, Any]:
        task = self._tasks.get(task_id)
        if task is None:
            raise KeyError(f"Unknown task: {task_id}")
        st = TaskStatus(status)
        if st == TaskStatus.COMPLETED and not evidence.strip():
            raise ValueError("Completion evidence is required to mark a task COMPLETED.")
        now = _utc_now_iso()
        task["status"] = st.value
        task["updated_at_utc"] = now
        task["history"].append({"timestamp_utc": now, "actor": operator_id, "status": st.value, "evidence": evidence})
        self._log("TASK_TRANSITION", operator_id, task_id, f"status={st.value}")
        return task

    def list_tasks(self) -> list[dict[str, Any]]:
        return list(self._tasks.values())

    def list_assignments(self) -> list[dict[str, Any]]:
        return list(self._assignments.values())

    def get_analytics(self) -> dict[str, Any]:
        all_r = list(self._resources.values())
        avail = sum(1 for r in all_r if r["status"] == ResourceStatus.AVAILABLE.value)
        known_cap = sum(1 for r in all_r if r["capacity"] is not None)
        unknown_cap = sum(1 for r in all_r if r["capacity"] is None)
        return {
            "total_resources": len(all_r),
            "available_resources": avail,
            "assigned_or_deployed": len(all_r) - avail,
            "known_capacity_resources": known_cap,
            "unknown_capacity_resources": unknown_cap,
            "active_assignments": len(self._assignments),
            "total_tasks": len(self._tasks),
            "audit_events": len(self._audit_log),
        }

    def simulate_deployment_scenario(self, *, competing_incidents: int = 2) -> dict[str, Any]:
        avail_vehicles = [
            r for r in self._resources.values() if r["category"] == "fire_vehicle" and r["status"] == ResourceStatus.AVAILABLE.value
        ]
        demand = competing_incidents * 3
        shortage = max(0, demand - len(avail_vehicles))
        return {
            "classification": "SIMULATION / DEMONSTRATION ONLY",
            "competing_incidents": competing_incidents,
            "estimated_vehicle_demand": demand,
            "available_simulated_vehicles": len(avail_vehicles),
            "projected_shortage": shortage,
            "data_provenance": DataProvenance.SIMULATED.value,
        }

    def run_nilgiris_resource_demo(self) -> dict[str, Any]:
        reg = self.manager.register_detection(
            latitude=11.412,
            longitude=76.698,
            detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
            observation_confidence=0.85,
            fire_probability=0.86,
            is_synthetic=True,
            notes="Module 30 Nilgiris Resource Demo",
        )
        inc_id = reg["incident"]["incident_id"]
        recs = self.recommend_for_incident(inc_id)
        if not recs["recommendations"]:
            return {"classification": "SIMULATION / DEMONSTRATION ONLY", "incident_id": inc_id, "note": "No unassigned vehicles remain."}
        top_rid = recs["recommendations"][0]["resource_id"]
        asn = self.create_assignment(incident_id=inc_id, resource_id=top_rid, task_desc="Initial containment staging", operator_id="demo_officer")
        approved = self.approve_assignment(asn["assignment_id"], operator_id="demo_commander")
        tsk = self.create_task(incident_id=inc_id, description="Verify Ooty hydrant drafting pressure", operator_id="demo_officer")
        done_tsk = self.transition_task(tsk["task_id"], status=TaskStatus.COMPLETED, operator_id="demo_officer", evidence="Demo hydrant check logged")
        sim = self.simulate_deployment_scenario(competing_incidents=2)
        return {
            "classification": "SIMULATION / DEMONSTRATION ONLY",
            "incident_id": inc_id,
            "top_recommendation": recs["recommendations"][0],
            "approved_assignment": approved,
            "completed_task": done_tsk,
            "deployment_simulation": sim,
            "analytics": self.get_analytics(),
        }
