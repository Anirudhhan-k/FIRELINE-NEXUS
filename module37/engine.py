"""Module 37 — Multi-Agency Collaboration & Emergency Communication Engine."""

from __future__ import annotations

import csv
import io
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from core.operational_store import OperationalStateStore
from module16.models import DataProvenance
from module30 import ResourceDeploymentEngine, get_module30_engine
from module31 import CommandControlEngine, CommandRole, get_module31_engine
from module32 import FieldIntelligenceEngine, get_module32_engine
from module36 import InfrastructureProtectionEngine, get_module36_engine

AGENCY_TYPES = {
    "FOREST_DEPARTMENT",
    "FIRE_RESCUE",
    "POLICE",
    "DISTRICT_ADMINISTRATION",
    "DISASTER_MANAGEMENT",
    "HEALTHCARE_SERVICES",
    "EMERGENCY_RESPONSE",
    "SUPPORTING_ORG",
}

CHANNEL_TYPES = {"IN_APP_BOARD", "SMS", "EMAIL", "RADIO"}
TASK_STATUSES = {"OPEN", "IN_PROGRESS", "COMPLETED", "ESCALATED"}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class MultiAgencyEngine:
    """Thread-safe multi-agency registry, workspace, comms, tasks, SITREP & audit engine."""

    def __init__(
        self,
        *,
        c2_engine: CommandControlEngine | None = None,
        res_engine: ResourceDeploymentEngine | None = None,
        field_engine: FieldIntelligenceEngine | None = None,
        infra_engine: InfrastructureProtectionEngine | None = None,
        store: OperationalStateStore | None = None,
    ) -> None:
        self._store = store
        self.c2 = c2_engine or get_module31_engine()
        self.res = res_engine or get_module30_engine()
        self.field = field_engine or get_module32_engine()
        self.infra = infra_engine or get_module36_engine()

        self._lock = threading.RLock()
        self._agencies: dict[str, dict[str, Any]] = {}
        self._incident_agencies: dict[str, set[str]] = {}
        self._incident_notes: dict[str, list[dict[str, Any]]] = {}
        self._messages: dict[str, dict[str, Any]] = {}
        self._tasks: dict[str, dict[str, Any]] = {}
        self._resource_requests: list[dict[str, Any]] = []
        self._sitreps: list[dict[str, Any]] = []
        self._audit_log: list[dict[str, Any]] = []
        self._load_from_store()

    def _load_from_store(self) -> None:
        if self._store is None:
            return
        snap = self._store.load_namespace("module37")
        if snap:
            self._agencies = dict(snap.get("agencies") or {})
            self._incident_agencies = {k: set(v) for k, v in (snap.get("incident_agencies") or {}).items()}
            self._incident_notes = dict(snap.get("incident_notes") or {})
            self._messages = dict(snap.get("messages") or {})
            self._tasks = dict(snap.get("tasks") or {})
            self._resource_requests = list(snap.get("resource_requests") or [])
            self._sitreps = list(snap.get("sitreps") or [])
            self._audit_log = list(snap.get("audit_log") or [])

    def _persist_to_store(self) -> None:
        if self._store is None:
            return
        self._store.save_namespace(
            "module37",
            {
                "agencies": self._agencies,
                "incident_agencies": {k: sorted(v) for k, v in self._incident_agencies.items()},
                "incident_notes": self._incident_notes,
                "messages": self._messages,
                "tasks": self._tasks,
                "resource_requests": self._resource_requests,
                "sitreps": self._sitreps,
                "audit_log": self._audit_log,
            },
        )

    def _audit(self, action: str, actor: str, resource: str, detail: str = "") -> None:
        self._audit_log.append(
            {
                "audit_id": f"M37A-{len(self._audit_log) + 1:05d}",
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
            raise PermissionError(f"Role '{r.value}' is read-only and cannot perform this action.")
        return r

    # --- Agency Registry ---
    def register_agency(
        self,
        *,
        name: str,
        agency_type: str,
        representative: str,
        contact_info: str = "internal-board",
        responsibilities: list[str] | None = None,
        is_demo: bool = False,
        operator_id: str = "admin_01",
        role: CommandRole | str = CommandRole.SYSTEM_ADMIN,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_write_perm(role, operator_id, name)
            atype = agency_type.upper()
            if atype not in AGENCY_TYPES:
                raise ValueError(f"Unsupported agency_type '{agency_type}'.")
            if not name.strip():
                raise ValueError("Agency name is required.")

            aid = f"AGY-{uuid.uuid4().hex[:8].upper()}"
            rec = {
                "agency_id": aid,
                "name": name.strip(),
                "agency_type": atype,
                "representative": representative.strip(),
                "contact_info": contact_info,
                "responsibilities": list(responsibilities or []),
                "status": "ACTIVE",
                "is_demo": bool(is_demo),
                "data_provenance": DataProvenance.SIMULATED.value if is_demo else DataProvenance.CACHED.value,
                "registered_at_utc": _utc_now_iso(),
            }
            self._agencies[aid] = rec
            self._audit("AGENCY_REGISTERED", operator_id, aid, f"type={atype}, demo={is_demo}")
            return rec

    def load_demo_agencies(self) -> list[dict[str, Any]]:
        """Seed fictional demonstration agencies; never represents official agency connection."""
        samples = [
            ("Demo Nilgiris Forest Division", "FOREST_DEPARTMENT", "DFO Demo Officer", ["Wildfire containment", "Forest perimeter"]),
            ("Demo Nilgiris Fire & Rescue", "FIRE_RESCUE", "Station Demo Chief", ["Structural & brush suppression"]),
            ("Demo District Disaster Authority", "DISASTER_MANAGEMENT", "DDMA Demo Coordinator", ["Evacuation & shelter coordination"]),
        ]
        created = []
        existing_names = {a["name"] for a in self._agencies.values()}
        for nm, tp, rep, resp in samples:
            if nm not in existing_names:
                created.append(self.register_agency(name=nm, agency_type=tp, representative=rep, responsibilities=resp, is_demo=True))
        return created or list(self._agencies.values())

    def list_agencies(self, *, role: CommandRole | str = CommandRole.ANALYST) -> list[dict[str, Any]]:
        r = CommandRole(role)
        hide_contact = r == CommandRole.READ_ONLY_OBSERVER
        out = []
        for a in self._agencies.values():
            c = dict(a)
            if hide_contact:
                c["contact_info"] = "REDACTED"
            out.append(c)
        return out

    # --- Incident Workspace ---
    def assign_agency_to_incident(
        self,
        *,
        incident_id: str,
        agency_id: str,
        operator_id: str = "cmd_01",
        role: CommandRole | str = CommandRole.INCIDENT_COMMANDER,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_write_perm(role, operator_id, incident_id)
            if incident_id not in self.c2._incidents:
                raise KeyError(f"Command incident '{incident_id}' not found.")
            if agency_id not in self._agencies:
                raise KeyError(f"Agency '{agency_id}' not found.")
            self._incident_agencies.setdefault(incident_id, set()).add(agency_id)
            self.c2.record_event(
                source_module="M37_AGENCY",
                event_type="AGENCY_ASSIGNED",
                summary=f"Agency {self._agencies[agency_id]['name']} assigned to {incident_id}",
                incident_id=incident_id,
            )
            self._audit("AGENCY_ASSIGNED", operator_id, incident_id, agency_id)
            return {"incident_id": incident_id, "assigned_agency_ids": sorted(self._incident_agencies[incident_id])}

    def add_workspace_note(
        self,
        *,
        incident_id: str,
        agency_id: str,
        note: str,
        operator_id: str = "ops_01",
        role: CommandRole | str = CommandRole.OPERATIONS_COORDINATOR,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_write_perm(role, operator_id, incident_id)
            if incident_id not in self.c2._incidents:
                raise KeyError(f"Command incident '{incident_id}' not found.")
            entry = {
                "note_id": f"NOTE-{uuid.uuid4().hex[:8].upper()}",
                "incident_id": incident_id,
                "agency_id": agency_id,
                "note": note.strip(),
                "author": operator_id,
                "timestamp_utc": _utc_now_iso(),
            }
            self._incident_notes.setdefault(incident_id, []).append(entry)
            self._audit("WORKSPACE_NOTE_ADDED", operator_id, incident_id, entry["note_id"])
            return entry

    # --- Emergency Communication Center ---
    def send_message(
        self,
        *,
        incident_id: str,
        sender_agency_id: str,
        message: str,
        priority: str = "NORMAL",
        channel: str = "IN_APP_BOARD",
        operator_id: str = "ops_01",
        role: CommandRole | str = CommandRole.OPERATIONS_COORDINATOR,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_write_perm(role, operator_id, incident_id)
            if incident_id not in self.c2._incidents:
                raise KeyError(f"Command incident '{incident_id}' not found.")
            ch = channel.upper()
            if ch not in CHANNEL_TYPES:
                raise ValueError(f"Unsupported channel '{channel}'.")
            if not message.strip():
                raise ValueError("Message cannot be empty.")

            # Never claim external SMS/Email/Radio delivery without an operational provider
            delivery_status = "INTERNAL_BOARD_DELIVERED" if ch == "IN_APP_BOARD" else "EXTERNAL_PROVIDER_UNAVAILABLE"
            mid = f"MSG-{uuid.uuid4().hex[:8].upper()}"
            msg = {
                "message_id": mid,
                "incident_id": incident_id,
                "sender_agency_id": sender_agency_id,
                "message": message.strip(),
                "priority": priority.upper(),
                "channel": ch,
                "delivery_status": delivery_status,
                "acknowledgments": [],
                "sent_by": operator_id,
                "sent_at_utc": _utc_now_iso(),
            }
            self._messages[mid] = msg
            self.c2.record_event(
                source_module="M37_COMMS",
                event_type="MULTI_AGENCY_MESSAGE",
                summary=f"[{priority.upper()}/{ch}] {mid} ({delivery_status})",
                incident_id=incident_id,
            )
            self._audit("MESSAGE_SENT", operator_id, mid, f"channel={ch}, status={delivery_status}")
            return msg

    def acknowledge_message(
        self,
        message_id: str,
        *,
        agency_id: str,
        operator_id: str = "rep_01",
        role: CommandRole | str = CommandRole.FIELD_TEAM_LEADER,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_write_perm(role, operator_id, message_id)
            if message_id not in self._messages:
                raise KeyError(f"Message '{message_id}' not found.")
            msg = self._messages[message_id]
            ack = {"agency_id": agency_id, "operator_id": operator_id, "acknowledged_at_utc": _utc_now_iso()}
            msg["acknowledgments"].append(ack)
            self._audit("MESSAGE_ACKNOWLEDGED", operator_id, message_id, agency_id)
            return msg

    def list_messages(self, *, incident_id: str | None = None) -> list[dict[str, Any]]:
        rows = list(self._messages.values())
        if incident_id:
            rows = [m for m in rows if m["incident_id"] == incident_id]
        return rows

    # --- Task Management & Resource Coordination ---
    def create_task(
        self,
        *,
        incident_id: str,
        agency_id: str,
        title: str,
        priority: str = "HIGH",
        due_at_utc: str | None = None,
        depends_on_task_id: str | None = None,
        operator_id: str = "cmd_01",
        role: CommandRole | str = CommandRole.INCIDENT_COMMANDER,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_write_perm(role, operator_id, incident_id)
            if incident_id not in self.c2._incidents:
                raise KeyError(f"Command incident '{incident_id}' not found.")
            tid = f"TSK37-{uuid.uuid4().hex[:8].upper()}"
            task = {
                "task_id": tid,
                "incident_id": incident_id,
                "agency_id": agency_id,
                "title": title.strip(),
                "priority": priority.upper(),
                "status": "OPEN",
                "due_at_utc": due_at_utc,
                "depends_on_task_id": depends_on_task_id,
                "auto_dispatched": False,
                "history": [{"timestamp_utc": _utc_now_iso(), "status": "OPEN", "actor": operator_id, "note": "Created"}],
                "created_at_utc": _utc_now_iso(),
            }
            self._tasks[tid] = task
            self.c2.record_event(
                source_module="M37_TASKS",
                event_type="AGENCY_TASK_CREATED",
                summary=f"Task {tid} ({title}) -> {agency_id}",
                incident_id=incident_id,
            )
            self._audit("TASK_CREATED", operator_id, tid, f"agency={agency_id}")
            return task

    def update_task_status(
        self,
        task_id: str,
        *,
        status: str,
        note: str = "",
        operator_id: str = "rep_01",
        role: CommandRole | str = CommandRole.FIELD_TEAM_LEADER,
    ) -> dict[str, Any]:
        with self._lock:
            self._require_write_perm(role, operator_id, task_id)
            if task_id not in self._tasks:
                raise KeyError(f"Task '{task_id}' not found.")
            st = status.upper()
            if st not in TASK_STATUSES:
                raise ValueError(f"Unsupported task status '{status}'.")
            t = self._tasks[task_id]
            t["status"] = st
            t["history"].append({"timestamp_utc": _utc_now_iso(), "status": st, "actor": operator_id, "note": note})
            self._audit("TASK_UPDATED", operator_id, task_id, f"status={st}")
            return t

    def list_tasks(self, *, incident_id: str | None = None) -> list[dict[str, Any]]:
        rows = list(self._tasks.values())
        if incident_id:
            rows = [t for t in rows if t["incident_id"] == incident_id]
        return rows

    def get_resource_coordination(self) -> dict[str, Any]:
        an = self.res.get_analytics()
        return {
            "available_resources": an["available_resources"],
            "total_resources": an["total_resources"],
            "active_assignments": len(self.res.list_assignments()),
            "resource_requests": list(self._resource_requests),
            "note": "Distinguishes available, requested, planned, and deployed resources; no automatic real-world dispatch.",
        }

    # --- Situation Reporting (SITREP) ---
    def generate_sitrep(self, incident_id: str) -> dict[str, Any]:
        if incident_id not in self.c2._incidents:
            raise KeyError(f"Command incident '{incident_id}' not found.")
        inc = self.c2._incidents[incident_id]
        verified_obs = [o for o in self.field.list_observations(incident_id=incident_id) if o["status"] == "VERIFIED"]
        exp = self.infra.analyze_exposure(fire_lat=inc["latitude"], fire_lon=inc["longitude"], radius_km=5.0)
        tasks = self.list_tasks(incident_id=incident_id)
        msgs = self.list_messages(incident_id=incident_id)
        sitrep = {
            "sitrep_id": f"SITREP-{len(self._sitreps) + 1:04d}",
            "generated_at_utc": _utc_now_iso(),
            "incident_id": incident_id,
            "incident_status": inc["status"],
            "incident_provenance": inc["data_provenance"],
            "verified_facts": {
                "verified_field_observations": len(verified_obs),
                "participating_agencies": len(self._incident_agencies.get(incident_id, set())),
                "messages_logged": len(msgs),
                "tasks_completed": sum(1 for t in tasks if t["status"] == "COMPLETED"),
                "tasks_pending": sum(1 for t in tasks if t["status"] != "COMPLETED"),
            },
            "estimated_and_simulated": {
                "infrastructure_exposed_within_5km": exp["exposed_count"],
                "exposure_source": exp["exposure_source"],
            },
            "resource_summary": self.get_resource_coordination(),
        }
        self._sitreps.append(sitrep)
        self.c2.record_event(
            source_module="M37_SITREP",
            event_type="SITREP_GENERATED",
            summary=f"{sitrep['sitrep_id']} generated for {incident_id}",
            incident_id=incident_id,
        )
        return sitrep

    def export_sitrep_csv(self, sitrep: dict[str, Any]) -> str:
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["section", "metric", "value"])
        writer.writerow(["header", "sitrep_id", sitrep["sitrep_id"]])
        writer.writerow(["header", "incident_id", sitrep["incident_id"]])
        writer.writerow(["header", "incident_status", sitrep["incident_status"]])
        for k, v in sitrep["verified_facts"].items():
            writer.writerow(["verified_facts", k, v])
        for k, v in sitrep["estimated_and_simulated"].items():
            writer.writerow(["estimated_and_simulated", k, v])
        return buf.getvalue()

    def list_audit_log(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return list(self._audit_log[-limit:])
