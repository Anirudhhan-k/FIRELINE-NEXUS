"""Module 31 — Command & Control Intelligence: Incident Command, Decisions, Timeline & Field Ops."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from core.operational_store import OperationalStateStore
from emergency_response import DetectionSourceType, EmergencyResponseManager, get_emergency_response_manager
from module16 import DataProvenance
from module28 import EarlyWarningEngine, get_module28_engine
from module29 import EvacuationIntelligenceEngine, get_module29_engine
from module30 import ResourceDeploymentEngine, get_module30_engine

from .models import COMMAND_ROLE_PERMISSIONS, CommandIncidentStatus, CommandRole, DecisionStatus


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CommandControlEngine:
    """Unified Command & Control consolidating Modules 1-30 with server-side RBAC."""

    def __init__(
        self,
        *,
        er_manager: EmergencyResponseManager | None = None,
        ew_engine: EarlyWarningEngine | None = None,
        evac_engine: EvacuationIntelligenceEngine | None = None,
        res_engine: ResourceDeploymentEngine | None = None,
        store: OperationalStateStore | None = None,
    ) -> None:
        self._store = store
        self.er_manager = er_manager or get_emergency_response_manager()
        self.ew_engine = ew_engine or get_module28_engine()
        self.evac_engine = evac_engine or get_module29_engine()
        self.res_engine = res_engine or get_module30_engine()

        self._incidents: dict[str, dict[str, Any]] = {}
        self._decisions: dict[str, dict[str, Any]] = {}
        self._timeline: list[dict[str, Any]] = []
        self._field_reports: list[dict[str, Any]] = []
        self._communications: list[dict[str, Any]] = []
        self._audit_log: list[dict[str, Any]] = []
        self._load_from_store()

    def _load_from_store(self) -> None:
        if self._store is None:
            return
        snap = self._store.load_namespace("module31")
        if snap:
            self._incidents = dict(snap.get("incidents") or {})
            self._decisions = dict(snap.get("decisions") or {})
            self._timeline = list(snap.get("timeline") or [])
            self._field_reports = list(snap.get("field_reports") or [])
            self._communications = list(snap.get("communications") or [])
            self._audit_log = list(snap.get("audit_log") or [])

    def _persist_to_store(self) -> None:
        if self._store is None:
            return
        self._store.save_namespace(
            "module31",
            {
                "incidents": self._incidents,
                "decisions": self._decisions,
                "timeline": self._timeline,
                "field_reports": self._field_reports,
                "communications": self._communications,
                "audit_log": self._audit_log,
            },
        )

    def _require_perm(self, role: CommandRole | str, permission: str, actor: str, resource: str) -> CommandRole:
        r = CommandRole(role)
        if permission not in COMMAND_ROLE_PERMISSIONS.get(r, set()):
            self._audit("PERMISSION_DENIED", actor, resource, f"role={r.value}, perm={permission}")
            raise PermissionError(f"Role '{r.value}' lacks permission '{permission}'.")
        return r

    def _audit(self, action: str, actor: str, resource: str, detail: str = "") -> None:
        self._audit_log.append(
            {
                "audit_id": f"C2A-{len(self._audit_log) + 1:05d}",
                "timestamp_utc": _utc_now_iso(),
                "action": action,
                "actor": actor,
                "resource": resource,
                "detail": detail,
            }
        )
        self._persist_to_store()

    def record_event(
        self,
        *,
        source_module: str,
        event_type: str,
        summary: str,
        incident_id: str | None = None,
        event_timestamp_utc: str | None = None,
    ) -> dict[str, Any]:
        now = _utc_now_iso()
        ev = {
            "event_id": f"EVT-{len(self._timeline) + 1:05d}",
            "source_module": source_module,
            "event_type": event_type,
            "incident_id": incident_id,
            "summary": summary,
            "event_timestamp_utc": event_timestamp_utc or now,
            "available_timestamp_utc": now,
        }
        self._timeline.append(ev)
        return ev

    # --- Incident Command ---
    def create_command_incident(
        self,
        *,
        latitude: float,
        longitude: float,
        title: str,
        is_synthetic: bool = True,
        operator_id: str = "system",
    ) -> dict[str, Any]:
        reg = self.er_manager.register_detection(
            latitude=latitude,
            longitude=longitude,
            detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
            observation_confidence=0.80,
            fire_probability=0.82,
            is_synthetic=is_synthetic,
            notes=title,
        )
        inc_id = reg["incident"]["incident_id"]
        now = _utc_now_iso()
        c2_inc = {
            "incident_id": inc_id,
            "title": title,
            "latitude": float(latitude),
            "longitude": float(longitude),
            "status": CommandIncidentStatus.DETECTED.value,
            "is_confirmed": False,
            "is_synthetic": bool(is_synthetic),
            "data_provenance": DataProvenance.SIMULATED.value if is_synthetic else DataProvenance.CACHED.value,
            "assigned_commander": None,
            "created_at_utc": now,
            "updated_at_utc": now,
        }
        self._incidents[inc_id] = c2_inc
        self.record_event(source_module="M31", event_type="INCIDENT_DETECTED", summary=title, incident_id=inc_id)
        self._audit("INCIDENT_CREATED", operator_id, inc_id, title)
        return c2_inc

    def transition_incident_status(
        self,
        incident_id: str,
        *,
        new_status: CommandIncidentStatus | str,
        operator_id: str,
        role: CommandRole | str,
        rationale: str = "",
    ) -> dict[str, Any]:
        inc = self._incidents.get(incident_id)
        if inc is None:
            raise KeyError(f"Unknown command incident: {incident_id}")
        st = CommandIncidentStatus(new_status)
        if st in {CommandIncidentStatus.CONFIRMED, CommandIncidentStatus.ACTIVE, CommandIncidentStatus.CLOSED}:
            self._require_perm(role, "confirm_incident", operator_id, incident_id)
            if st == CommandIncidentStatus.CONFIRMED:
                inc["is_confirmed"] = True
        inc["status"] = st.value
        inc["updated_at_utc"] = _utc_now_iso()
        self.record_event(source_module="M31", event_type="INCIDENT_STATUS_CHANGED", summary=f"{incident_id} -> {st.value}", incident_id=incident_id)
        self._audit("INCIDENT_TRANSITION", operator_id, incident_id, f"status={st.value}, rationale={rationale}")
        return inc

    def assign_command_role(
        self, incident_id: str, *, assignee: str, assigned_role: CommandRole | str, actor: str, actor_role: CommandRole | str
    ) -> dict[str, Any]:
        inc = self._incidents.get(incident_id)
        if inc is None:
            raise KeyError(f"Unknown command incident: {incident_id}")
        self._require_perm(actor_role, "assign_role", actor, incident_id)
        r = CommandRole(assigned_role)
        if r == CommandRole.INCIDENT_COMMANDER:
            inc["assigned_commander"] = assignee
        self._audit("COMMAND_ROLE_ASSIGNED", actor, incident_id, f"{assignee} -> {r.value}")
        self.record_event(source_module="M31", event_type="ROLE_ASSIGNED", summary=f"{assignee} ({r.value})", incident_id=incident_id)
        return inc

    # --- Decision Registry ---
    def create_decision(
        self,
        *,
        incident_id: str,
        category: str,
        description: str,
        rationale: str,
        author: str,
        supporting_evidence: list[str] | None = None,
    ) -> dict[str, Any]:
        if incident_id not in self._incidents:
            raise KeyError(f"Unknown command incident: {incident_id}")
        did = f"DEC-{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        dec = {
            "decision_id": did,
            "incident_id": incident_id,
            "category": category,
            "description": description,
            "rationale": rationale,
            "supporting_evidence": supporting_evidence or [],
            "author": author,
            "approver": None,
            "status": DecisionStatus.PENDING_REVIEW.value,
            "created_at_utc": now,
            "approved_at_utc": None,
            "revisions": [{"timestamp_utc": now, "actor": author, "status": DecisionStatus.PENDING_REVIEW.value}],
        }
        self._decisions[did] = dec
        self.record_event(source_module="M31", event_type="DECISION_PROPOSED", summary=description, incident_id=incident_id)
        self._audit("DECISION_CREATED", author, did, category)
        return dec

    def review_decision(
        self,
        decision_id: str,
        *,
        action: str,
        operator_id: str,
        role: CommandRole | str,
        notes: str = "",
    ) -> dict[str, Any]:
        dec = self._decisions.get(decision_id)
        if dec is None:
            raise KeyError(f"Unknown decision: {decision_id}")
        self._require_perm(role, "approve_decision", operator_id, decision_id)
        act = action.lower().strip()
        status_map = {
            "approve": DecisionStatus.APPROVED.value,
            "reject": DecisionStatus.REJECTED.value,
            "request_changes": DecisionStatus.CHANGES_REQUESTED.value,
            "cancel": DecisionStatus.CANCELLED.value,
        }
        if act not in status_map:
            raise ValueError(f"Unsupported decision action: {action}")
        now = _utc_now_iso()
        dec["status"] = status_map[act]
        if act == "approve":
            dec["approver"] = operator_id
            dec["approved_at_utc"] = now
        dec["revisions"].append({"timestamp_utc": now, "actor": operator_id, "status": dec["status"], "notes": notes})
        self.record_event(source_module="M31", event_type=f"DECISION_{act.upper()}", summary=dec["description"], incident_id=dec["incident_id"])
        self._audit(f"DECISION_{act.upper()}", operator_id, decision_id, notes)
        return dec

    # --- Field Operations & Internal Communications ---
    def submit_field_report(
        self, *, incident_id: str, team_id: str, report_text: str, operator_id: str, role: CommandRole | str
    ) -> dict[str, Any]:
        if incident_id not in self._incidents:
            raise KeyError(f"Unknown command incident: {incident_id}")
        self._require_perm(role, "field_report", operator_id, incident_id)
        now = _utc_now_iso()
        rep = {
            "report_id": f"FLD-{uuid.uuid4().hex[:8]}",
            "incident_id": incident_id,
            "team_id": team_id,
            "report_text": report_text,
            "is_verified": False,
            "submitted_by": operator_id,
            "submitted_at_utc": now,
        }
        self._field_reports.append(rep)
        self.record_event(source_module="M31_FIELD", event_type="FIELD_REPORT", summary=f"{team_id}: {report_text}", incident_id=incident_id)
        self._audit("FIELD_REPORT_SUBMITTED", operator_id, rep["report_id"], team_id)
        return rep

    def post_communication(
        self, *, incident_id: str, message: str, operator_id: str, role: CommandRole | str
    ) -> dict[str, Any]:
        if incident_id not in self._incidents:
            raise KeyError(f"Unknown command incident: {incident_id}")
        self._require_perm(role, "communicate", operator_id, incident_id)
        msg = {
            "comm_id": f"COM-{uuid.uuid4().hex[:8]}",
            "incident_id": incident_id,
            "message": message,
            "author": operator_id,
            "timestamp_utc": _utc_now_iso(),
        }
        self._communications.append(msg)
        self._audit("INTERNAL_COMM_POSTED", operator_id, msg["comm_id"], incident_id)
        return msg

    # --- Overview, Timeline & Analytics ---
    def get_command_overview(self) -> dict[str, Any]:
        all_inc = list(self._incidents.values())
        return {
            "suspected_or_detected_incidents": sum(1 for i in all_inc if not i["is_confirmed"]),
            "human_confirmed_incidents": sum(1 for i in all_inc if i["is_confirmed"]),
            "active_alerts": len(self.ew_engine.list_alerts()),
            "evacuation_plans": len(self.evac_engine.list_plans()),
            "resource_assignments": len(self.res_engine.list_assignments()),
            "pending_decisions": sum(1 for d in self._decisions.values() if d["status"] == DecisionStatus.PENDING_REVIEW.value),
            "field_reports": len(self._field_reports),
            "timeline_events": len(self._timeline),
        }

    def get_timeline(self, *, incident_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        rows = list(self._timeline)
        if incident_id:
            rows = [r for r in rows if r.get("incident_id") == incident_id]
        return rows[-limit:]

    def get_command_analytics(self) -> dict[str, Any]:
        by_status: dict[str, int] = {}
        for i in self._incidents.values():
            by_status[i["status"]] = by_status.get(i["status"], 0) + 1
        by_dec: dict[str, int] = {}
        for d in self._decisions.values():
            by_dec[d["status"]] = by_dec.get(d["status"], 0) + 1
        return {
            "incident_status_distribution": by_status,
            "decision_status_distribution": by_dec,
            "alert_analytics": self.ew_engine.get_alert_analytics(),
            "resource_analytics": self.res_engine.get_analytics(),
            "evacuation_analytics": self.evac_engine.get_overview_and_analytics(),
            "audit_event_count": len(self._audit_log),
        }

    def list_incidents(self) -> list[dict[str, Any]]:
        return list(self._incidents.values())

    def list_decisions(self) -> list[dict[str, Any]]:
        return list(self._decisions.values())

    def list_field_reports(self) -> list[dict[str, Any]]:
        return list(self._field_reports)

    def list_communications(self) -> list[dict[str, Any]]:
        return list(self._communications)

    def list_audit_log(self, limit: int = 100) -> list[dict[str, Any]]:
        return list(self._audit_log[-limit:])

    def run_nilgiris_command_demo(self) -> dict[str, Any]:
        inc = self.create_command_incident(
            latitude=11.412,
            longitude=76.698,
            title="Nilgiris C2 Demonstration Incident",
            is_synthetic=True,
            operator_id="demo_analyst",
        )
        iid = inc["incident_id"]
        self.assign_command_role(
            iid,
            assignee="cmd_nilgiris",
            assigned_role=CommandRole.INCIDENT_COMMANDER,
            actor="sys_admin",
            actor_role=CommandRole.SYSTEM_ADMIN,
        )
        self.transition_incident_status(
            iid,
            new_status=CommandIncidentStatus.CONFIRMED,
            operator_id="cmd_nilgiris",
            role=CommandRole.INCIDENT_COMMANDER,
            rationale="Demo multi-source corroboration",
        )
        dec = self.create_decision(
            incident_id=iid,
            category="CONTAINMENT_STAGING",
            description="Authorize simulated engine staging at Ooty upwind point",
            rationale="Protects Ooty settlement corridor",
            author="ops_coord",
            supporting_evidence=["M28 alert", "M30 resource ranking"],
        )
        approved = self.review_decision(
            dec["decision_id"],
            action="approve",
            operator_id="cmd_nilgiris",
            role=CommandRole.INCIDENT_COMMANDER,
            notes="Approved for simulation demo",
        )
        fld = self.submit_field_report(
            incident_id=iid,
            team_id="GC01",
            report_text="Smoke plume observed NE of Ooty ridge (simulated).",
            operator_id="leader_gc01",
            role=CommandRole.FIELD_TEAM_LEADER,
        )
        comm = self.post_communication(
            incident_id=iid,
            message="Staging point verified on map; awaiting containment check.",
            operator_id="cmd_nilgiris",
            role=CommandRole.INCIDENT_COMMANDER,
        )
        return {
            "classification": "SIMULATION / DEMONSTRATION ONLY",
            "incident": inc,
            "approved_decision": approved,
            "field_report": fld,
            "communication": comm,
            "timeline": self.get_timeline(incident_id=iid),
            "analytics": self.get_command_analytics(),
        }
