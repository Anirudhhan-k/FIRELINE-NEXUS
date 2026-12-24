"""Module 32 — Real-Time Field Intelligence & Situational Awareness Engine."""

from __future__ import annotations

import asyncio
import io
import json
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, AsyncIterator

from PIL import Image

from core.operational_store import OperationalStateStore
from firms.geography import haversine_km
from firms.storage import ObservationStore
from module16 import DataProvenance
from module28 import EarlyWarningEngine, get_module28_engine
from module30 import ResourceDeploymentEngine, get_module30_engine
from module31 import CommandControlEngine, CommandRole, get_module31_engine

from .evidence import store_evidence_file
from .models import (
    FIELD_ROLE_PERMISSIONS,
    CorrelationOutcome,
    ObservationCategory,
    ObservationStatus,
    TeamLocationStatus,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


class FieldIntelligenceEngine:
    """Centralized field observation, evidence, correlation, team SA, and real-time event engine."""

    def __init__(
        self,
        *,
        c2_engine: CommandControlEngine | None = None,
        res_engine: ResourceDeploymentEngine | None = None,
        ew_engine: EarlyWarningEngine | None = None,
        evidence_dir: Path | None = None,
        firms_db_path: Path | None = None,
        store: OperationalStateStore | None = None,
    ) -> None:
        self._store = store
        self.c2_engine = c2_engine or get_module31_engine()
        self.res_engine = res_engine or get_module30_engine()
        self.ew_engine = ew_engine or get_module28_engine()
        self.evidence_dir = evidence_dir or (PROJECT_ROOT / "data" / "field_evidence")
        self.firms_db_path = firms_db_path or (PROJECT_ROOT / "data" / "firms_observations.sqlite3")

        self._observations: dict[str, dict[str, Any]] = {}
        self._idempotency_keys: dict[str, str] = {}
        self._evidence: dict[str, dict[str, Any]] = {}
        self._evidence_hashes: dict[str, str] = {}
        self._correlations: dict[str, dict[str, Any]] = {}
        self._teams: dict[str, dict[str, Any]] = {}
        self._events: list[dict[str, Any]] = []
        self._event_ids_seen: set[str] = set()
        self._audit_log: list[dict[str, Any]] = []
        self._last_sync_utc: str = _utc_now_iso()

        self._seed_teams_from_m30()
        self._load_from_store()

    def _load_from_store(self) -> None:
        if self._store is None:
            return
        snap = self._store.load_namespace("module32")
        if snap:
            self._observations = dict(snap.get("observations") or {})
            self._idempotency_keys = dict(snap.get("idempotency_keys") or {})
            self._evidence = dict(snap.get("evidence") or {})
            self._evidence_hashes = dict(snap.get("evidence_hashes") or {})
            self._correlations = dict(snap.get("correlations") or {})
            if snap.get("teams"):
                self._teams.update(dict(snap["teams"]))
            self._events = list(snap.get("events") or [])
            self._event_ids_seen = set(snap.get("event_ids_seen") or [])
            self._audit_log = list(snap.get("audit_log") or [])
            self._last_sync_utc = str(snap.get("last_sync_utc") or self._last_sync_utc)

    def _persist_to_store(self) -> None:
        if self._store is None:
            return
        self._store.save_namespace(
            "module32",
            {
                "observations": self._observations,
                "idempotency_keys": self._idempotency_keys,
                "evidence": self._evidence,
                "evidence_hashes": self._evidence_hashes,
                "correlations": self._correlations,
                "teams": self._teams,
                "events": self._events,
                "event_ids_seen": sorted(self._event_ids_seen),
                "audit_log": self._audit_log,
                "last_sync_utc": self._last_sync_utc,
            },
        )

    def _require_perm(self, role: CommandRole | str, permission: str, actor: str, resource: str) -> CommandRole:
        r = CommandRole(role)
        if permission not in FIELD_ROLE_PERMISSIONS.get(r, set()):
            self._audit("PERMISSION_DENIED", actor, resource, f"role={r.value}, perm={permission}")
            raise PermissionError(f"Role '{r.value}' lacks permission '{permission}'.")
        return r

    def _audit(self, action: str, actor: str, resource: str, detail: str = "") -> None:
        self._audit_log.append(
            {
                "audit_id": f"M32A-{len(self._audit_log) + 1:05d}",
                "timestamp_utc": _utc_now_iso(),
                "action": action,
                "actor": actor,
                "resource": resource,
                "detail": detail,
            }
        )
        self._persist_to_store()

    def emit_event(
        self,
        *,
        event_type: str,
        summary: str,
        entity_id: str | None = None,
        event_timestamp_utc: str | None = None,
        event_id: str | None = None,
        is_synthetic: bool = False,
    ) -> dict[str, Any]:
        """Emit a deduplicated real-time event preserving event time vs server receipt time."""
        eid = event_id or f"FEVT-{uuid.uuid4().hex[:10].upper()}"
        if eid in self._event_ids_seen:
            existing = next(e for e in self._events if e["event_id"] == eid)
            return existing

        now_iso = _utc_now_iso()
        ev_ts = event_timestamp_utc or now_iso
        ev_dt = _parse_iso(ev_ts)
        now_dt = _parse_iso(now_iso)
        out_of_order = bool(ev_dt and self._events and (_parse_iso(self._events[-1]["event_timestamp_utc"]) or now_dt) > ev_dt)

        ev = {
            "seq": len(self._events) + 1,
            "event_id": eid,
            "event_type": event_type,
            "entity_id": entity_id,
            "summary": summary,
            "event_timestamp_utc": ev_ts,
            "server_received_utc": now_iso,
            "out_of_order": out_of_order,
            "is_synthetic": bool(is_synthetic),
        }
        self._events.append(ev)
        self._event_ids_seen.add(eid)
        self._last_sync_utc = now_iso
        return ev

    def _seed_teams_from_m30(self) -> None:
        now_iso = _utc_now_iso()
        for res in self.res_engine.search_resources(category="fire_vehicle"):
            tid = res["resource_id"]
            self._teams[tid] = {
                "team_id": tid,
                "name": res["name"],
                "operational_status": res["status"],
                "latitude": res["latitude"],
                "longitude": res["longitude"],
                "location_status": TeamLocationStatus.SIMULATED.value,
                "position_timestamp_utc": now_iso,
                "assigned_incident_id": res.get("assigned_incident_id"),
                "assigned_task": None,
                "latest_update": "Seeded from Module 30 simulated fleet",
                "communication_status": "SIMULATED_CHANNEL",
                "is_synthetic": True,
            }

    # --- Observations ---
    def _detect_duplicates(
        self,
        *,
        latitude: float | None,
        longitude: float | None,
        category: str,
        observed_at_utc: str,
        exclude_id: str | None = None,
    ) -> list[str]:
        if latitude is None or longitude is None:
            return []
        obs_dt = _parse_iso(observed_at_utc) or _utc_now()
        dups: list[str] = []
        for oid, other in self._observations.items():
            if oid == exclude_id or other["status"] == ObservationStatus.REJECTED.value:
                continue
            if other["latitude"] is None or other["longitude"] is None:
                continue
            if other["category"] != category:
                continue
            dist = haversine_km(latitude, longitude, other["latitude"], other["longitude"])
            other_dt = _parse_iso(other["observed_at_utc"]) or obs_dt
            if dist <= 0.5 and abs((obs_dt - other_dt).total_seconds()) <= 1800:
                dups.append(oid)
        return dups

    def assess_observation_quality(self, obs: dict[str, Any]) -> dict[str, Any]:
        """Explainable quality assessment without fabricating unsupported confidence percentages."""
        has_coords = obs["latitude"] is not None and obs["longitude"] is not None
        has_obs_ts = bool(_parse_iso(obs.get("observed_at_utc")))
        has_ev = len(obs.get("evidence_ids", [])) > 0
        has_exif_geo = any(
            self._evidence.get(eid, {}).get("metadata", {}).get("exif_latitude") is not None
            for eid in obs.get("evidence_ids", [])
        )
        obs_dt = _parse_iso(obs.get("observed_at_utc")) or _utc_now()
        freshness_min = round(max(0.0, (_utc_now() - obs_dt).total_seconds() / 60.0), 1)

        score_points = sum([has_coords, has_obs_ts, len(obs.get("description", "").strip()) >= 12, has_ev, has_exif_geo])
        band = "HIGH_COMPLETENESS" if score_points >= 4 else ("MODERATE_COMPLETENESS" if score_points >= 2 else "LOW_COMPLETENESS")

        return {
            "completeness_band": band,
            "has_coordinates": has_coords,
            "has_observation_timestamp": has_obs_ts,
            "has_evidence": has_ev,
            "has_exif_coordinates": has_exif_geo,
            "possible_duplicate_count": len(obs.get("possible_duplicate_ids", [])),
            "freshness_minutes": freshness_min,
            "auto_verified": False,
        }

    def create_observation(
        self,
        *,
        category: ObservationCategory | str,
        description: str,
        latitude: float | None = None,
        longitude: float | None = None,
        observed_at_utc: str | None = None,
        reporting_source: str = "field_team",
        reporter_id: str = "field_op_01",
        role: CommandRole | str = CommandRole.FIELD_TEAM_LEADER,
        team_id: str | None = None,
        incident_id: str | None = None,
        as_draft: bool = False,
        is_synthetic: bool = False,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        self._require_perm(role, "submit_observation", reporter_id, "new_observation")
        if idempotency_key and idempotency_key in self._idempotency_keys:
            return self._observations[self._idempotency_keys[idempotency_key]]

        cat = ObservationCategory(category)
        if latitude is not None and not (-90.0 <= float(latitude) <= 90.0):
            raise ValueError("latitude must be between -90 and 90.")
        if longitude is not None and not (-180.0 <= float(longitude) <= 180.0):
            raise ValueError("longitude must be between -180 and 180.")
        if not description or not description.strip():
            raise ValueError("description is required.")

        now_iso = _utc_now_iso()
        obs_ts = observed_at_utc or now_iso
        if _parse_iso(obs_ts) is None:
            raise ValueError("observed_at_utc must be a valid ISO-8601 timestamp.")

        obs_id = f"FOBS-{uuid.uuid4().hex[:8].upper()}"
        dups = self._detect_duplicates(latitude=latitude, longitude=longitude, category=cat.value, observed_at_utc=obs_ts)

        obs: dict[str, Any] = {
            "observation_id": obs_id,
            "category": cat.value,
            "description": description.strip(),
            "latitude": float(latitude) if latitude is not None else None,
            "longitude": float(longitude) if longitude is not None else None,
            "observed_at_utc": obs_ts,
            "submitted_at_utc": None if as_draft else now_iso,
            "created_at_utc": now_iso,
            "updated_at_utc": now_iso,
            "reporting_source": reporting_source,
            "reporter_id": reporter_id,
            "team_id": team_id,
            "incident_id": incident_id,
            "evidence_ids": [],
            "status": ObservationStatus.DRAFT.value if as_draft else ObservationStatus.SUBMITTED.value,
            "possible_duplicate_ids": dups,
            "is_synthetic": bool(is_synthetic),
            "data_provenance": DataProvenance.SIMULATED.value if is_synthetic else DataProvenance.LIVE.value,
            "review_history": [],
        }
        obs["quality_assessment"] = self.assess_observation_quality(obs)
        self._observations[obs_id] = obs
        if idempotency_key:
            self._idempotency_keys[idempotency_key] = obs_id

        self._audit("OBSERVATION_CREATED", reporter_id, obs_id, f"status={obs['status']}, category={cat.value}")
        if not as_draft:
            self.emit_event(
                event_type="NEW_FIELD_OBSERVATION",
                summary=f"[{cat.value}] {obs_id} submitted by {reporting_source}",
                entity_id=obs_id,
                event_timestamp_utc=obs_ts,
                is_synthetic=is_synthetic,
            )
        return obs

    def edit_draft_observation(
        self,
        observation_id: str,
        *,
        description: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        submit: bool = False,
        operator_id: str = "field_op_01",
        role: CommandRole | str = CommandRole.FIELD_TEAM_LEADER,
    ) -> dict[str, Any]:
        self._require_perm(role, "submit_observation", operator_id, observation_id)
        if observation_id not in self._observations:
            raise KeyError(f"Observation '{observation_id}' not found.")
        obs = self._observations[observation_id]
        if obs["status"] != ObservationStatus.DRAFT.value:
            raise ValueError("Only DRAFT observations can be edited.")

        if description is not None and description.strip():
            obs["description"] = description.strip()
        if latitude is not None:
            obs["latitude"] = float(latitude)
        if longitude is not None:
            obs["longitude"] = float(longitude)

        now_iso = _utc_now_iso()
        obs["updated_at_utc"] = now_iso
        if submit:
            obs["status"] = ObservationStatus.SUBMITTED.value
            obs["submitted_at_utc"] = now_iso
            self.emit_event(
                event_type="NEW_FIELD_OBSERVATION",
                summary=f"[{obs['category']}] {observation_id} submitted from draft",
                entity_id=observation_id,
                event_timestamp_utc=obs["observed_at_utc"],
                is_synthetic=obs["is_synthetic"],
            )
        obs["quality_assessment"] = self.assess_observation_quality(obs)
        self._audit("OBSERVATION_EDITED", operator_id, observation_id, f"submit={submit}")
        return obs

    def review_observation(
        self,
        observation_id: str,
        *,
        action: str,
        operator_id: str,
        role: CommandRole | str,
        notes: str = "",
        incident_id: str | None = None,
        duplicate_of: str | None = None,
    ) -> dict[str, Any]:
        self._require_perm(role, "verify_observation", operator_id, observation_id)
        if observation_id not in self._observations:
            raise KeyError(f"Observation '{observation_id}' not found.")
        obs = self._observations[observation_id]

        action_map = {
            "start_review": ObservationStatus.UNDER_REVIEW,
            "request_clarification": ObservationStatus.UNDER_REVIEW,
            "verify": ObservationStatus.VERIFIED,
            "reject": ObservationStatus.REJECTED,
            "mark_duplicate": ObservationStatus.DUPLICATE,
            "expire": ObservationStatus.EXPIRED,
        }
        act = action.strip().lower()
        if act not in action_map:
            raise ValueError(f"Unsupported review action '{action}'.")

        prev_status = obs["status"]
        new_status = action_map[act].value
        obs["status"] = new_status
        obs["updated_at_utc"] = _utc_now_iso()
        if incident_id is not None:
            obs["incident_id"] = incident_id
        if duplicate_of is not None:
            obs["duplicate_of"] = duplicate_of

        obs["review_history"].append(
            {
                "timestamp_utc": obs["updated_at_utc"],
                "operator_id": operator_id,
                "role": CommandRole(role).value,
                "action": act,
                "from_status": prev_status,
                "to_status": new_status,
                "notes": notes,
            }
        )
        self._audit("OBSERVATION_REVIEWED", operator_id, observation_id, f"{prev_status}->{new_status}: {notes}")
        self.emit_event(
            event_type="OBSERVATION_VERIFICATION",
            summary=f"{observation_id} {prev_status} -> {new_status} by {operator_id}",
            entity_id=observation_id,
            is_synthetic=obs["is_synthetic"],
        )
        if obs.get("incident_id") and obs["incident_id"] in self.c2_engine._incidents:
            self.c2_engine.record_event(
                source_module="M32_FIELD",
                event_type="FIELD_OBSERVATION_STATUS",
                summary=f"Field observation {observation_id} -> {new_status}",
                incident_id=obs["incident_id"],
                event_timestamp_utc=obs["observed_at_utc"],
            )
        return obs

    def list_observations(
        self,
        *,
        category: str | None = None,
        status: str | None = None,
        incident_id: str | None = None,
        role: CommandRole | str = CommandRole.ANALYST,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        r = CommandRole(role)
        can_sensitive = "view_sensitive_team" in FIELD_ROLE_PERMISSIONS.get(r, set())
        rows = list(self._observations.values())
        if category:
            rows = [o for o in rows if o["category"] == category]
        if status:
            rows = [o for o in rows if o["status"] == status]
        if incident_id:
            rows = [o for o in rows if o["incident_id"] == incident_id]
        rows = rows[-limit:]
        if can_sensitive:
            return rows
        redacted = []
        for o in rows:
            copy_o = dict(o)
            copy_o["reporter_id"] = "REDACTED"
            redacted.append(copy_o)
        return redacted

    def export_geojson(self) -> dict[str, Any]:
        features = []
        for obs in self._observations.values():
            if obs["latitude"] is None or obs["longitude"] is None:
                continue
            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [obs["longitude"], obs["latitude"]]},
                    "properties": {
                        "observation_id": obs["observation_id"],
                        "category": obs["category"],
                        "status": obs["status"],
                        "observed_at_utc": obs["observed_at_utc"],
                        "incident_id": obs["incident_id"],
                        "data_provenance": obs["data_provenance"],
                    },
                }
            )
        return {"type": "FeatureCollection", "features": features}

    # --- Evidence ---
    def attach_evidence(
        self,
        *,
        filename: str,
        raw_bytes: bytes,
        uploaded_by: str,
        role: CommandRole | str = CommandRole.FIELD_TEAM_LEADER,
        observation_id: str | None = None,
        incident_id: str | None = None,
        is_synthetic: bool = False,
    ) -> dict[str, Any]:
        self._require_perm(role, "submit_observation", uploaded_by, observation_id or "evidence")
        if observation_id is not None and observation_id not in self._observations:
            raise KeyError(f"Observation '{observation_id}' not found.")

        ev = store_evidence_file(
            storage_dir=self.evidence_dir,
            filename=filename,
            raw_bytes=raw_bytes,
            uploaded_by=uploaded_by,
            observation_id=observation_id,
            incident_id=incident_id,
            is_synthetic=is_synthetic,
        )
        dup_of = self._evidence_hashes.get(ev["sha256"])
        ev["duplicate_of_evidence_id"] = dup_of
        if dup_of is None:
            self._evidence_hashes[ev["sha256"]] = ev["evidence_id"]

        self._evidence[ev["evidence_id"]] = ev
        if observation_id is not None:
            obs = self._observations[observation_id]
            obs["evidence_ids"].append(ev["evidence_id"])
            obs["quality_assessment"] = self.assess_observation_quality(obs)

        self._audit("EVIDENCE_UPLOADED", uploaded_by, ev["evidence_id"], f"obs={observation_id}, dup={dup_of}")
        self.emit_event(
            event_type="NEW_EVIDENCE_ATTACHMENT",
            summary=f"Evidence {ev['evidence_id']} uploaded ({ev['original_filename']})",
            entity_id=ev["evidence_id"],
            is_synthetic=is_synthetic,
        )
        return ev

    def review_evidence(
        self,
        evidence_id: str,
        *,
        decision: str,
        operator_id: str,
        role: CommandRole | str,
        notes: str = "",
    ) -> dict[str, Any]:
        self._require_perm(role, "review_evidence", operator_id, evidence_id)
        if evidence_id not in self._evidence:
            raise KeyError(f"Evidence '{evidence_id}' not found.")
        ev = self._evidence[evidence_id]
        ev["review_status"] = decision.upper()
        ev["reviewed_by"] = operator_id
        ev["reviewed_at_utc"] = _utc_now_iso()
        ev["review_notes"] = notes
        self._audit("EVIDENCE_REVIEWED", operator_id, evidence_id, f"status={ev['review_status']}")
        return ev

    def list_evidence(self, *, role: CommandRole | str = CommandRole.ANALYST) -> list[dict[str, Any]]:
        r = CommandRole(role)
        can_sensitive = "view_sensitive_team" in FIELD_ROLE_PERMISSIONS.get(r, set())
        items = []
        for ev in self._evidence.values():
            c = dict(ev)
            if not can_sensitive:
                c["uploaded_by"] = "REDACTED"
            items.append(c)
        return items

    # --- Satellite Correlation ---
    def _load_satellite_records(self) -> tuple[list[dict[str, Any]], str]:
        if not self.firms_db_path.is_file():
            return [], DataProvenance.UNAVAILABLE.value
        store = ObservationStore(self.firms_db_path)
        try:
            rows = store.list_recent(limit=500)
        finally:
            store.close()
        return rows, (DataProvenance.CACHED.value if rows else DataProvenance.UNAVAILABLE.value)

    def correlate_with_satellite(
        self,
        observation_id: str,
        *,
        satellite_observations: list[dict[str, Any]] | None = None,
        radius_km: float = 15.0,
        window_hours: float = 24.0,
        strict_causal: bool = True,
    ) -> dict[str, Any]:
        if observation_id not in self._observations:
            raise KeyError(f"Observation '{observation_id}' not found.")
        obs = self._observations[observation_id]

        if obs["latitude"] is None or obs["longitude"] is None:
            res = {
                "observation_id": observation_id,
                "outcome": CorrelationOutcome.INSUFFICIENT_DATA.value,
                "matched_hotspots": [],
                "explanation": "Field observation lacks geographic coordinates.",
                "evaluated_at_utc": _utc_now_iso(),
            }
            self._correlations[observation_id] = res
            return res

        if satellite_observations is None:
            sat_rows, sat_prov = self._load_satellite_records()
        else:
            sat_rows = satellite_observations
            sat_prov = "SUPPLIED"

        if not sat_rows:
            res = {
                "observation_id": observation_id,
                "outcome": CorrelationOutcome.INSUFFICIENT_DATA.value,
                "matched_hotspots": [],
                "satellite_provenance": sat_prov,
                "explanation": "No satellite observations available in store.",
                "evaluated_at_utc": _utc_now_iso(),
            }
            self._correlations[observation_id] = res
            return res

        obs_dt = _parse_iso(obs["observed_at_utc"]) or _utc_now()
        matches: list[dict[str, Any]] = []
        excluded_future = 0
        for sat in sat_rows:
            sat_lat = sat.get("latitude")
            sat_lon = sat.get("longitude")
            if sat_lat is None or sat_lon is None:
                continue
            sat_dt = _parse_iso(sat.get("observed_at_utc"))
            if sat_dt is None:
                continue
            # Never use future satellite observations to validate past field observations
            if strict_causal and sat_dt > obs_dt:
                excluded_future += 1
                continue
            delta_h = abs((obs_dt - sat_dt).total_seconds()) / 3600.0
            dist_km = haversine_km(obs["latitude"], obs["longitude"], float(sat_lat), float(sat_lon))
            if dist_km <= radius_km and delta_h <= window_hours:
                matches.append(
                    {
                        "satellite_observation_id": sat.get("observation_id", "unknown"),
                        "satellite": sat.get("satellite"),
                        "distance_km": round(dist_km, 2),
                        "time_delta_hours": round(delta_h, 2),
                        "frp_mw": sat.get("frp_mw"),
                        "observed_at_utc": sat.get("observed_at_utc"),
                        "source_provenance": sat.get("source_provenance", sat_prov),
                    }
                )

        desc_lower = obs["description"].lower()
        negative_claim = any(k in desc_lower for k in ("no fire", "false alarm", "clear sky", "no smoke"))
        if matches and (obs["status"] == ObservationStatus.REJECTED.value or negative_claim):
            outcome = CorrelationOutcome.CONFLICTING_EVIDENCE.value
            expl = f"{len(matches)} hotspot(s) within {radius_km} km / {window_hours}h conflict with negative or rejected field report."
        elif len(matches) >= 2:
            outcome = CorrelationOutcome.SUPPORTING_EVIDENCE.value
            expl = f"{len(matches)} satellite hotspot(s) within {radius_km} km and {window_hours}h support this observation (spatial/temporal proximity is not definitive proof)."
        elif len(matches) == 1:
            outcome = CorrelationOutcome.POSSIBLE_MATCH.value
            expl = f"1 satellite hotspot within {radius_km} km and {window_hours}h (spatial/temporal proximity is not definitive proof)."
        else:
            outcome = CorrelationOutcome.NO_CORRELATION.value
            expl = f"No causal satellite hotspots within {radius_km} km and {window_hours}h (excluded {excluded_future} future records)."

        res = {
            "observation_id": observation_id,
            "outcome": outcome,
            "matched_hotspots": matches,
            "excluded_future_records": excluded_future,
            "satellite_provenance": sat_prov,
            "criteria": {"radius_km": radius_km, "window_hours": window_hours, "strict_causal": strict_causal},
            "explanation": expl,
            "evaluated_at_utc": _utc_now_iso(),
        }
        self._correlations[observation_id] = res
        return res

    # --- Field Team SA ---
    def list_field_teams(self, *, role: CommandRole | str = CommandRole.ANALYST) -> list[dict[str, Any]]:
        r = CommandRole(role)
        can_sensitive = "view_sensitive_team" in FIELD_ROLE_PERMISSIONS.get(r, set())
        now = _utc_now()
        out = []
        for t in self._teams.values():
            item = dict(t)
            pos_dt = _parse_iso(item.get("position_timestamp_utc"))
            age_min = round((now - pos_dt).total_seconds() / 60.0, 1) if pos_dt else None
            item["position_age_minutes"] = age_min
            item["is_stale"] = bool(age_min is None or age_min > 30.0)
            item["stale_warning"] = "STALE_LOCATION" if item["is_stale"] else None
            if not can_sensitive:
                item["latitude"] = None
                item["longitude"] = None
                item["latest_update"] = "REDACTED_FOR_ROLE"
            out.append(item)
        return out

    def update_team_status(
        self,
        team_id: str,
        *,
        operational_status: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        location_status: TeamLocationStatus | str = TeamLocationStatus.LAST_KNOWN,
        latest_update: str | None = None,
        assigned_incident_id: str | None = None,
        assigned_task: str | None = None,
        operator_id: str = "leader_01",
        role: CommandRole | str = CommandRole.FIELD_TEAM_LEADER,
    ) -> dict[str, Any]:
        self._require_perm(role, "submit_observation", operator_id, team_id)
        if team_id not in self._teams:
            raise KeyError(f"Field team '{team_id}' not found.")
        t = self._teams[team_id]
        now_iso = _utc_now_iso()
        if operational_status is not None:
            t["operational_status"] = operational_status
        if latitude is not None and longitude is not None:
            t["latitude"] = float(latitude)
            t["longitude"] = float(longitude)
            t["position_timestamp_utc"] = now_iso
        t["location_status"] = TeamLocationStatus(location_status).value
        if latest_update is not None:
            t["latest_update"] = latest_update
        if assigned_incident_id is not None:
            t["assigned_incident_id"] = assigned_incident_id
        if assigned_task is not None:
            t["assigned_task"] = assigned_task

        self._audit("TEAM_STATUS_UPDATED", operator_id, team_id, f"loc_status={t['location_status']}")
        self.emit_event(
            event_type="FIELD_TEAM_UPDATE",
            summary=f"Team {team_id} updated ({t['location_status']})",
            entity_id=team_id,
            is_synthetic=t.get("is_synthetic", True),
        )
        return dict(t)

    # --- Real-Time Events & Situational Awareness ---
    def list_events(self, *, since_seq: int = 0, limit: int = 100) -> dict[str, Any]:
        filtered = [e for e in self._events if e["seq"] > since_seq][-limit:]
        return {
            "events": filtered,
            "last_sync_utc": self._last_sync_utc,
            "total_events": len(self._events),
        }

    async def event_stream(self, *, since_seq: int = 0, max_events: int = 10) -> AsyncIterator[str]:
        """Server-Sent Events generator yielding real events without fabricating activity."""
        cursor = since_seq
        sent = 0
        for _ in range(5):
            batch = [e for e in self._events if e["seq"] > cursor]
            for ev in batch:
                cursor = ev["seq"]
                sent += 1
                yield f"id: {ev['seq']}\nevent: {ev['event_type']}\ndata: {json.dumps(ev)}\n\n"
                if sent >= max_events:
                    return
            await asyncio.sleep(0.05)

    def get_situational_awareness(self) -> dict[str, Any]:
        sat_rows, sat_prov = self._load_satellite_records()
        c2_ov = self.c2_engine.get_command_overview()
        obs_list = list(self._observations.values())
        verified = [o for o in obs_list if o["status"] == ObservationStatus.VERIFIED.value]
        pending = [o for o in obs_list if o["status"] in {ObservationStatus.SUBMITTED.value, ObservationStatus.UNDER_REVIEW.value}]
        return {
            "generated_at_utc": _utc_now_iso(),
            "last_sync_utc": self._last_sync_utc,
            "sources": [
                {"source": "Field Observations (M32)", "count": len(obs_list), "status": "ACTIVE" if obs_list else "EMPTY", "provenance": "MIXED_LIVE_AND_DEMO"},
                {"source": "NASA FIRMS Cache (M11)", "count": len(sat_rows), "status": sat_prov, "provenance": sat_prov},
                {"source": "Command Incidents (M31)", "count": c2_ov["suspected_or_detected_incidents"] + c2_ov["human_confirmed_incidents"], "status": "ACTIVE", "provenance": "M31_C2"},
                {"source": "Early Warnings (M28)", "count": c2_ov["active_alerts"], "status": "ACTIVE", "provenance": "M28_EW"},
            ],
            "summary_counts": {
                "total_field_observations": len(obs_list),
                "verified_field_observations": len(verified),
                "pending_verification": len(pending),
                "evidence_files": len(self._evidence),
                "satellite_hotspots_cached": len(sat_rows),
                "field_teams_tracked": len(self._teams),
            },
        }

    def get_analytics(self) -> dict[str, Any]:
        obs_list = list(self._observations.values())
        by_status: dict[str, int] = {}
        by_category: dict[str, int] = {}
        by_source: dict[str, int] = {}
        with_evidence = 0
        dup_flagged = 0
        for o in obs_list:
            by_status[o["status"]] = by_status.get(o["status"], 0) + 1
            by_category[o["category"]] = by_category.get(o["category"], 0) + 1
            by_source[o["reporting_source"]] = by_source.get(o["reporting_source"], 0) + 1
            if o["evidence_ids"]:
                with_evidence += 1
            if o["status"] == ObservationStatus.DUPLICATE.value or o["possible_duplicate_ids"]:
                dup_flagged += 1

        corr_outcomes: dict[str, int] = {}
        for c in self._correlations.values():
            corr_outcomes[c["outcome"]] = corr_outcomes.get(c["outcome"], 0) + 1

        return {
            "total_reporting_activity": len(obs_list),
            "verified_fire_reports": sum(
                1 for o in obs_list if o["status"] == ObservationStatus.VERIFIED.value and o["category"] in {"fire_report", "smoke_report"}
            ),
            "unresolved_review_workload": sum(
                1 for o in obs_list if o["status"] in {ObservationStatus.SUBMITTED.value, ObservationStatus.UNDER_REVIEW.value}
            ),
            "status_distribution": by_status,
            "category_distribution": by_category,
            "reporting_source_distribution": by_source,
            "evidence_attachment_rate": round(with_evidence / len(obs_list), 3) if obs_list else 0.0,
            "duplicate_or_flagged_count": dup_flagged,
            "correlation_outcomes": corr_outcomes,
            "last_sync_utc": self._last_sync_utc,
        }

    def list_audit_log(self, *, limit: int = 100) -> list[dict[str, Any]]:
        return list(self._audit_log[-limit:])

    def run_nilgiris_field_demo(self) -> dict[str, Any]:
        """Run end-to-end Nilgiris field intelligence demonstration (SIMULATION / DEMONSTRATION ONLY)."""
        obs = self.create_observation(
            category=ObservationCategory.SMOKE_REPORT,
            description="SIMULATION / DEMONSTRATION ONLY — Dense smoke plume observed northeast of Coonoor ridge.",
            latitude=11.353,
            longitude=76.796,
            reporting_source="Nilgiris Demo Field Unit",
            reporter_id="demo_leader_01",
            role=CommandRole.FIELD_TEAM_LEADER,
            team_id="GC01",
            is_synthetic=True,
        )

        # Create a small in-memory demonstration PNG (no fabricated EXIF)
        img = Image.new("RGB", (640, 480), color=(165, 165, 170))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        ev = self.attach_evidence(
            filename="nilgiris_smoke_demo.png",
            raw_bytes=buf.getvalue(),
            uploaded_by="demo_leader_01",
            role=CommandRole.FIELD_TEAM_LEADER,
            observation_id=obs["observation_id"],
            is_synthetic=True,
        )

        c2_inc = self.c2_engine.create_command_incident(
            latitude=11.353,
            longitude=76.796,
            title="Nilgiris Field Intelligence Demo Incident",
            is_synthetic=True,
            operator_id="demo_cmd_01",
        )
        verified = self.review_observation(
            obs["observation_id"],
            action="verify",
            operator_id="demo_cmd_01",
            role=CommandRole.INCIDENT_COMMANDER,
            notes="Verified in Nilgiris E2E demonstration",
            incident_id=c2_inc["incident_id"],
        )
        corr = self.correlate_with_satellite(obs["observation_id"])
        return {
            "provenance_notice": "SIMULATION / DEMONSTRATION ONLY",
            "observation": verified,
            "evidence": ev,
            "linked_incident": c2_inc,
            "satellite_correlation": corr,
            "analytics": self.get_analytics(),
        }
