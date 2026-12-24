"""Module 28 — Early Warning Intelligence, Deduplication, Escalation & Notification Engine."""

from __future__ import annotations

import os
import uuid
from datetime import datetime, timezone
from typing import Any

from core.operational_store import OperationalStateStore
from firms.geography import haversine_km
from module16 import DataProvenance

from .models import AlertLifecycleStatus, NotificationStatus, WarningLevel


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_warning_level(
    *,
    risk_score: float,
    detection_confidence: float,
    corroborated_sources: int = 1,
) -> tuple[WarningLevel, str]:
    """Configurable multi-level warning classification; never equates risk to confirmed fire."""
    composite = 0.55 * risk_score + 0.35 * detection_confidence + (0.10 if corroborated_sources >= 2 else 0.0)
    if composite >= 0.82:
        return WarningLevel.CRITICAL, f"Composite threat {composite:.2f} >= 0.82 (urgent operator review)."
    if composite >= 0.68:
        return WarningLevel.WARNING, f"Composite threat {composite:.2f} >= 0.68 (high-priority attention)."
    if composite >= 0.50:
        return WarningLevel.ADVISORY, f"Composite threat {composite:.2f} >= 0.50 (significant potential threat)."
    if composite >= 0.32:
        return WarningLevel.WATCH, f"Composite threat {composite:.2f} >= 0.32 (elevated monitoring)."
    return WarningLevel.INFORMATIONAL, f"Composite threat {composite:.2f} < 0.32 (intelligence update)."


class EarlyWarningEngine:
    """Auditable early-warning evaluation, deduplication, escalation & notification routing."""

    def __init__(self, *, store: OperationalStateStore | None = None) -> None:
        self._store = store
        self._alerts: dict[str, dict[str, Any]] = {}
        self._notifications: list[dict[str, Any]] = []
        self._load_from_store()

    def _load_from_store(self) -> None:
        if self._store is None:
            return
        snap = self._store.load_namespace("module28")
        if snap:
            self._alerts = dict(snap.get("alerts") or {})
            self._notifications = list(snap.get("notifications") or [])

    def _persist_to_store(self) -> None:
        if self._store is None:
            return
        self._store.save_namespace(
            "module28",
            {"alerts": self._alerts, "notifications": self._notifications},
        )

    def evaluate_and_generate_alert(
        self,
        *,
        latitude: float,
        longitude: float,
        zone_name: str = "Nilgiris Forest Monitoring",
        risk_score: float = 0.65,
        detection_confidence: float = 0.72,
        corroborated_sources: int = 1,
        source_label: str = "BLACKOUT_RECONSTRUCTION",
        is_synthetic: bool = True,
        event_step: int = 6,
        available_step: int = 6,
        checkpoint_step: int = 6,
        supporting_evidence: list[str] | None = None,
    ) -> dict[str, Any]:
        # Enforce strict temporal gate: never use future-arriving packets
        if available_step > checkpoint_step:
            raise ValueError(
                f"Temporal leakage blocked: available_step ({available_step}) > checkpoint_step ({checkpoint_step})."
            )

        level, reasoning = classify_warning_level(
            risk_score=risk_score,
            detection_confidence=detection_confidence,
            corroborated_sources=corroborated_sources,
        )

        # Deduplicate against nearby open alerts (<= 1.5 km)
        for existing in self._alerts.values():
            if existing["status"] in {AlertLifecycleStatus.RESOLVED.value, AlertLifecycleStatus.DISMISSED.value}:
                continue
            if haversine_km(latitude, longitude, existing["latitude"], existing["longitude"]) <= 1.5:
                existing["observation_count"] += 1
                existing["updated_at_utc"] = _utc_now_iso()
                existing["audit_history"].append(
                    {"timestamp_utc": existing["updated_at_utc"], "actor": "system", "action": "DUPLICATE_EVIDENCE_MERGED"}
                )
                return {"created": False, "deduplicated_into": existing["alert_id"], "alert": existing}

        alert_id = f"EWA-{uuid.uuid4().hex[:8]}"
        now = _utc_now_iso()
        prov = DataProvenance.SIMULATED.value if is_synthetic else DataProvenance.CACHED.value
        alert = {
            "alert_id": alert_id,
            "zone_name": zone_name,
            "latitude": float(latitude),
            "longitude": float(longitude),
            "warning_level": level.value,
            "status": AlertLifecycleStatus.ACTIVE.value,
            "is_confirmed_wildfire": False,
            "is_synthetic": bool(is_synthetic),
            "data_provenance": prov,
            "source_label": source_label,
            "risk_score": round(float(risk_score), 4),
            "detection_confidence": round(float(detection_confidence), 4),
            "corroborated_sources": int(corroborated_sources),
            "observation_count": 1,
            "event_step": int(event_step),
            "available_step": int(available_step),
            "reasoning": reasoning,
            "supporting_evidence": supporting_evidence or [f"Source={source_label}, risk={risk_score:.2f}, conf={detection_confidence:.2f}"],
            "recommended_verification_steps": [
                "Cross-check multi-satellite FIRMS passes & imagery cloud cover.",
                "Review local weather/wind and Module 20 settlement proximity before any operational escalation.",
            ],
            "created_at_utc": now,
            "updated_at_utc": now,
            "audit_history": [
                {
                    "timestamp_utc": now,
                    "actor": "early_warning_engine",
                    "action": f"ALERT_CREATED ({level.value})",
                    "detail": reasoning,
                }
            ],
        }
        self._alerts[alert_id] = alert
        self._persist_to_store()
        if self._store is not None:
            self._store.append_event("ALERT_CREATED", alert_id, {"warning_level": level.value, "zone_name": zone_name})
        return {"created": True, "alert": alert}

    def transition_alert(
        self,
        alert_id: str,
        *,
        action: str,
        operator_id: str,
        reason: str = "",
    ) -> dict[str, Any]:
        alert = self._alerts.get(alert_id)
        if alert is None:
            raise KeyError(f"Unknown alert: {alert_id}")
        if not operator_id.strip():
            raise ValueError("operator_id is required for alert actions.")

        act = action.lower().strip()
        now = _utc_now_iso()
        if act == "acknowledge":
            alert["status"] = AlertLifecycleStatus.ACKNOWLEDGED.value
        elif act == "investigate":
            alert["status"] = AlertLifecycleStatus.UNDER_INVESTIGATION.value
        elif act == "escalate":
            if alert["status"] == AlertLifecycleStatus.ESCALATED.value:
                raise ValueError("Alert is already escalated (anti-flooding guard).")
            order = [w.value for w in WarningLevel]
            cur_idx = order.index(alert["warning_level"])
            if cur_idx < len(order) - 1:
                alert["warning_level"] = order[cur_idx + 1]
            alert["status"] = AlertLifecycleStatus.ESCALATED.value
        elif act == "resolve":
            alert["status"] = AlertLifecycleStatus.RESOLVED.value
        elif act == "dismiss":
            if not reason.strip():
                raise ValueError("A dismissal reason is required to dismiss an alert.")
            alert["status"] = AlertLifecycleStatus.DISMISSED.value
            alert["dismissal_reason"] = reason
        else:
            raise ValueError(f"Unsupported alert action: {action}")

        alert["updated_at_utc"] = now
        alert["audit_history"].append(
            {
                "timestamp_utc": now,
                "actor": operator_id,
                "action": f"OPERATOR_{act.upper()}",
                "detail": reason or f"status={alert['status']}, level={alert['warning_level']}",
            }
        )
        self._persist_to_store()
        return alert

    def dispatch_notification(self, alert_id: str, *, channel: str = "in_app", operator_id: str = "system") -> dict[str, Any]:
        alert = self._alerts.get(alert_id)
        if alert is None:
            raise KeyError(f"Unknown alert: {alert_id}")

        # Prevent duplicate notification on same alert+channel+level
        for n in self._notifications:
            if n["alert_id"] == alert_id and n["channel"] == channel and n["warning_level"] == alert["warning_level"]:
                return {**n, "delivery_status": NotificationStatus.SUPPRESSED_DUPLICATE.value}

        ch = channel.lower().strip()
        if ch == "in_app":
            status = NotificationStatus.IN_APP_RECORDED.value
            detail = "Recorded in FIRELINE NEXUS notification center."
        elif ch == "email":
            configured = bool(os.getenv("SMTP_HOST"))
            status = NotificationStatus.PENDING_PROVIDER.value if configured else NotificationStatus.FAILED_UNCONFIGURED.value
            detail = "SMTP queued" if configured else "SMTP_HOST not configured; external email not sent."
        elif ch == "sms":
            configured = bool(os.getenv("TWILIO_SID"))
            status = NotificationStatus.PENDING_PROVIDER.value if configured else NotificationStatus.FAILED_UNCONFIGURED.value
            detail = "SMS queued" if configured else "TWILIO_SID not configured; external SMS not sent."
        else:
            status = NotificationStatus.FAILED_UNCONFIGURED.value
            detail = f"Channel '{channel}' not configured."

        rec = {
            "notification_id": f"NTF-{uuid.uuid4().hex[:8]}",
            "alert_id": alert_id,
            "channel": ch,
            "warning_level": alert["warning_level"],
            "delivery_status": status,
            "triggered_by": operator_id,
            "timestamp_utc": _utc_now_iso(),
            "detail": detail,
        }
        self._notifications.append(rec)
        self._persist_to_store()
        return rec

    def list_alerts(self, *, status_filter: str | None = None, level_filter: str | None = None) -> list[dict[str, Any]]:
        rows = list(self._alerts.values())
        if status_filter:
            rows = [r for r in rows if r["status"] == status_filter]
        if level_filter:
            rows = [r for r in rows if r["warning_level"] == level_filter]
        return rows

    def get_alert_analytics(self) -> dict[str, Any]:
        alerts = list(self._alerts.values())
        by_level = {w.value: 0 for w in WarningLevel}
        by_status = {s.value: 0 for s in AlertLifecycleStatus}
        for a in alerts:
            by_level[a["warning_level"]] = by_level.get(a["warning_level"], 0) + 1
            by_status[a["status"]] = by_status.get(a["status"], 0) + 1
        return {
            "total_alerts": len(alerts),
            "by_warning_level": by_level,
            "by_status": by_status,
            "total_notifications": len(self._notifications),
        }

    def run_nilgiris_warning_demo(self) -> dict[str, Any]:
        res = self.evaluate_and_generate_alert(
            latitude=11.412,
            longitude=76.698,
            zone_name="Nilgiris Forest Monitoring",
            risk_score=0.72,
            detection_confidence=0.81,
            corroborated_sources=2,
            source_label="SYNTHETIC_DEMO_BLACKOUT",
            is_synthetic=True,
        )
        aid = res["alert"]["alert_id"]
        self.transition_alert(aid, action="acknowledge", operator_id="demo_officer")
        self.transition_alert(aid, action="escalate", operator_id="demo_officer", reason="Corroborated spread risk")
        ntf_inapp = self.dispatch_notification(aid, channel="in_app", operator_id="demo_officer")
        ntf_sms = self.dispatch_notification(aid, channel="sms", operator_id="demo_officer")
        resolved = self.transition_alert(aid, action="resolve", operator_id="demo_officer", reason="Demo completed")
        return {
            "demo_id": f"DEMO-{aid}",
            "classification": "SYNTHETIC_DEMONSTRATION",
            "alert": resolved,
            "notifications": [ntf_inapp, ntf_sms],
        }
