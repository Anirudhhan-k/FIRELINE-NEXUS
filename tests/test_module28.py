from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.app import app
from module28 import AlertLifecycleStatus, EarlyWarningEngine, NotificationStatus, WarningLevel, classify_warning_level


def test_warning_classification_and_temporal_leakage_guard() -> None:
    lvl, _ = classify_warning_level(risk_score=0.9, detection_confidence=0.9, corroborated_sources=2)
    assert lvl == WarningLevel.CRITICAL

    ew = EarlyWarningEngine()
    with pytest.raises(ValueError, match="Temporal leakage"):
        ew.evaluate_and_generate_alert(
            latitude=11.41, longitude=76.70, event_step=5, available_step=8, checkpoint_step=6
        )


def test_deduplication_lifecycle_notifications_and_demo() -> None:
    ew = EarlyWarningEngine()
    r1 = ew.evaluate_and_generate_alert(latitude=11.412, longitude=76.698, risk_score=0.7, detection_confidence=0.75)
    assert r1["created"] is True
    aid = r1["alert"]["alert_id"]
    assert r1["alert"]["is_confirmed_wildfire"] is False

    # Nearby detection deduplicates
    r2 = ew.evaluate_and_generate_alert(latitude=11.413, longitude=76.699, risk_score=0.7, detection_confidence=0.75)
    assert r2["created"] is False
    assert r2["deduplicated_into"] == aid

    # Escalation & anti-flooding
    ew.transition_alert(aid, action="escalate", operator_id="op1", reason="Rising FRP")
    with pytest.raises(ValueError, match="already escalated"):
        ew.transition_alert(aid, action="escalate", operator_id="op1", reason="Duplicate")

    # Notifications
    n_app = ew.dispatch_notification(aid, channel="in_app", operator_id="op1")
    assert n_app["delivery_status"] == NotificationStatus.IN_APP_RECORDED.value
    n_dup = ew.dispatch_notification(aid, channel="in_app", operator_id="op1")
    assert n_dup["delivery_status"] == NotificationStatus.SUPPRESSED_DUPLICATE.value
    n_sms = ew.dispatch_notification(aid, channel="sms", operator_id="op1")
    assert n_sms["delivery_status"] == NotificationStatus.FAILED_UNCONFIGURED.value

    # Dismissal requires reason
    with pytest.raises(ValueError):
        ew.transition_alert(aid, action="dismiss", operator_id="op1", reason="")
    dis = ew.transition_alert(aid, action="dismiss", operator_id="op1", reason="Agricultural burn")
    assert dis["status"] == AlertLifecycleStatus.DISMISSED.value

    demo = ew.run_nilgiris_warning_demo()
    assert demo["alert"]["status"] == AlertLifecycleStatus.RESOLVED.value
    assert len(demo["alert"]["audit_history"]) >= 4


def test_module28_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/v28/alerts").status_code == 200
    assert client.post("/api/v28/evaluate?available_step=9&checkpoint_step=6").status_code == 400
    r_ev = client.post("/api/v28/evaluate?risk_score=0.75&detection_confidence=0.80")
    assert r_ev.status_code == 200
    aid = r_ev.json()["alert"]["alert_id"]
    assert client.post(f"/api/v28/alerts/{aid}/transition?action=acknowledge").status_code == 200
    assert client.post(f"/api/v28/alerts/{aid}/notify?channel=in_app").status_code == 200
    assert client.get("/api/v28/analytics").status_code == 200
    assert client.post("/api/v28/demo/nilgiris").status_code == 200
