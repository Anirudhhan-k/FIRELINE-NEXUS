from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from typing import Any


def build_alerts(exposure: list[dict[str, Any]], roads: list[dict[str, Any]], impact: list[dict[str, Any]], *, provenance: str) -> list[dict[str, Any]]:
    alerts: list[dict[str, Any]] = []
    now = datetime.now(timezone.utc).isoformat()
    for item in exposure + roads:
        if item.get("exposure_category") not in {"critical_proximity", "high_proximity"}:
            continue
        category = "road_threat" if item.get("kind") == "road" else "infrastructure_exposure"
        severity = "CRITICAL" if item["exposure_category"] == "critical_proximity" else "HIGH"
        key = f"{category}|{item.get('record_id')}|{item.get('exposure_category')}"
        alerts.append({"alert_id": sha256(key.encode()).hexdigest()[:16], "timestamp_utc": now, "severity": severity,
                       "category": category, "latitude": item["latitude"], "longitude": item["longitude"],
                       "evidence": {"distance_to_simulated_perimeter_m": item["distance_to_simulated_perimeter_m"]},
                       "triggering_conditions": [item["exposure_category"]],
                       "recommended_action": "Human review and current field verification required.",
                       "data_provenance": provenance, "uncertainty": "screening_exposure_not_confirmed_damage",
                       "review_status": "active"})
    if impact and not any(row.get("supported_by_simulation") for row in impact):
        alerts.append({"alert_id": sha256(b"unsupported_forecast_horizon").hexdigest()[:16], "timestamp_utc": now,
                       "severity": "INFO", "category": "rapid_fire_progression", "latitude": None, "longitude": None,
                       "evidence": {"supported_horizon": False}, "triggering_conditions": ["requested horizon exceeds simulation duration"],
                       "recommended_action": "Do not extrapolate Module 13 output beyond its simulated duration.",
                       "data_provenance": provenance, "uncertainty": "unsupported_horizon", "review_status": "active"})
    return alerts
