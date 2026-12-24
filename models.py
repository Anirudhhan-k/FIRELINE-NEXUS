"""Enums and schemas for Module 28 — FIRELINE Early Warning & Alert Intelligence."""

from __future__ import annotations

from enum import Enum


class WarningLevel(str, Enum):
    INFORMATIONAL = "INFORMATIONAL"
    WATCH = "WATCH"
    ADVISORY = "ADVISORY"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class AlertLifecycleStatus(str, Enum):
    ACTIVE = "ACTIVE"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    UNDER_INVESTIGATION = "UNDER_INVESTIGATION"
    ESCALATED = "ESCALATED"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"


class NotificationStatus(str, Enum):
    IN_APP_RECORDED = "IN_APP_RECORDED"
    PENDING_PROVIDER = "PENDING_PROVIDER"
    DELIVERED = "DELIVERED"
    FAILED_UNCONFIGURED = "FAILED_UNCONFIGURED"
    SUPPRESSED_DUPLICATE = "SUPPRESSED_DUPLICATE"
