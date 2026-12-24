"""Enums and command role-permission matrix for Module 31 — Command & Control Intelligence."""

from __future__ import annotations

from enum import Enum


class CommandIncidentStatus(str, Enum):
    DETECTED = "DETECTED"
    UNDER_REVIEW = "UNDER_REVIEW"
    CONFIRMED = "CONFIRMED"
    ACTIVE = "ACTIVE"
    CONTAINED = "CONTAINED"
    MONITORING = "MONITORING"
    CLOSED = "CLOSED"


class CommandRole(str, Enum):
    SYSTEM_ADMIN = "System Administrator"
    INCIDENT_COMMANDER = "Incident Commander"
    OPERATIONS_COORDINATOR = "Operations Coordinator"
    PLANNING_COORDINATOR = "Planning Coordinator"
    LOGISTICS_COORDINATOR = "Logistics Coordinator"
    SAFETY_OFFICER = "Safety Officer"
    FIELD_TEAM_LEADER = "Field Team Leader"
    ANALYST = "Analyst"
    READ_ONLY_OBSERVER = "Read-only Observer"


COMMAND_ROLE_PERMISSIONS: dict[CommandRole, set[str]] = {
    CommandRole.SYSTEM_ADMIN: {"confirm_incident", "approve_decision", "assign_role", "field_report", "communicate", "view"},
    CommandRole.INCIDENT_COMMANDER: {"confirm_incident", "approve_decision", "assign_role", "field_report", "communicate", "view"},
    CommandRole.OPERATIONS_COORDINATOR: {"confirm_incident", "field_report", "communicate", "view"},
    CommandRole.PLANNING_COORDINATOR: {"communicate", "view"},
    CommandRole.LOGISTICS_COORDINATOR: {"communicate", "view"},
    CommandRole.SAFETY_OFFICER: {"confirm_incident", "communicate", "view"},
    CommandRole.FIELD_TEAM_LEADER: {"field_report", "communicate", "view"},
    CommandRole.ANALYST: {"view"},
    CommandRole.READ_ONLY_OBSERVER: {"view"},
}


class DecisionStatus(str, Enum):
    DRAFT = "DRAFT"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    CHANGES_REQUESTED = "CHANGES_REQUESTED"
    CANCELLED = "CANCELLED"
