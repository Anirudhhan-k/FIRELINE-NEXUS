"""Enums, roles, and data contracts for Module 32 — Real-Time Field Intelligence & Situational Awareness."""

from __future__ import annotations

from enum import Enum

from module31.models import CommandRole


class ObservationCategory(str, Enum):
    FIRE_REPORT = "fire_report"
    SMOKE_REPORT = "smoke_report"
    WEATHER_OBSERVATION = "weather_observation"
    TERRAIN_CONDITION = "terrain_condition"
    ROAD_CONDITION = "road_condition"
    INFRASTRUCTURE_DAMAGE = "infrastructure_damage"
    WATER_AVAILABILITY = "water_availability"
    EVACUATION_STATUS = "evacuation_status"
    SHELTER_CONDITION = "shelter_condition"
    RESOURCE_STATUS = "resource_status"
    PHOTOGRAPHIC_EVIDENCE = "photographic_evidence"
    INCIDENT_UPDATE = "incident_update"
    TEAM_UPDATE = "team_update"


class ObservationStatus(str, Enum):
    DRAFT = "DRAFT"
    SUBMITTED = "SUBMITTED"
    UNDER_REVIEW = "UNDER_REVIEW"
    VERIFIED = "VERIFIED"
    REJECTED = "REJECTED"
    DUPLICATE = "DUPLICATE"
    EXPIRED = "EXPIRED"


class CorrelationOutcome(str, Enum):
    POSSIBLE_MATCH = "POSSIBLE_MATCH"
    SUPPORTING_EVIDENCE = "SUPPORTING_EVIDENCE"
    CONFLICTING_EVIDENCE = "CONFLICTING_EVIDENCE"
    NO_CORRELATION = "NO_CORRELATION"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class TeamLocationStatus(str, Enum):
    LIVE_VERIFIED = "LIVE_VERIFIED"
    LAST_KNOWN = "LAST_KNOWN"
    STATIC_REGISTERED = "STATIC_REGISTERED"
    SIMULATED = "SIMULATED"
    UNAVAILABLE = "UNAVAILABLE"


FIELD_ROLE_PERMISSIONS: dict[CommandRole, set[str]] = {
    CommandRole.SYSTEM_ADMIN: {"submit_observation", "verify_observation", "review_evidence", "view_sensitive_team", "manage_teams", "view"},
    CommandRole.INCIDENT_COMMANDER: {"submit_observation", "verify_observation", "review_evidence", "view_sensitive_team", "manage_teams", "view"},
    CommandRole.OPERATIONS_COORDINATOR: {"submit_observation", "verify_observation", "review_evidence", "view_sensitive_team", "manage_teams", "view"},
    CommandRole.SAFETY_OFFICER: {"submit_observation", "verify_observation", "review_evidence", "view_sensitive_team", "view"},
    CommandRole.PLANNING_COORDINATOR: {"submit_observation", "review_evidence", "view"},
    CommandRole.LOGISTICS_COORDINATOR: {"submit_observation", "view_sensitive_team", "view"},
    CommandRole.FIELD_TEAM_LEADER: {"submit_observation", "view_sensitive_team", "view"},
    CommandRole.ANALYST: {"submit_observation", "review_evidence", "view"},
    CommandRole.READ_ONLY_OBSERVER: {"view"},
}
