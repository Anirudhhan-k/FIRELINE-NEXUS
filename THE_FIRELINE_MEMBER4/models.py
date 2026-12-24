"""Shared data structures, enums, defaults, and integration adapters for
THE FIRELINE - Member 4 (Multi-Agent System & Intelligent Firefighting Coordination).

This module defines the clean integration boundary between Member 4 and the
other three project modules (wildfire simulator, prediction model, main app).
It has zero dependency on Streamlit or UI frameworks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Tuple


# ---------------------------------------------------------------------------
# Enumerations
# ---------------------------------------------------------------------------


class AgentType(str, Enum):
    GROUND_CREW = "ground_crew"
    FIRE_ENGINE = "fire_engine"
    HELICOPTER = "helicopter"
    BULLDOZER = "bulldozer"
    DRONE = "drone"


class AvailabilityStatus(str, Enum):
    AVAILABLE = "available"
    ASSIGNED = "assigned"
    EN_ROUTE = "en_route"
    ON_SCENE = "on_scene"
    RETURNING = "returning"
    REPLENISHING = "replenishing"
    UNAVAILABLE = "unavailable"


class MissionStatus(str, Enum):
    IDLE = "idle"
    PENDING_APPROVAL = "pending_approval"
    DISPATCHED = "dispatched"
    EN_ROUTE = "en_route"
    OPERATING = "operating"
    COMPLETED = "completed"
    ABORTED = "aborted"
    RETURNING = "returning"
    REPLENISHING = "replenishing"
    OFFLINE = "offline"


class SeverityLevel(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class AccessibilityLevel(str, Enum):
    GOOD = "good"
    MODERATE = "moderate"
    POOR = "poor"
    NONE = "none"


class FireStatus(str, Enum):
    ACTIVE = "active"
    CONTAINING = "containing"
    CONTAINED = "contained"
    EXTINGUISHED = "extinguished"


class DecisionStatus(str, Enum):
    PENDING_APPROVAL = "pending_approval"
    APPROVED = "approved"
    REJECTED = "rejected"
    ACTIVE = "active"
    COMPLETED = "completed"
    MANUAL_OVERRIDE = "manual_override"
    SUPERSEDED = "superseded"
    NO_AGENT_AVAILABLE = "no_agent_available"


class AssignmentRole(str, Enum):
    PRIMARY_SUPPRESSION = "primary_suppression"
    FIREBREAK_SUPPORT = "firebreak_support"
    MONITORING = "monitoring"
    WATER_SUPPORT = "water_support"


# ---------------------------------------------------------------------------
# Default assumptions (documented explicitly whenever a field is omitted)
# ---------------------------------------------------------------------------

SEVERITY_TO_SCORE: Dict[str, float] = {
    "low": 0.25,
    "moderate": 0.50,
    "high": 0.78,
    "critical": 0.96,
}

FIRE_OPTIONAL_DEFAULTS: Dict[str, Any] = {
    "severity": "moderate",
    "fire_intensity": 55.0,          # 0-100 illustrative scale
    "fire_area": 10.0,               # hectares
    "spread_rate": 1.2,              # ha/hr
    "wind_speed": 15.0,              # km/h
    "wind_direction": "NE",          # compass direction
    "accessibility": "moderate",     # good | moderate | poor | none
    "terrain_type": "mixed_forest",  # descriptive terrain label
    "risk_score": None,              # derived from attributes when omitted
    "predicted_spread": None,        # derived from area + spread_rate when omitted
    "vulnerable_assets": 0.50,       # 0-1 proximity to homes/infra/watershed
}


def utc_now_iso() -> str:
    """Return an ISO-8601 UTC timestamp string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# Core Data Models
# ---------------------------------------------------------------------------


@dataclass
class GeoPosition:
    """WGS-84 geographic coordinate pair."""

    latitude: float
    longitude: float

    def to_tuple(self) -> Tuple[float, float]:
        return (float(self.latitude), float(self.longitude))

    def to_dict(self) -> Dict[str, float]:
        return {"latitude": float(self.latitude), "longitude": float(self.longitude)}


@dataclass
class BaseLocation:
    """Staging base / depot capable of refilling water, fuel, or charging."""

    base_id: str
    name: str
    latitude: float
    longitude: float
    has_water: bool = True
    has_fuel: bool = True
    has_charging: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FireIncident:
    """Standardised wildfire input contract accepted by Member 4.

    Mandatory fields:
        - fire_id
        - latitude
        - longitude

    Optional fields are filled with documented conservative defaults and
    explicitly recorded in ``missing_fields`` and ``assumed_defaults`` so that
    downstream systems never mistake missing data for verified observations.
    """

    fire_id: str
    latitude: float
    longitude: float
    severity: str = "moderate"
    fire_intensity: float = 55.0
    fire_area: float = 10.0
    spread_rate: float = 1.2
    wind_speed: float = 15.0
    wind_direction: str = "NE"
    accessibility: str = "moderate"
    risk_score: Optional[float] = None
    predicted_spread: Optional[float] = None
    terrain_type: str = "mixed_forest"
    vulnerable_assets: float = 0.50
    road_distance_km: Optional[float] = None
    road_distance_km_by_agent: Dict[str, float] = field(default_factory=dict)
    travel_time_min_by_agent: Dict[str, float] = field(default_factory=dict)
    containment_pct: float = 0.0
    firebreak_progress_pct: float = 0.0
    status: str = FireStatus.ACTIVE.value
    hotspots_detected: int = 1
    monitored_by: Optional[str] = None
    last_recon_update: Optional[str] = None
    is_simulated: bool = True
    missing_fields: List[str] = field(default_factory=list)
    assumed_defaults: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def __post_init__(self) -> None:
        self.severity = str(self.severity).strip().lower()
        if self.severity not in SEVERITY_TO_SCORE:
            self.severity = "moderate"
        self.accessibility = str(self.accessibility).strip().lower()
        if self.accessibility not in {"good", "moderate", "poor", "none"}:
            self.accessibility = "moderate"
        self.terrain_type = str(self.terrain_type).strip().lower()
        self.fire_intensity = float(max(0.0, min(100.0, self.fire_intensity)))
        self.fire_area = float(max(0.0, self.fire_area))
        self.spread_rate = float(max(0.0, self.spread_rate))
        self.wind_speed = float(max(0.0, self.wind_speed))
        self.vulnerable_assets = float(max(0.0, min(1.0, self.vulnerable_assets)))
        self.containment_pct = float(max(0.0, min(100.0, self.containment_pct)))
        self.firebreak_progress_pct = float(max(0.0, min(100.0, self.firebreak_progress_pct)))
        if self.risk_score is not None:
            self.risk_score = float(max(0.0, min(1.0, self.risk_score)))
        if self.predicted_spread is not None:
            self.predicted_spread = float(max(0.0, self.predicted_spread))

    @property
    def is_active(self) -> bool:
        return self.status not in {FireStatus.CONTAINED.value, FireStatus.EXTINGUISHED.value}

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class OptimizationWeights:
    """Configurable weighted scoring parameters for the deployment optimizer.

    Default illustrative model:
        Deployment Score = (0.50 * Risk Priority)
                         + (0.30 * Accessibility Suitability)
                         + (0.20 * Resource Suitability)
    """

    risk_weight: float = 0.50
    accessibility_weight: float = 0.30
    resource_weight: float = 0.20

    def normalized(self) -> "OptimizationWeights":
        """Return a copy whose non-negative weights sum to 1.0."""
        r = max(0.0, float(self.risk_weight))
        a = max(0.0, float(self.accessibility_weight))
        s = max(0.0, float(self.resource_weight))
        total = r + a + s
        if total <= 0.0:
            return OptimizationWeights(0.50, 0.30, 0.20)
        return OptimizationWeights(
            risk_weight=round(r / total, 6),
            accessibility_weight=round(a / total, 6),
            resource_weight=round(s / total, 6),
        )

    def to_dict(self) -> Dict[str, float]:
        norm = self.normalized()
        return {
            "risk_weight": norm.risk_weight,
            "accessibility_weight": norm.accessibility_weight,
            "resource_weight": norm.resource_weight,
        }


@dataclass
class ScoringBreakdown:
    """Transparent numerical breakdown used by Explainable AI cards."""

    risk_priority: float
    accessibility_suitability: float
    resource_suitability: float
    capability_match: float
    weighted_score: float
    distance_km: float
    distance_source: str  # "road_input" | "travel_time_input" | "haversine_approximation"
    estimated_travel_time_min: float
    is_feasible: bool
    weights_used: Dict[str, float] = field(default_factory=dict)
    risk_components: Dict[str, float] = field(default_factory=dict)
    resource_details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RejectedCandidate:
    """Structured record explaining why an agent was NOT chosen for a fire."""

    agent_id: str
    agent_type: str
    stage: str  # availability | capability | accessibility | resource | duplicate | lower_score
    reason: str
    distance_km: Optional[float] = None
    score: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DeploymentDecision:
    """Full explainable record for a deployment assignment or non-assignment."""

    decision_id: str
    fire_id: str
    strategy: str
    role: str = AssignmentRole.PRIMARY_SUPPRESSION.value
    selected_agent_id: Optional[str] = None
    selected_agent_type: Optional[str] = None
    selected_agent_name: Optional[str] = None
    fire_priority: float = 0.0
    fire_priority_label: str = "MODERATE"
    distance_km: Optional[float] = None
    distance_source: str = "haversine_approximation"
    estimated_travel_time_min: Optional[float] = None
    accessibility_result: str = ""
    resource_result: str = ""
    capability_result: str = ""
    optimization_score: Optional[float] = None
    score_breakdown: Optional[ScoringBreakdown] = None
    reason: str = ""
    rejected_candidates: List[RejectedCandidate] = field(default_factory=list)
    status: str = DecisionStatus.ACTIVE.value
    is_manual_override: bool = False
    operator_note: str = ""
    timestamp: str = field(default_factory=utc_now_iso)
    data_warnings: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data


@dataclass
class ReallocationRecommendation:
    """Evaluated recommendation for reassigning (or keeping) an agent."""

    recommendation_id: str
    trigger_reason: str
    agent_id: str
    agent_type: str
    current_fire_id: Optional[str]
    proposed_fire_id: Optional[str]
    action: str  # reassign | keep_current | dispatch_reserve | recall_to_base
    score_delta: float
    current_mission_progress_pct: float
    should_interrupt: bool
    explanation: str
    status: str = DecisionStatus.PENDING_APPROVAL.value
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceAlert:
    """Alert generated when an agent's water, fuel, or battery crosses threshold."""

    alert_id: str
    agent_id: str
    agent_type: str
    resource_type: str  # water | fuel | battery
    remaining: float
    capacity: float
    remaining_pct: float
    level: str  # warning | critical
    message: str
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ResourceEvent:
    """Immutable audit log entry for resource consumption or replenishment."""

    event_id: str
    agent_id: str
    agent_type: str
    resource_type: str  # water | fuel | battery
    event_type: str  # consume | refill | refuel | recharge
    delta: float  # negative for consumption, positive for replenishment
    before: float
    after: float
    capacity: float
    reason: str
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MissionLogEntry:
    """Chronological record of simulation, optimizer, and commander actions."""

    entry_id: str
    sim_time_min: float
    category: str  # deployment | manual_override | approval | rejection | reallocation | containment | resource | scenario | system
    message: str
    fire_id: Optional[str] = None
    agent_id: Optional[str] = None
    is_manual_override: bool = False
    timestamp: str = field(default_factory=utc_now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class SimulationConfig:
    """Configurable parameters for the simplified rule-based simulation.

    NOTE: This is an illustrative coordination simulation, NOT a validated
    physical wildfire combustion or spread model.
    """

    step_minutes: float = 5.0
    estimated_operation_hours: float = 0.75
    low_resource_warning_pct: float = 25.0
    low_resource_critical_pct: float = 12.0
    return_reserve_ratio: float = 0.15
    road_distance_multiplier: float = 1.25  # used only to estimate road distance from Haversine
    # Simplified rule-based containment rates (% per hour of active operation)
    suppression_rates_pct_hr: Dict[str, float] = field(
        default_factory=lambda: {
            AgentType.GROUND_CREW.value: 20.0,
            AgentType.FIRE_ENGINE.value: 34.0,
            AgentType.HELICOPTER.value: 44.0,
            AgentType.BULLDOZER.value: 16.0,   # firebreak containment support
            AgentType.DRONE.value: 0.0,        # monitoring only; boosts situational awareness
        }
    )
    # Intensity reduction per hour when water suppression is active
    intensity_reduction_per_hr: Dict[str, float] = field(
        default_factory=lambda: {
            AgentType.GROUND_CREW.value: 10.0,
            AgentType.FIRE_ENGINE.value: 18.0,
            AgentType.HELICOPTER.value: 24.0,
            AgentType.BULLDOZER.value: 4.0,
            AgentType.DRONE.value: 0.0,
        }
    )
    # Natural uncontained fire growth per hour (simplified rule-based)
    uncontained_area_growth_factor: float = 0.10
    uncontained_intensity_growth_per_hr: float = 3.5
    wind_growth_multiplier: float = 0.015
    firebreak_spread_dampening: float = 0.65
    drone_recon_bonus_pct: float = 1.15  # modest coordination efficiency multiplier when monitored
    # Reallocation safeguards
    reallocation_progress_protection_pct: float = 65.0
    reallocation_min_score_delta: float = 0.12
    # Replenishment duration per step at base (% of max capacity restored per minute)
    refill_rate_pct_per_min: float = 8.0
    refuel_rate_pct_per_min: float = 6.0
    recharge_rate_pct_per_min: float = 5.0
    # Default staging bases (explicitly simulated)
    bases: List[BaseLocation] = field(
        default_factory=lambda: [
            BaseLocation(
                base_id="BASE-C",
                name="Central Command Depot (SIMULATED)",
                latitude=11.4060,
                longitude=76.7040,
                has_water=True,
                has_fuel=True,
                has_charging=True,
            ),
            BaseLocation(
                base_id="BASE-E",
                name="East Sector Forward Base (SIMULATED)",
                latitude=11.4300,
                longitude=76.7450,
                has_water=True,
                has_fuel=True,
                has_charging=True,
            ),
        ]
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Integration Adapter Functions (Dict <-> Data Model)
# ---------------------------------------------------------------------------


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        # Handle float('nan') / pandas NaN without requiring pandas import
        if value != value:  # noqa: PLR0124
            return True
    except Exception:
        pass
    return False


def fire_from_dict(raw: Mapping[str, Any], is_simulated: bool = False) -> FireIncident:
    """Convert an external dictionary (from Member 1/2/3 or CSV) into FireIncident.

    Mandatory keys: ``fire_id``, ``latitude``, ``longitude``.
    Missing optional fields are recorded in ``missing_fields`` and
    ``assumed_defaults`` instead of silently impersonating verified data.
    """
    required = ("fire_id", "latitude", "longitude")
    missing_req = [k for k in required if k not in raw or _is_missing(raw.get(k))]
    if missing_req:
        raise ValueError(f"Fire input missing mandatory field(s): {', '.join(missing_req)}")

    missing_fields: List[str] = []
    assumed_defaults: Dict[str, Any] = {}

    def pick(key: str, default: Any) -> Any:
        val = raw.get(key)
        if _is_missing(val):
            missing_fields.append(key)
            assumed_defaults[key] = default
            return default
        return val

    severity = str(pick("severity", FIRE_OPTIONAL_DEFAULTS["severity"])).strip().lower()
    fire_intensity = float(pick("fire_intensity", FIRE_OPTIONAL_DEFAULTS["fire_intensity"]))
    fire_area = float(pick("fire_area", FIRE_OPTIONAL_DEFAULTS["fire_area"]))
    spread_rate = float(pick("spread_rate", FIRE_OPTIONAL_DEFAULTS["spread_rate"]))
    wind_speed = float(pick("wind_speed", FIRE_OPTIONAL_DEFAULTS["wind_speed"]))
    wind_direction = str(pick("wind_direction", FIRE_OPTIONAL_DEFAULTS["wind_direction"]))
    accessibility = str(pick("accessibility", FIRE_OPTIONAL_DEFAULTS["accessibility"])).strip().lower()
    terrain_type = str(pick("terrain_type", FIRE_OPTIONAL_DEFAULTS["terrain_type"])).strip().lower()
    vulnerable_assets = float(pick("vulnerable_assets", FIRE_OPTIONAL_DEFAULTS["vulnerable_assets"]))

    raw_risk = raw.get("risk_score")
    if _is_missing(raw_risk):
        missing_fields.append("risk_score")
        risk_score: Optional[float] = None
        assumed_defaults["risk_score"] = "derived_from_fire_attributes"
    else:
        risk_score = float(raw_risk)

    raw_pred = raw.get("predicted_spread")
    if _is_missing(raw_pred):
        missing_fields.append("predicted_spread")
        predicted_spread: Optional[float] = None
        assumed_defaults["predicted_spread"] = "derived_from_area_and_spread_rate"
    else:
        predicted_spread = float(raw_pred)

    road_dist_val = raw.get("road_distance_km")
    road_distance_km = None if _is_missing(road_dist_val) else float(road_dist_val)

    raw_by_agent = raw.get("road_distance_km_by_agent")
    road_by_agent = dict(raw_by_agent) if isinstance(raw_by_agent, Mapping) else {}

    raw_time_by_agent = raw.get("travel_time_min_by_agent")
    time_by_agent = dict(raw_time_by_agent) if isinstance(raw_time_by_agent, Mapping) else {}

    sim_flag = raw.get("is_simulated")
    if sim_flag is None:
        final_sim_flag = is_simulated
    elif isinstance(sim_flag, bool):
        final_sim_flag = sim_flag
    else:
        final_sim_flag = str(sim_flag).strip().lower() in {"true", "1", "yes"}

    containment_val = raw.get("containment_pct")
    containment_pct = 0.0 if _is_missing(containment_val) else float(containment_val)

    status_val = raw.get("status")
    status = FireStatus.ACTIVE.value if _is_missing(status_val) else str(status_val).strip().lower()

    notes_val = raw.get("notes")
    notes = "" if _is_missing(notes_val) else str(notes_val)

    return FireIncident(
        fire_id=str(raw["fire_id"]).strip(),
        latitude=float(raw["latitude"]),
        longitude=float(raw["longitude"]),
        severity=severity,
        fire_intensity=fire_intensity,
        fire_area=fire_area,
        spread_rate=spread_rate,
        wind_speed=wind_speed,
        wind_direction=wind_direction,
        accessibility=accessibility,
        risk_score=risk_score,
        predicted_spread=predicted_spread,
        terrain_type=terrain_type,
        vulnerable_assets=vulnerable_assets,
        road_distance_km=road_distance_km,
        road_distance_km_by_agent=road_by_agent,
        travel_time_min_by_agent=time_by_agent,
        containment_pct=containment_pct,
        status=status,
        is_simulated=final_sim_flag,
        missing_fields=missing_fields,
        assumed_defaults=assumed_defaults,
        notes=notes,
    )


def normalize_fire_input(fire: Any, is_simulated: bool = False) -> FireIncident:
    """Accept either a FireIncident or a dictionary and return a FireIncident."""
    if isinstance(fire, FireIncident):
        return fire
    if isinstance(fire, Mapping):
        return fire_from_dict(fire, is_simulated=is_simulated)
    raise TypeError(f"Expected FireIncident or dict, got {type(fire).__name__}")


def fires_from_records(records: List[Mapping[str, Any]], is_simulated: bool = False) -> List[FireIncident]:
    """Convert a list of raw fire dictionaries into FireIncident objects."""
    return [fire_from_dict(r, is_simulated=is_simulated) for r in records]


def agent_state_to_dict(agent: Any) -> Dict[str, Any]:
    """Return the standardized external dictionary contract for any agent."""
    if hasattr(agent, "to_dict"):
        return agent.to_dict()
    if isinstance(agent, Mapping):
        return dict(agent)
    raise TypeError(f"Expected agent object or dict, got {type(agent).__name__}")
