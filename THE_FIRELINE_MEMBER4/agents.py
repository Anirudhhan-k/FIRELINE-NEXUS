"""Autonomous firefighting & monitoring agents for THE FIRELINE - Member 4.

Implements five distinct, capability-constrained agent classes:
    1. GroundCrewAgent  - Ground-level manual suppression & backpack water ops.
    2. FireEngineAgent  - Road-bound water tanker & direct ground attack.
    3. HelicopterAgent  - Aerial Bambi-bucket drops & remote-area response.
    4. BulldozerAgent   - Firebreak clearing & containment line creation (NO water).
    5. DroneAgent       - Thermal/perimeter reconnaissance & monitoring (NO water).

Includes Haversine geographical distance calculation and optional road-distance
or travel-time overrides so that ground vehicles never silently equate straight-
line GPS distance with actual road travel time.
"""

from __future__ import annotations

import copy
import csv
import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from models import (
    AgentType,
    AssignmentRole,
    AvailabilityStatus,
    FireIncident,
    GeoPosition,
    MissionStatus,
    normalize_fire_input,
)

EARTH_RADIUS_KM = 6371.0088
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_AGENTS_CSV = DEFAULT_DATA_DIR / "sample_agents.csv"


# ---------------------------------------------------------------------------
# Geographical Distance & Travel Estimation
# ---------------------------------------------------------------------------


def calculate_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate great-circle distance in kilometres using the Haversine formula.

    NOTE: This returns straight-line geodesic distance (km). For ground
    vehicles without explicit road-network inputs, callers must label this as
    a Haversine approximation rather than actual road distance.
    """
    phi1 = math.radians(float(lat1))
    phi2 = math.radians(float(lat2))
    d_phi = math.radians(float(lat2) - float(lat1))
    d_lambda = math.radians(float(lon2) - float(lon1))

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return EARTH_RADIUS_KM * c


def estimate_travel_metrics(
    agent: "BaseAgent",
    fire: Union[FireIncident, Mapping[str, Any]],
    road_distance_multiplier: float = 1.25,
) -> Dict[str, Any]:
    """Estimate travel distance (km) and travel time (minutes) for an agent.

    Priority for ground vehicles:
        1. Explicit per-agent ``travel_time_min_by_agent`` (if supplied).
        2. Explicit per-agent ``road_distance_km_by_agent`` (if supplied).
        3. Explicit fire-level ``road_distance_km`` (if supplied).
        4. Haversine straight-line distance clearly flagged as approximation
           (scaled by ``road_distance_multiplier`` for ground travel time only).

    Aircraft (Helicopter, Drone) travel directly along great-circle distance.
    """
    fire_obj = normalize_fire_input(fire)
    straight_km = calculate_distance(
        agent.position.latitude,
        agent.position.longitude,
        fire_obj.latitude,
        fire_obj.longitude,
    )
    speed = max(agent.speed_kmh, 0.1)

    if agent.is_aerial:
        time_min = (straight_km / speed) * 60.0
        return {
            "distance_km": round(straight_km, 3),
            "straight_line_km": round(straight_km, 3),
            "estimated_travel_time_min": round(time_min, 2),
            "distance_source": "haversine_aerial",
            "is_approximation": False,
        }

    # Ground agent checks explicit travel-time or road-distance inputs first
    if agent.agent_id in fire_obj.travel_time_min_by_agent:
        explicit_time = float(fire_obj.travel_time_min_by_agent[agent.agent_id])
        road_km = float(
            fire_obj.road_distance_km_by_agent.get(
                agent.agent_id,
                fire_obj.road_distance_km if fire_obj.road_distance_km is not None else straight_km * road_distance_multiplier,
            )
        )
        return {
            "distance_km": round(road_km, 3),
            "straight_line_km": round(straight_km, 3),
            "estimated_travel_time_min": round(max(0.0, explicit_time), 2),
            "distance_source": "travel_time_input",
            "is_approximation": False,
        }

    if agent.agent_id in fire_obj.road_distance_km_by_agent:
        road_km = float(fire_obj.road_distance_km_by_agent[agent.agent_id])
        time_min = (road_km / speed) * 60.0
        return {
            "distance_km": round(road_km, 3),
            "straight_line_km": round(straight_km, 3),
            "estimated_travel_time_min": round(time_min, 2),
            "distance_source": "road_input",
            "is_approximation": False,
        }

    if fire_obj.road_distance_km is not None:
        # Fire-level road_distance_km is only reliable when the agent starts near the
        # reference depot (Central Command Depot) and the value is >= straight-line distance.
        # Otherwise fall back transparently to Haversine approximation for this unit.
        ref_dist = calculate_distance(agent.position.latitude, agent.position.longitude, 11.4060, 76.7040)
        supplied_road = float(fire_obj.road_distance_km)
        if ref_dist <= 1.5 and supplied_road >= straight_km:
            time_min = (supplied_road / speed) * 60.0
            return {
                "distance_km": round(supplied_road, 3),
                "straight_line_km": round(straight_km, 3),
                "effective_travel_km": round(supplied_road, 3),
                "estimated_travel_time_min": round(time_min, 2),
                "distance_source": "road_input",
                "is_approximation": False,
            }

    approx_road_km = straight_km * road_distance_multiplier
    time_min = (approx_road_km / speed) * 60.0
    return {
        "distance_km": round(straight_km, 3),
        "straight_line_km": round(straight_km, 3),
        "effective_travel_km": round(approx_road_km, 3),
        "estimated_travel_time_min": round(time_min, 2),
        "distance_source": "haversine_approximation",
        "is_approximation": True,
    }


def interpolate_position(
    start: GeoPosition,
    target: GeoPosition,
    fraction: float,
) -> GeoPosition:
    """Linearly interpolate between two nearby GPS coordinates (fraction in [0, 1])."""
    t = max(0.0, min(1.0, float(fraction)))
    return GeoPosition(
        latitude=start.latitude + (target.latitude - start.latitude) * t,
        longitude=start.longitude + (target.longitude - start.longitude) * t,
    )


# ---------------------------------------------------------------------------
# Base Agent Class
# ---------------------------------------------------------------------------


class BaseAgent(ABC):
    """Abstract base class shared by all five Member 4 firefighting/monitoring agents."""

    agent_type: AgentType
    is_aerial: bool = False
    has_water_suppression: bool = False
    has_firebreak_capability: bool = False
    has_monitoring_capability: bool = False
    uses_water: bool = False
    uses_fuel: bool = False
    uses_battery: bool = False

    def __init__(
        self,
        agent_id: str,
        name: str,
        latitude: float,
        longitude: float,
        speed_kmh: float,
        water_capacity: float = 0.0,
        remaining_water: Optional[float] = None,
        fuel_capacity: float = 0.0,
        remaining_fuel: Optional[float] = None,
        battery_capacity: float = 0.0,
        remaining_battery: Optional[float] = None,
        fuel_burn_rate_per_km: float = 0.0,
        fuel_burn_rate_per_hour: float = 0.0,
        water_use_rate_per_hour: float = 0.0,
        battery_use_rate_per_km: float = 0.0,
        battery_use_rate_per_hour: float = 0.0,
        min_reserve_ratio: float = 0.15,
        availability: str = AvailabilityStatus.AVAILABLE.value,
        mission_status: str = MissionStatus.IDLE.value,
        assigned_fire_id: Optional[str] = None,
        assigned_role: Optional[str] = None,
        is_simulated: bool = True,
        notes: str = "",
    ) -> None:
        self.agent_id = str(agent_id).strip()
        self.name = str(name).strip() or self.agent_id
        self.position = GeoPosition(float(latitude), float(longitude))
        self.home_position = GeoPosition(float(latitude), float(longitude))
        self.speed_kmh = float(max(0.1, speed_kmh))

        self.water_capacity = float(max(0.0, water_capacity))
        self.remaining_water = float(
            self.water_capacity if remaining_water is None else max(0.0, min(self.water_capacity, remaining_water))
        )
        self.fuel_capacity = float(max(0.0, fuel_capacity))
        self.remaining_fuel = float(
            self.fuel_capacity if remaining_fuel is None else max(0.0, min(self.fuel_capacity, remaining_fuel))
        )
        self.battery_capacity = float(max(0.0, battery_capacity))
        self.remaining_battery = float(
            self.battery_capacity if remaining_battery is None else max(0.0, min(self.battery_capacity, remaining_battery))
        )

        self.fuel_burn_rate_per_km = float(max(0.0, fuel_burn_rate_per_km))
        self.fuel_burn_rate_per_hour = float(max(0.0, fuel_burn_rate_per_hour))
        self.water_use_rate_per_hour = float(max(0.0, water_use_rate_per_hour))
        self.battery_use_rate_per_km = float(max(0.0, battery_use_rate_per_km))
        self.battery_use_rate_per_hour = float(max(0.0, battery_use_rate_per_hour))
        self.min_reserve_ratio = float(max(0.0, min(0.5, min_reserve_ratio)))

        self.availability = availability
        self.mission_status = mission_status
        self.assigned_fire_id = assigned_fire_id
        self.assigned_role = assigned_role
        self.mission_progress_pct: float = 0.0
        self.distance_remaining_km: float = 0.0
        self.eta_min: float = 0.0
        self.target_position: Optional[GeoPosition] = None
        self.return_base_id: Optional[str] = None
        self.total_distance_km: float = 0.0
        self.total_operating_min: float = 0.0
        self.missions_completed: int = 0
        self.is_simulated = bool(is_simulated)
        self.notes = str(notes)

    @property
    def is_available(self) -> bool:
        return (
            self.availability == AvailabilityStatus.AVAILABLE.value
            and self.assigned_fire_id is None
        )

    def distance_to_base_km(self) -> float:
        return calculate_distance(
            self.position.latitude,
            self.position.longitude,
            self.home_position.latitude,
            self.home_position.longitude,
        )

    def get_remaining_resources(self) -> Dict[str, Dict[str, Optional[float]]]:
        """Return structured remaining/capacity/percentage snapshot for all resources."""
        def entry(enabled: bool, remaining: float, capacity: float, unit: str) -> Dict[str, Any]:
            if not enabled or capacity <= 0.0:
                return {"applicable": False, "remaining": None, "capacity": None, "pct": None, "unit": unit}
            return {
                "applicable": True,
                "remaining": round(remaining, 2),
                "capacity": round(capacity, 2),
                "pct": round((remaining / capacity) * 100.0, 1),
                "unit": unit,
            }

        return {
            "water": entry(self.uses_water, self.remaining_water, self.water_capacity, "L"),
            "fuel": entry(self.uses_fuel, self.remaining_fuel, self.fuel_capacity, "L"),
            "battery": entry(self.uses_battery, self.remaining_battery, self.battery_capacity, "%"),
        }

    def resource_percentage(self, resource_type: str) -> Optional[float]:
        """Return 0-100 percentage for an applicable resource, or None if N/A."""
        if resource_type == "water" and self.uses_water and self.water_capacity > 0:
            return (self.remaining_water / self.water_capacity) * 100.0
        if resource_type == "fuel" and self.uses_fuel and self.fuel_capacity > 0:
            return (self.remaining_fuel / self.fuel_capacity) * 100.0
        if resource_type == "battery" and self.uses_battery and self.battery_capacity > 0:
            return (self.remaining_battery / self.battery_capacity) * 100.0
        return None

    @abstractmethod
    def get_capabilities(self) -> List[str]:
        """Return list of human-readable capability tags."""

    @abstractmethod
    def check_capability(
        self,
        fire: FireIncident,
        role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
    ) -> Tuple[bool, float, str]:
        """Check whether this agent can perform ``role`` for ``fire``."""

    @abstractmethod
    def check_accessibility(self, fire: FireIncident) -> Tuple[bool, float, str]:
        """Return (is_accessible, suitability_score_0_to_1, explanation)."""

    def can_accept_mission(self) -> Tuple[bool, str]:
        """Basic availability gate preventing double-assignment."""
        if self.availability == AvailabilityStatus.UNAVAILABLE.value:
            return False, f"{self.agent_id} is marked unavailable/offline."
        if self.assigned_fire_id is not None:
            return False, f"{self.agent_id} is already assigned to fire {self.assigned_fire_id}."
        if self.availability != AvailabilityStatus.AVAILABLE.value:
            return False, f"{self.agent_id} is currently {self.availability} ({self.mission_status})."
        return True, f"{self.agent_id} is available for dispatch."

    def assign_fire(
        self,
        fire: FireIncident,
        role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
        travel_distance_km: Optional[float] = None,
        eta_min: Optional[float] = None,
    ) -> None:
        """Assign this agent to a fire mission and transition to EN_ROUTE."""
        if self.assigned_fire_id is not None and self.assigned_fire_id != fire.fire_id:
            raise ValueError(
                f"Cannot assign {self.agent_id} to {fire.fire_id}: already assigned to {self.assigned_fire_id}."
            )
        self.assigned_fire_id = fire.fire_id
        self.assigned_role = role
        self.availability = AvailabilityStatus.EN_ROUTE.value
        self.mission_status = MissionStatus.EN_ROUTE.value
        self.target_position = GeoPosition(fire.latitude, fire.longitude)
        if travel_distance_km is None or eta_min is None:
            est = estimate_travel_metrics(self, fire)
            self.distance_remaining_km = float(est.get("effective_travel_km", est["distance_km"]))
            self.eta_min = float(est["estimated_travel_time_min"])
        else:
            self.distance_remaining_km = float(max(0.0, travel_distance_km))
            self.eta_min = float(max(0.0, eta_min))
        self.mission_progress_pct = 0.0

    def release(self, new_status: str = AvailabilityStatus.AVAILABLE.value) -> None:
        """Release the agent from its current fire assignment."""
        self.assigned_fire_id = None
        self.assigned_role = None
        self.target_position = None
        self.distance_remaining_km = 0.0
        self.eta_min = 0.0
        self.mission_progress_pct = 0.0
        self.availability = new_status
        if new_status == AvailabilityStatus.AVAILABLE.value:
            self.mission_status = MissionStatus.IDLE.value
        elif new_status == AvailabilityStatus.RETURNING.value:
            self.mission_status = MissionStatus.RETURNING.value
        elif new_status == AvailabilityStatus.REPLENISHING.value:
            self.mission_status = MissionStatus.REPLENISHING.value
        elif new_status == AvailabilityStatus.UNAVAILABLE.value:
            self.mission_status = MissionStatus.OFFLINE.value

    def report_progress(self) -> Dict[str, Any]:
        """Return concise mission status report for command centre or other modules."""
        return {
            "agent_id": self.agent_id,
            "agent_type": self.agent_type.value,
            "assigned_fire_id": self.assigned_fire_id,
            "assigned_role": self.assigned_role,
            "availability": self.availability,
            "mission_status": self.mission_status,
            "mission_progress_pct": round(self.mission_progress_pct, 1),
            "distance_remaining_km": round(self.distance_remaining_km, 2),
            "eta_min": round(self.eta_min, 1),
            "position": self.position.to_dict(),
        }

    def clone(self) -> "BaseAgent":
        """Return a deep copy of this agent for fair strategy comparisons."""
        return copy.deepcopy(self)

    def _type_specific_fields(self) -> Dict[str, Any]:
        return {}

    def to_dict(self) -> Dict[str, Any]:
        """Return the standardized integration dictionary expected by team modules."""
        base = {
            "agent_id": self.agent_id,
            "name": self.name,
            "agent_type": self.agent_type.value,
            "current_position": self.position.to_dict(),
            "home_position": self.home_position.to_dict(),
            "speed_kmh": self.speed_kmh,
            "availability": self.availability,
            "assigned_fire_id": self.assigned_fire_id,
            "assigned_role": self.assigned_role,
            "mission_status": self.mission_status,
            "mission_progress_pct": round(self.mission_progress_pct, 1),
            "distance_remaining_km": round(self.distance_remaining_km, 3),
            "eta_min": round(self.eta_min, 2),
            "total_distance_km": round(self.total_distance_km, 3),
            "total_operating_min": round(self.total_operating_min, 1),
            "missions_completed": self.missions_completed,
            "capabilities": self.get_capabilities(),
            "has_water_suppression": self.has_water_suppression,
            "has_firebreak_capability": self.has_firebreak_capability,
            "has_monitoring_capability": self.has_monitoring_capability,
            "remaining_resources": self.get_remaining_resources(),
            "water_capacity": self.water_capacity,
            "remaining_water": round(self.remaining_water, 2),
            "fuel_capacity": self.fuel_capacity,
            "remaining_fuel": round(self.remaining_fuel, 2),
            "battery_capacity": self.battery_capacity,
            "remaining_battery": round(self.remaining_battery, 2),
            "is_simulated": self.is_simulated,
            "notes": self.notes,
        }
        base.update(self._type_specific_fields())
        return base

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(id={self.agent_id!r}, "
            f"status={self.availability!r}, fire={self.assigned_fire_id!r})"
        )


# ---------------------------------------------------------------------------
# Five Independent Agent Implementations
# ---------------------------------------------------------------------------


class GroundCrewAgent(BaseAgent):
    """Ground-level firefighting crew with backpack pumps and hand tools."""

    agent_type = AgentType.GROUND_CREW
    is_aerial = False
    has_water_suppression = True
    has_firebreak_capability = False
    has_monitoring_capability = False
    uses_water = True
    uses_fuel = False
    uses_battery = False

    def __init__(
        self,
        agent_id: str,
        name: str,
        latitude: float,
        longitude: float,
        speed_kmh: float = 6.5,
        crew_size: int = 10,
        water_capacity: float = 400.0,
        remaining_water: Optional[float] = None,
        water_use_rate_per_hour: float = 180.0,
        **kwargs: Any,
    ) -> None:
        self.crew_size = int(max(1, crew_size))
        super().__init__(
            agent_id=agent_id,
            name=name,
            latitude=latitude,
            longitude=longitude,
            speed_kmh=speed_kmh,
            water_capacity=water_capacity,
            remaining_water=remaining_water,
            water_use_rate_per_hour=water_use_rate_per_hour,
            **kwargs,
        )

    def get_capabilities(self) -> List[str]:
        return ["ground_firefighting", "water_suppression", "mop_up"]

    def check_capability(
        self,
        fire: FireIncident,
        role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
    ) -> Tuple[bool, float, str]:
        if role == AssignmentRole.MONITORING.value:
            return False, 0.0, "Ground crew is a suppression unit, not a dedicated aerial monitoring drone."
        if role == AssignmentRole.FIREBREAK_SUPPORT.value:
            return False, 0.0, "Ground crew cannot perform heavy mechanized firebreak clearing."
        if role == AssignmentRole.WATER_SUPPORT.value:
            return False, 0.0, "Ground crew carries limited backpack water and cannot serve as a tanker supply unit."
        # Primary suppression match depends on severity
        if fire.severity == "critical":
            return True, 0.65, f"Ground crew ({self.crew_size} firefighters) can perform ground attack but has limited water against critical fire."
        if fire.severity == "high":
            return True, 0.80, f"Ground crew ({self.crew_size} firefighters) is capable of high-severity ground containment."
        return True, 0.95, f"Ground crew ({self.crew_size} firefighters) is well-suited for {fire.severity} ground suppression."

    def check_accessibility(self, fire: FireIncident) -> Tuple[bool, float, str]:
        if fire.accessibility == "none" or fire.terrain_type == "air_only":
            return False, 0.0, f"Ground crew cannot reach air-only / no-access fire {fire.fire_id}."
        if fire.accessibility == "good":
            return True, 0.95, "Good ground access for foot crew deployment."
        if fire.accessibility == "moderate":
            return True, 0.82, "Moderate terrain access; navigable by foot crew."
        return True, 0.58, "Poor road access; foot crew can traverse slowly with elevated fatigue."

    def _type_specific_fields(self) -> Dict[str, Any]:
        return {"crew_size": self.crew_size}


class FireEngineAgent(BaseAgent):
    """Road-bound fire engine / water tanker supporting ground attack."""

    agent_type = AgentType.FIRE_ENGINE
    is_aerial = False
    has_water_suppression = True
    has_firebreak_capability = False
    has_monitoring_capability = False
    uses_water = True
    uses_fuel = True
    uses_battery = False

    def __init__(
        self,
        agent_id: str,
        name: str,
        latitude: float,
        longitude: float,
        speed_kmh: float = 55.0,
        water_capacity: float = 3500.0,
        remaining_water: Optional[float] = None,
        fuel_capacity: float = 160.0,
        remaining_fuel: Optional[float] = None,
        fuel_burn_rate_per_km: float = 0.42,
        fuel_burn_rate_per_hour: float = 14.0,
        water_use_rate_per_hour: float = 1500.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            latitude=latitude,
            longitude=longitude,
            speed_kmh=speed_kmh,
            water_capacity=water_capacity,
            remaining_water=remaining_water,
            fuel_capacity=fuel_capacity,
            remaining_fuel=remaining_fuel,
            fuel_burn_rate_per_km=fuel_burn_rate_per_km,
            fuel_burn_rate_per_hour=fuel_burn_rate_per_hour,
            water_use_rate_per_hour=water_use_rate_per_hour,
            **kwargs,
        )

    def get_capabilities(self) -> List[str]:
        return ["water_suppression", "water_supply", "ground_support", "road_response"]

    def check_capability(
        self,
        fire: FireIncident,
        role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
    ) -> Tuple[bool, float, str]:
        if role == AssignmentRole.MONITORING.value:
            return False, 0.0, "Fire engine cannot perform aerial reconnaissance."
        if role == AssignmentRole.FIREBREAK_SUPPORT.value:
            return False, 0.0, "Fire engine cannot clear mechanized firebreaks."
        if role == AssignmentRole.WATER_SUPPORT.value:
            return True, 0.98, f"Fire engine provides high-capacity water supply ({self.water_capacity:.0f} L tank)."
        if fire.severity == "low":
            return True, 0.85, "Fire engine exceeds requirements for low-severity fire (still eligible)."
        if fire.severity == "moderate":
            return True, 0.95, "Fire engine is strongly suited for moderate road-accessible fire."
        return True, 0.92, f"Fire engine provides high-volume water attack for {fire.severity} fire."

    def check_accessibility(self, fire: FireIncident) -> Tuple[bool, float, str]:
        if fire.accessibility in {"poor", "none"} or fire.terrain_type in {"air_only", "steep_ridge"}:
            return False, 0.0, f"Road-bound fire engine cannot access {fire.accessibility}-access / {fire.terrain_type} terrain."
        if fire.accessibility == "good":
            return True, 1.0, "Good road accessibility ideal for heavy fire engine."
        return True, 0.72, "Moderate dirt-track accessibility; fire engine can reach with reduced speed."


class HelicopterAgent(BaseAgent):
    """Aerial firefighting helicopter with Bambi-bucket and aviation fuel constraints."""

    agent_type = AgentType.HELICOPTER
    is_aerial = True
    has_water_suppression = True
    has_firebreak_capability = False
    has_monitoring_capability = False
    uses_water = True
    uses_fuel = True
    uses_battery = False

    def __init__(
        self,
        agent_id: str,
        name: str,
        latitude: float,
        longitude: float,
        speed_kmh: float = 180.0,
        water_capacity: float = 2200.0,
        remaining_water: Optional[float] = None,
        fuel_capacity: float = 850.0,
        remaining_fuel: Optional[float] = None,
        fuel_burn_rate_per_km: float = 1.6,
        fuel_burn_rate_per_hour: float = 240.0,
        water_use_rate_per_hour: float = 2200.0,
        min_reserve_ratio: float = 0.20,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            latitude=latitude,
            longitude=longitude,
            speed_kmh=speed_kmh,
            water_capacity=water_capacity,
            remaining_water=remaining_water,
            fuel_capacity=fuel_capacity,
            remaining_fuel=remaining_fuel,
            fuel_burn_rate_per_km=fuel_burn_rate_per_km,
            fuel_burn_rate_per_hour=fuel_burn_rate_per_hour,
            water_use_rate_per_hour=water_use_rate_per_hour,
            min_reserve_ratio=min_reserve_ratio,
            **kwargs,
        )

    def get_capabilities(self) -> List[str]:
        return ["aerial_firefighting", "water_drop", "remote_response", "water_suppression"]

    def check_capability(
        self,
        fire: FireIncident,
        role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
    ) -> Tuple[bool, float, str]:
        if role == AssignmentRole.FIREBREAK_SUPPORT.value:
            return False, 0.0, "Helicopter performs aerial water drops, not mechanical firebreak clearing."
        if role == AssignmentRole.MONITORING.value:
            return False, 0.0, "Helicopter is allocated for active water drops rather than continuous UAV surveillance."
        if role == AssignmentRole.WATER_SUPPORT.value:
            return False, 0.0, "Helicopter performs aerial drops rather than ground tanker replenishment."
        if fire.severity in {"critical", "high"} or fire.accessibility in {"poor", "none"}:
            return True, 1.0, f"Helicopter excels at rapid aerial drops for {fire.severity} / {fire.accessibility}-access fires."
        return True, 0.72, f"Helicopter is eligible for {fire.severity} fire, though ground units may be more economical."

    def check_accessibility(self, fire: FireIncident) -> Tuple[bool, float, str]:
        if fire.accessibility == "none" or fire.terrain_type == "air_only":
            return True, 1.0, "Aerial access bypasses complete lack of ground roads."
        if fire.accessibility == "poor":
            return True, 0.96, "Aerial access strongly outperforms ground units on poor-access terrain."
        if fire.accessibility == "moderate":
            return True, 0.88, "Clear aerial approach available."
        return True, 0.80, "Accessible by air (road-accessible fires can also be handled by engines)."


class BulldozerAgent(BaseAgent):
    """Heavy tracked bulldozer for firebreak creation (strictly NOT water-spraying)."""

    agent_type = AgentType.BULLDOZER
    is_aerial = False
    has_water_suppression = False
    has_firebreak_capability = True
    has_monitoring_capability = False
    uses_water = False
    uses_fuel = True
    uses_battery = False

    def __init__(
        self,
        agent_id: str,
        name: str,
        latitude: float,
        longitude: float,
        speed_kmh: float = 17.0,
        fuel_capacity: float = 310.0,
        remaining_fuel: Optional[float] = None,
        clearing_capacity_ha_hr: float = 2.0,
        fuel_burn_rate_per_km: float = 1.4,
        fuel_burn_rate_per_hour: float = 32.0,
        **kwargs: Any,
    ) -> None:
        self.clearing_capacity_ha_hr = float(max(0.1, clearing_capacity_ha_hr))
        # Explicitly enforce zero water capacity
        kwargs.pop("water_capacity", None)
        kwargs.pop("remaining_water", None)
        super().__init__(
            agent_id=agent_id,
            name=name,
            latitude=latitude,
            longitude=longitude,
            speed_kmh=speed_kmh,
            water_capacity=0.0,
            remaining_water=0.0,
            fuel_capacity=fuel_capacity,
            remaining_fuel=remaining_fuel,
            fuel_burn_rate_per_km=fuel_burn_rate_per_km,
            fuel_burn_rate_per_hour=fuel_burn_rate_per_hour,
            **kwargs,
        )

    def get_capabilities(self) -> List[str]:
        return ["firebreak_creation", "vegetation_clearing", "containment_support"]

    def check_capability(
        self,
        fire: FireIncident,
        role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
    ) -> Tuple[bool, float, str]:
        if role == AssignmentRole.PRIMARY_SUPPRESSION.value:
            return False, 0.0, "Bulldozer creates firebreaks and clears vegetation; it is NOT a water-spraying suppression agent."
        if role == AssignmentRole.WATER_SUPPORT.value:
            return False, 0.0, "Bulldozer carries no water tank."
        if role == AssignmentRole.MONITORING.value:
            return False, 0.0, "Bulldozer cannot perform aerial fire monitoring."
        # Firebreak support
        if fire.spread_rate >= 1.8 or fire.severity in {"high", "critical"}:
            return True, 0.96, f"Bulldozer ({self.clearing_capacity_ha_hr:.1f} ha/hr) is highly effective for firebreak containment on fast-spreading fire."
        return True, 0.78, f"Bulldozer ({self.clearing_capacity_ha_hr:.1f} ha/hr) can construct preventive containment lines."

    def check_accessibility(self, fire: FireIncident) -> Tuple[bool, float, str]:
        blocked_terrains = {"air_only", "steep_ridge", "steep_rocky", "water_body", "extreme_slope"}
        if fire.accessibility == "none" or fire.terrain_type in blocked_terrains:
            return False, 0.0, f"Bulldozer cannot safely operate on {fire.terrain_type} / {fire.accessibility}-access terrain."
        if fire.accessibility == "poor":
            return False, 0.0, "Poor accessibility prevents safe heavy bulldozer transport."
        if fire.accessibility == "good":
            return True, 0.92, "Suitable terrain and access for bulldozer line clearing."
        return True, 0.78, "Moderate terrain access; bulldozer can cut flanking firebreaks."

    def _type_specific_fields(self) -> Dict[str, Any]:
        return {"clearing_capacity_ha_hr": self.clearing_capacity_ha_hr}


class DroneAgent(BaseAgent):
    """Autonomous reconnaissance drone for monitoring, hotspots, and perimeter updates."""

    agent_type = AgentType.DRONE
    is_aerial = True
    has_water_suppression = False
    has_firebreak_capability = False
    has_monitoring_capability = True
    uses_water = False
    uses_fuel = False
    uses_battery = True

    def __init__(
        self,
        agent_id: str,
        name: str,
        latitude: float,
        longitude: float,
        speed_kmh: float = 70.0,
        sensor_payload_kg: float = 4.2,
        battery_capacity: float = 100.0,
        remaining_battery: Optional[float] = None,
        battery_use_rate_per_km: float = 1.8,
        battery_use_rate_per_hour: float = 42.0,
        min_reserve_ratio: float = 0.20,
        **kwargs: Any,
    ) -> None:
        self.sensor_payload_kg = float(max(0.1, sensor_payload_kg))
        kwargs.pop("water_capacity", None)
        kwargs.pop("remaining_water", None)
        kwargs.pop("fuel_capacity", None)
        kwargs.pop("remaining_fuel", None)
        super().__init__(
            agent_id=agent_id,
            name=name,
            latitude=latitude,
            longitude=longitude,
            speed_kmh=speed_kmh,
            water_capacity=0.0,
            remaining_water=0.0,
            fuel_capacity=0.0,
            remaining_fuel=0.0,
            battery_capacity=battery_capacity,
            remaining_battery=remaining_battery,
            battery_use_rate_per_km=battery_use_rate_per_km,
            battery_use_rate_per_hour=battery_use_rate_per_hour,
            min_reserve_ratio=min_reserve_ratio,
            **kwargs,
        )

    def get_capabilities(self) -> List[str]:
        return ["surveillance", "hotspot_detection", "perimeter_monitoring", "reconnaissance"]

    def check_capability(
        self,
        fire: FireIncident,
        role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
    ) -> Tuple[bool, float, str]:
        if role != AssignmentRole.MONITORING.value:
            return False, 0.0, "Drone is a monitoring/reconnaissance UAV, NOT a water-suppression or firebreak agent."
        if fire.severity in {"critical", "high"}:
            return True, 1.0, f"Drone ({self.sensor_payload_kg:.1f} kg thermal payload) is ideal for continuous hotspot & perimeter tracking on {fire.severity} fire."
        return True, 0.85, f"Drone ({self.sensor_payload_kg:.1f} kg payload) can monitor fire progression."

    def check_accessibility(self, fire: FireIncident) -> Tuple[bool, float, str]:
        if fire.accessibility in {"none", "poor"}:
            return True, 1.0, "UAV freely monitors remote/inaccessible terrain."
        return True, 0.92, "Clear airspace for UAV reconnaissance."

    def _type_specific_fields(self) -> Dict[str, Any]:
        return {"sensor_payload_kg": self.sensor_payload_kg}


# ---------------------------------------------------------------------------
# Factory & Integration Helpers
# ---------------------------------------------------------------------------

AGENT_CLASS_MAP = {
    AgentType.GROUND_CREW.value: GroundCrewAgent,
    AgentType.FIRE_ENGINE.value: FireEngineAgent,
    AgentType.HELICOPTER.value: HelicopterAgent,
    AgentType.BULLDOZER.value: BulldozerAgent,
    AgentType.DRONE.value: DroneAgent,
}


def _to_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        num = float(val)
        return default if math.isnan(num) else num
    except (TypeError, ValueError):
        return default


def _to_opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        num = float(val)
        return None if math.isnan(num) else num
    except (TypeError, ValueError):
        return None


def create_agent_from_dict(record: Mapping[str, Any], is_simulated: bool = True) -> BaseAgent:
    """Instantiate the appropriate agent subclass from a dictionary record."""
    raw_type = str(record.get("agent_type", "")).strip().lower()
    if raw_type not in AGENT_CLASS_MAP:
        raise ValueError(
            f"Unsupported agent_type {raw_type!r}. Expected one of: {', '.join(sorted(AGENT_CLASS_MAP))}"
        )
    common: Dict[str, Any] = {
        "agent_id": str(record["agent_id"]).strip(),
        "name": str(record.get("name") or record["agent_id"]).strip(),
        "latitude": _to_float(record["latitude"]),
        "longitude": _to_float(record["longitude"]),
        "speed_kmh": _to_float(record.get("speed_kmh"), 20.0),
        "is_simulated": bool(record.get("is_simulated", is_simulated)),
        "notes": str(record.get("notes") or ""),
    }

    if raw_type == AgentType.GROUND_CREW.value:
        common["crew_size"] = int(_to_float(record.get("crew_size"), 10))
        common["water_capacity"] = _to_float(record.get("water_capacity"), 400.0)
        common["remaining_water"] = _to_opt_float(record.get("remaining_water"))
    elif raw_type == AgentType.FIRE_ENGINE.value:
        common["water_capacity"] = _to_float(record.get("water_capacity"), 3500.0)
        common["remaining_water"] = _to_opt_float(record.get("remaining_water"))
        common["fuel_capacity"] = _to_float(record.get("fuel_capacity"), 160.0)
        common["remaining_fuel"] = _to_opt_float(record.get("remaining_fuel"))
    elif raw_type == AgentType.HELICOPTER.value:
        common["water_capacity"] = _to_float(record.get("water_capacity"), 2200.0)
        common["remaining_water"] = _to_opt_float(record.get("remaining_water"))
        common["fuel_capacity"] = _to_float(record.get("fuel_capacity"), 850.0)
        common["remaining_fuel"] = _to_opt_float(record.get("remaining_fuel"))
    elif raw_type == AgentType.BULLDOZER.value:
        common["fuel_capacity"] = _to_float(record.get("fuel_capacity"), 310.0)
        common["remaining_fuel"] = _to_opt_float(record.get("remaining_fuel"))
        common["clearing_capacity_ha_hr"] = _to_float(record.get("clearing_capacity_ha_hr"), 2.0)
    elif raw_type == AgentType.DRONE.value:
        common["battery_capacity"] = _to_float(record.get("battery_capacity"), 100.0)
        common["remaining_battery"] = _to_opt_float(record.get("remaining_battery"))
        common["sensor_payload_kg"] = _to_float(record.get("sensor_payload_kg"), 4.2)

    return AGENT_CLASS_MAP[raw_type](**common)


def create_agents(
    records: Optional[Sequence[Mapping[str, Any]]] = None,
    csv_path: Optional[Union[str, Path]] = None,
    is_simulated: bool = True,
) -> List[BaseAgent]:
    """Create the multi-agent fleet from records, a CSV file, or bundled sample data.

    Public integration entry point required by Member 4 specification.
    """
    if records is not None:
        return [create_agent_from_dict(r, is_simulated=is_simulated) for r in records]

    path = Path(csv_path) if csv_path is not None else DEFAULT_AGENTS_CSV
    if not path.exists():
        raise FileNotFoundError(f"Agent CSV file not found: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return [create_agent_from_dict(row, is_simulated=is_simulated) for row in reader]


def get_available_agents(
    agents: Iterable[BaseAgent],
    agent_type: Optional[str] = None,
    require_water_suppression: bool = False,
    require_firebreak: bool = False,
    require_monitoring: bool = False,
) -> List[BaseAgent]:
    """Return currently available, unassigned agents matching optional capability filters."""
    result: List[BaseAgent] = []
    type_filter = agent_type.strip().lower() if agent_type else None
    for agent in agents:
        if not agent.is_available:
            continue
        if type_filter and agent.agent_type.value != type_filter:
            continue
        if require_water_suppression and not agent.has_water_suppression:
            continue
        if require_firebreak and not agent.has_firebreak_capability:
            continue
        if require_monitoring and not agent.has_monitoring_capability:
            continue
        result.append(agent)
    return result
