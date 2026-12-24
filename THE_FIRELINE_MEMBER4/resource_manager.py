"""Resource management, mission feasibility checks, alerts, and replenishment
for THE FIRELINE - Member 4.

Explicit equations tracked for every agent:
    Remaining Water   = Initial Water   - Consumed Water
    Remaining Fuel    = Initial Fuel    - Consumed Fuel
    Remaining Battery = Initial Battery - Consumed Battery

All consumption rates and alert thresholds are configurable and auditable.
No Streamlit dependency.
"""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from agents import BaseAgent, calculate_distance, estimate_travel_metrics
from models import (
    BaseLocation,
    FireIncident,
    ResourceAlert,
    ResourceEvent,
    SimulationConfig,
    utc_now_iso,
)

_EVENT_COUNTER = itertools.count(1)
_ALERT_COUNTER = itertools.count(1)


def _next_event_id() -> str:
    return f"RES-{next(_EVENT_COUNTER):05d}"


def _next_alert_id() -> str:
    return f"ALT-{next(_ALERT_COUNTER):04d}"


# ---------------------------------------------------------------------------
# Pure Functional Resource Update (Public Integration Function)
# ---------------------------------------------------------------------------


def update_agent_resources(
    agent: BaseAgent,
    water_consumed: float = 0.0,
    fuel_consumed: float = 0.0,
    battery_consumed: float = 0.0,
    allow_clamp: bool = False,
    reason: str = "manual_update",
    manager: Optional["ResourceManager"] = None,
) -> Dict[str, Any]:
    """Update an agent's water, fuel, and/or battery using explicit subtraction.

    Raises ValueError if requested consumption exceeds remaining resources and
    ``allow_clamp`` is False. Returns a structured update summary dictionary.
    """
    water_consumed = float(max(0.0, water_consumed))
    fuel_consumed = float(max(0.0, fuel_consumed))
    battery_consumed = float(max(0.0, battery_consumed))

    if not allow_clamp:
        if agent.uses_water and water_consumed > agent.remaining_water + 1e-9:
            raise ValueError(
                f"{agent.agent_id} insufficient water: need {water_consumed:.1f} L, "
                f"have {agent.remaining_water:.1f} L."
            )
        if agent.uses_fuel and fuel_consumed > agent.remaining_fuel + 1e-9:
            raise ValueError(
                f"{agent.agent_id} insufficient fuel: need {fuel_consumed:.1f} L, "
                f"have {agent.remaining_fuel:.1f} L."
            )
        if agent.uses_battery and battery_consumed > agent.remaining_battery + 1e-9:
            raise ValueError(
                f"{agent.agent_id} insufficient battery: need {battery_consumed:.1f}%, "
                f"have {agent.remaining_battery:.1f}%."
            )

    applied: Dict[str, float] = {}

    if agent.uses_water and water_consumed > 0.0:
        before = agent.remaining_water
        actual = min(before, water_consumed) if allow_clamp else water_consumed
        agent.remaining_water = max(0.0, before - actual)
        applied["water_consumed"] = round(actual, 3)
        if manager is not None:
            manager.record_event(
                agent, "water", "consume", -actual, before, agent.remaining_water, agent.water_capacity, reason
            )

    if agent.uses_fuel and fuel_consumed > 0.0:
        before = agent.remaining_fuel
        actual = min(before, fuel_consumed) if allow_clamp else fuel_consumed
        agent.remaining_fuel = max(0.0, before - actual)
        applied["fuel_consumed"] = round(actual, 3)
        if manager is not None:
            manager.record_event(
                agent, "fuel", "consume", -actual, before, agent.remaining_fuel, agent.fuel_capacity, reason
            )

    if agent.uses_battery and battery_consumed > 0.0:
        before = agent.remaining_battery
        actual = min(before, battery_consumed) if allow_clamp else battery_consumed
        agent.remaining_battery = max(0.0, before - actual)
        applied["battery_consumed"] = round(actual, 3)
        if manager is not None:
            manager.record_event(
                agent, "battery", "consume", -actual, before, agent.remaining_battery, agent.battery_capacity, reason
            )

    return {
        "agent_id": agent.agent_id,
        "applied": applied,
        "remaining_resources": agent.get_remaining_resources(),
        "timestamp": utc_now_iso(),
    }


# ---------------------------------------------------------------------------
# Mission Feasibility & Return-Resource Estimation
# ---------------------------------------------------------------------------


def nearest_base_distance_km(
    latitude: float,
    longitude: float,
    bases: Optional[List[BaseLocation]] = None,
) -> Tuple[float, Optional[BaseLocation]]:
    """Return distance (km) and nearest staging base for safe return calculations."""
    if not bases:
        return 0.0, None
    best_dist = float("inf")
    best_base: Optional[BaseLocation] = None
    for base in bases:
        d = calculate_distance(latitude, longitude, base.latitude, base.longitude)
        if d < best_dist:
            best_dist = d
            best_base = base
    return best_dist, best_base


def evaluate_mission_feasibility(
    agent: BaseAgent,
    fire: FireIncident,
    config: Optional[SimulationConfig] = None,
) -> Tuple[bool, float, str, Dict[str, Any]]:
    """Check whether an agent has sufficient water, fuel, and/or battery for the
    outbound trip, active operation window, and safe return to base.

    Returns ``(is_feasible, resource_suitability_score_0_to_1, explanation, details)``.
    """
    cfg = config or SimulationConfig()
    travel = estimate_travel_metrics(agent, fire, road_distance_multiplier=cfg.road_distance_multiplier)
    outbound_km = float(travel.get("effective_travel_km", travel["distance_km"]))

    if cfg.bases:
        return_km_raw, return_base = nearest_base_distance_km(fire.latitude, fire.longitude, cfg.bases)
        return_km = return_km_raw if agent.is_aerial else return_km_raw * cfg.road_distance_multiplier
    else:
        return_km = outbound_km
        return_base = None

    op_hours = max(0.25, float(cfg.estimated_operation_hours))
    details: Dict[str, Any] = {
        "outbound_km": round(outbound_km, 2),
        "return_km": round(return_km, 2),
        "return_base_id": return_base.base_id if return_base else None,
        "estimated_op_hours": op_hours,
        "checks": {},
    }

    ratios: List[float] = []
    failures: List[str] = []

    if agent.uses_water and agent.water_capacity > 0:
        min_water_needed = min(agent.water_capacity * 0.20, agent.water_use_rate_per_hour * min(op_hours, 0.5))
        pct = (agent.remaining_water / agent.water_capacity) * 100.0
        details["checks"]["water"] = {
            "remaining": round(agent.remaining_water, 1),
            "required_min": round(min_water_needed, 1),
            "pct": round(pct, 1),
        }
        if agent.remaining_water < max(1.0, min_water_needed):
            failures.append(
                f"insufficient water ({agent.remaining_water:.0f} L remaining, need >= {min_water_needed:.0f} L)"
            )
        ratios.append(min(1.0, agent.remaining_water / agent.water_capacity))

    if agent.uses_fuel and agent.fuel_capacity > 0:
        travel_fuel = (outbound_km + return_km) * agent.fuel_burn_rate_per_km
        op_fuel = op_hours * agent.fuel_burn_rate_per_hour
        reserve = agent.fuel_capacity * max(agent.min_reserve_ratio, cfg.return_reserve_ratio)
        required_fuel = travel_fuel + op_fuel
        total_with_reserve = required_fuel + reserve
        pct = (agent.remaining_fuel / agent.fuel_capacity) * 100.0
        details["checks"]["fuel"] = {
            "remaining": round(agent.remaining_fuel, 1),
            "travel_roundtrip": round(travel_fuel, 1),
            "operation_est": round(op_fuel, 1),
            "reserve": round(reserve, 1),
            "required_with_reserve": round(total_with_reserve, 1),
            "pct": round(pct, 1),
        }
        if agent.remaining_fuel < total_with_reserve:
            failures.append(
                f"insufficient fuel for mission + safe return ({agent.remaining_fuel:.1f} L remaining, "
                f"need >= {total_with_reserve:.1f} L incl. reserve)"
            )
        # Headroom score normalized against capacity
        ratios.append(min(1.0, max(0.0, (agent.remaining_fuel - reserve) / max(1.0, agent.fuel_capacity - reserve))))

    if agent.uses_battery and agent.battery_capacity > 0:
        travel_bat = (outbound_km + return_km) * agent.battery_use_rate_per_km
        op_bat = op_hours * agent.battery_use_rate_per_hour
        reserve_bat = agent.battery_capacity * max(agent.min_reserve_ratio, cfg.return_reserve_ratio)
        total_bat = travel_bat + op_bat + reserve_bat
        pct = (agent.remaining_battery / agent.battery_capacity) * 100.0
        details["checks"]["battery"] = {
            "remaining": round(agent.remaining_battery, 1),
            "travel_roundtrip": round(travel_bat, 1),
            "operation_est": round(op_bat, 1),
            "reserve": round(reserve_bat, 1),
            "required_with_reserve": round(total_bat, 1),
            "pct": round(pct, 1),
        }
        if agent.remaining_battery < total_bat:
            failures.append(
                f"insufficient battery for round-trip + recon ({agent.remaining_battery:.1f}% remaining, "
                f"need >= {total_bat:.1f}% incl. reserve)"
            )
        ratios.append(min(1.0, max(0.0, (agent.remaining_battery - reserve_bat) / max(1.0, agent.battery_capacity - reserve_bat))))

    if failures:
        return False, 0.0, "; ".join(failures), details

    score = sum(ratios) / len(ratios) if ratios else 0.5
    parts = []
    if agent.uses_water:
        parts.append(f"water {agent.remaining_water:.0f}/{agent.water_capacity:.0f} L")
    if agent.uses_fuel:
        parts.append(f"fuel {agent.remaining_fuel:.1f}/{agent.fuel_capacity:.0f} L")
    if agent.uses_battery:
        parts.append(f"battery {agent.remaining_battery:.1f}%")
    return True, round(score, 4), f"Feasible with safe return reserve ({', '.join(parts)}).", details


# ---------------------------------------------------------------------------
# Resource Manager Class
# ---------------------------------------------------------------------------


class ResourceManager:
    """Tracks fleet consumption, low-resource alerts, replenishment, and history."""

    def __init__(
        self,
        warning_threshold_pct: float = 25.0,
        critical_threshold_pct: float = 12.0,
    ) -> None:
        self.warning_threshold_pct = float(warning_threshold_pct)
        self.critical_threshold_pct = float(critical_threshold_pct)
        self.history: List[ResourceEvent] = []
        self.alerts: List[ResourceAlert] = []

    def record_event(
        self,
        agent: BaseAgent,
        resource_type: str,
        event_type: str,
        delta: float,
        before: float,
        after: float,
        capacity: float,
        reason: str,
    ) -> ResourceEvent:
        evt = ResourceEvent(
            event_id=_next_event_id(),
            agent_id=agent.agent_id,
            agent_type=agent.agent_type.value,
            resource_type=resource_type,
            event_type=event_type,
            delta=round(delta, 3),
            before=round(before, 3),
            after=round(after, 3),
            capacity=round(capacity, 3),
            reason=reason,
        )
        self.history.append(evt)
        return evt

    def consume_for_travel(
        self,
        agent: BaseAgent,
        distance_km: float,
        reason: str = "travel",
    ) -> Dict[str, Any]:
        """Deduct fuel or battery consumed while traveling ``distance_km``."""
        fuel_used = distance_km * agent.fuel_burn_rate_per_km if agent.uses_fuel else 0.0
        bat_used = distance_km * agent.battery_use_rate_per_km if agent.uses_battery else 0.0
        return update_agent_resources(
            agent,
            fuel_consumed=fuel_used,
            battery_consumed=bat_used,
            allow_clamp=True,
            reason=f"{reason} ({distance_km:.2f} km)",
            manager=self,
        )

    def consume_for_operation(
        self,
        agent: BaseAgent,
        duration_min: float,
        reason: str = "mission_operation",
    ) -> Dict[str, Any]:
        """Deduct water, fuel, and/or battery for ``duration_min`` of active operations."""
        hours = max(0.0, duration_min) / 60.0
        water_used = hours * agent.water_use_rate_per_hour if agent.uses_water else 0.0
        fuel_used = hours * agent.fuel_burn_rate_per_hour if agent.uses_fuel else 0.0
        bat_used = hours * agent.battery_use_rate_per_hour if agent.uses_battery else 0.0
        return update_agent_resources(
            agent,
            water_consumed=water_used,
            fuel_consumed=fuel_used,
            battery_consumed=bat_used,
            allow_clamp=True,
            reason=f"{reason} ({duration_min:.1f} min)",
            manager=self,
        )

    def refill_water(
        self,
        agent: BaseAgent,
        amount: Optional[float] = None,
        reason: str = "depot_water_refill",
    ) -> float:
        """Refill agent water tank (full if ``amount`` is None). Returns litres added."""
        if not agent.uses_water or agent.water_capacity <= 0:
            return 0.0
        before = agent.remaining_water
        target = agent.water_capacity if amount is None else min(agent.water_capacity, before + max(0.0, amount))
        agent.remaining_water = target
        added = target - before
        if added > 1e-6:
            self.record_event(agent, "water", "refill", added, before, target, agent.water_capacity, reason)
        return round(added, 2)

    def refuel(
        self,
        agent: BaseAgent,
        amount: Optional[float] = None,
        reason: str = "depot_refuel",
    ) -> float:
        """Refuel agent tank (full if ``amount`` is None). Returns litres added."""
        if not agent.uses_fuel or agent.fuel_capacity <= 0:
            return 0.0
        before = agent.remaining_fuel
        target = agent.fuel_capacity if amount is None else min(agent.fuel_capacity, before + max(0.0, amount))
        agent.remaining_fuel = target
        added = target - before
        if added > 1e-6:
            self.record_event(agent, "fuel", "refuel", added, before, target, agent.fuel_capacity, reason)
        return round(added, 2)

    def recharge_battery(
        self,
        agent: BaseAgent,
        amount: Optional[float] = None,
        reason: str = "depot_recharge",
    ) -> float:
        """Recharge drone battery (full if ``amount`` is None). Returns % added."""
        if not agent.uses_battery or agent.battery_capacity <= 0:
            return 0.0
        before = agent.remaining_battery
        target = agent.battery_capacity if amount is None else min(agent.battery_capacity, before + max(0.0, amount))
        agent.remaining_battery = target
        added = target - before
        if added > 1e-6:
            self.record_event(agent, "battery", "recharge", added, before, target, agent.battery_capacity, reason)
        return round(added, 2)

    def replenish_all(self, agent: BaseAgent, reason: str = "full_depot_turnaround") -> Dict[str, float]:
        """Fully replenish every applicable resource on ``agent``."""
        return {
            "water_added": self.refill_water(agent, reason=reason),
            "fuel_added": self.refuel(agent, reason=reason),
            "battery_added": self.recharge_battery(agent, reason=reason),
        }

    def check_low_resource_alerts(self, agents: List[BaseAgent]) -> List[ResourceAlert]:
        """Evaluate all agents against configurable low-resource thresholds."""
        current_alerts: List[ResourceAlert] = []
        for agent in agents:
            resources = agent.get_remaining_resources()
            for r_type, info in resources.items():
                if not info["applicable"]:
                    continue
                pct = float(info["pct"])
                if pct <= self.critical_threshold_pct:
                    level = "critical"
                elif pct <= self.warning_threshold_pct:
                    level = "warning"
                else:
                    continue
                current_alerts.append(
                    ResourceAlert(
                        alert_id=_next_alert_id(),
                        agent_id=agent.agent_id,
                        agent_type=agent.agent_type.value,
                        resource_type=r_type,
                        remaining=float(info["remaining"]),
                        capacity=float(info["capacity"]),
                        remaining_pct=pct,
                        level=level,
                        message=(
                            f"{agent.agent_id} ({agent.agent_type.value}) {r_type} is "
                            f"{level.upper()}: {info['remaining']:.1f}/{info['capacity']:.1f} "
                            f"{info['unit']} ({pct:.1f}%)."
                        ),
                    )
                )
        self.alerts = current_alerts
        return current_alerts

    def get_totals_consumed(self) -> Dict[str, float]:
        """Aggregate total water (L), fuel (L), and battery (%) consumed across history."""
        water = 0.0
        fuel = 0.0
        battery = 0.0
        for evt in self.history:
            if evt.event_type != "consume":
                continue
            amount = abs(evt.delta)
            if evt.resource_type == "water":
                water += amount
            elif evt.resource_type == "fuel":
                fuel += amount
            elif evt.resource_type == "battery":
                battery += amount
        return {
            "total_water_consumed_l": round(water, 2),
            "total_fuel_consumed_l": round(fuel, 2),
            "total_battery_consumed_pct": round(battery, 2),
        }

    def get_history_df(self) -> pd.DataFrame:
        """Return resource event history as a Pandas DataFrame."""
        if not self.history:
            return pd.DataFrame(
                columns=[
                    "event_id",
                    "agent_id",
                    "agent_type",
                    "resource_type",
                    "event_type",
                    "delta",
                    "before",
                    "after",
                    "capacity",
                    "reason",
                    "timestamp",
                ]
            )
        return pd.DataFrame([e.to_dict() for e in self.history])

    def get_fleet_summary(self, agents: List[BaseAgent]) -> Dict[str, Any]:
        """Compute fleet-wide remaining vs total resource ratios."""
        water_rem = sum(a.remaining_water for a in agents if a.uses_water)
        water_cap = sum(a.water_capacity for a in agents if a.uses_water)
        fuel_rem = sum(a.remaining_fuel for a in agents if a.uses_fuel)
        fuel_cap = sum(a.fuel_capacity for a in agents if a.uses_fuel)
        bat_agents = [a for a in agents if a.uses_battery]
        bat_avg = (
            sum((a.remaining_battery / a.battery_capacity) * 100.0 for a in bat_agents if a.battery_capacity > 0)
            / len(bat_agents)
            if bat_agents
            else 0.0
        )
        return {
            "water_remaining_l": round(water_rem, 1),
            "water_capacity_l": round(water_cap, 1),
            "water_pct": round((water_rem / water_cap) * 100.0, 1) if water_cap > 0 else 0.0,
            "fuel_remaining_l": round(fuel_rem, 1),
            "fuel_capacity_l": round(fuel_cap, 1),
            "fuel_pct": round((fuel_rem / fuel_cap) * 100.0, 1) if fuel_cap > 0 else 0.0,
            "avg_drone_battery_pct": round(bat_avg, 1),
            "alerts_count": len(self.check_low_resource_alerts(agents)),
        }
