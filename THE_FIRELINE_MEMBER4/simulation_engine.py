"""Stepwise simulation engine & Incident Commander control layer for
THE FIRELINE - Member 4.

Implements the closed feedback loop:
    Fire Information -> Risk Assessment -> Agent Deployment -> Mission Execution
    -> Updated Fire Conditions -> Optimizer Reassessment

IMPORTANT: Fire growth, intensity decay, and containment progression use
configurable, illustrative rules for coordination testing. This module is NOT
a validated physical wildfire combustion or spread model.
"""

from __future__ import annotations

import copy
import csv
import itertools
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

from agents import BaseAgent, calculate_distance, create_agents, interpolate_position
from models import (
    AssignmentRole,
    AvailabilityStatus,
    BaseLocation,
    DecisionStatus,
    DeploymentDecision,
    FireIncident,
    FireStatus,
    GeoPosition,
    MissionLogEntry,
    MissionStatus,
    OptimizationWeights,
    ReallocationRecommendation,
    SimulationConfig,
    fire_from_dict,
    utc_now_iso,
)
from optimizer import (
    calculate_fire_priority,
    nearest_deployment,
    optimized_deployment,
    random_deployment,
    reallocate_agents,
)
from resource_manager import ResourceManager, evaluate_mission_feasibility, nearest_base_distance_km

DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_FIRES_CSV = DEFAULT_DATA_DIR / "sample_fires.csv"

_LOG_COUNTER = itertools.count(1)
_MANUAL_COUNTER = itertools.count(1)


def _next_log_id() -> str:
    return f"LOG-{next(_LOG_COUNTER):05d}"


def load_fires_from_csv(csv_path: Optional[Union[str, Path]] = None, is_simulated: bool = True) -> List[FireIncident]:
    """Load FireIncident objects from a CSV file (defaults to bundled sample data)."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_FIRES_CSV
    if not path.exists():
        raise FileNotFoundError(f"Fire CSV file not found: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        return [fire_from_dict(row, is_simulated=is_simulated) for row in reader]


def build_scenario_fires(scenario_name: str = "Standard Multi-Fire") -> List[FireIncident]:
    """Return predefined explicitly-simulated wildfire scenarios for demonstration."""
    base_fires = load_fires_from_csv(DEFAULT_FIRES_CSV, is_simulated=True)

    if scenario_name == "Extreme Wind Escalation":
        for f in base_fires:
            f.wind_speed = round(f.wind_speed * 1.45, 1)
            f.spread_rate = round(f.spread_rate * 1.35, 2)
            f.fire_intensity = min(100.0, round(f.fire_intensity * 1.12, 1))
            if f.severity == "moderate":
                f.severity = "high"
            f.notes = f"[SIMULATED - Extreme Wind] {f.notes}"
        return base_fires

    if scenario_name == "Remote Terrain Surge":
        for f in base_fires:
            if f.fire_id in {"F02", "F05"}:
                f.accessibility = "poor"
                f.terrain_type = "steep_ridge"
                f.road_distance_km = None
            f.notes = f"[SIMULATED - Remote Surge] {f.notes}"
        base_fires.append(
            fire_from_dict(
                {
                    "fire_id": "F08",
                    "latitude": 11.4740,
                    "longitude": 76.6650,
                    "severity": "critical",
                    "fire_intensity": 92.0,
                    "fire_area": 30.0,
                    "spread_rate": 3.0,
                    "wind_speed": 38.0,
                    "wind_direction": "NE",
                    "accessibility": "none",
                    "terrain_type": "air_only",
                    "risk_score": 0.91,
                    "predicted_spread": 48.0,
                    "vulnerable_assets": 0.88,
                    "notes": "SIMULATED: Sudden remote lightning-ignited ridge fire",
                },
                is_simulated=True,
            )
        )
        return base_fires

    return base_fires


class WildfireCoordinationSimulator:
    """Discrete-time coordinator managing fires, fleet, resources, and decisions."""

    def __init__(
        self,
        fires: Optional[Sequence[Union[FireIncident, Mapping[str, Any]]]] = None,
        agents: Optional[Sequence[BaseAgent]] = None,
        strategy: str = "optimized",
        weights: Optional[OptimizationWeights] = None,
        config: Optional[SimulationConfig] = None,
        seed: int = 42,
        auto_deploy: bool = False,
        assign_support_roles: bool = True,
        scenario_name: str = "Standard Multi-Fire",
    ) -> None:
        self.scenario_name = scenario_name
        self.config = config or SimulationConfig()
        self.weights = (weights or OptimizationWeights()).normalized()
        self.strategy = strategy.lower()
        self.seed = int(seed)
        self.auto_deploy = auto_deploy
        self.assign_support_roles = assign_support_roles

        if fires is None:
            self.fires: List[FireIncident] = build_scenario_fires(scenario_name)
        else:
            self.fires = [
                copy.deepcopy(f) if isinstance(f, FireIncident) else fire_from_dict(f, is_simulated=False)
                for f in fires
            ]

        self.agents: List[BaseAgent] = (
            [a.clone() for a in agents] if agents is not None else create_agents()
        )
        self.initial_fires = [copy.deepcopy(f) for f in self.fires]
        self.initial_agents = [a.clone() for a in self.agents]

        self.resource_manager = ResourceManager(
            warning_threshold_pct=self.config.low_resource_warning_pct,
            critical_threshold_pct=self.config.low_resource_critical_pct,
        )
        self.decisions: List[DeploymentDecision] = []
        self.pending_decisions: List[DeploymentDecision] = []
        self.reallocation_queue: List[ReallocationRecommendation] = []
        self.mission_log: List[MissionLogEntry] = []
        self.timeline: List[Dict[str, Any]] = []

        self.elapsed_min: float = 0.0
        self.step_count: int = 0
        self.paused: bool = False

        # Tracking metrics for strategy comparisons
        self.response_times_min: Dict[str, float] = {}
        self.high_risk_response_times_min: Dict[str, float] = {}
        self.containment_times_min: Dict[str, float] = {}
        self.high_risk_fire_ids: set[str] = {
            f.fire_id for f in self.fires if f.severity in {"critical", "high"}
        }
        self._agent_busy_steps: Dict[str, int] = {a.agent_id: 0 for a in self.agents}

        self.log("system", f"Simulator initialized ({scenario_name}) with {len(self.fires)} fire(s) and {len(self.agents)} agent(s).")
        self._record_timeline_point()

        if self.auto_deploy:
            self.dispatch_unserved_fires(strategy=self.strategy, apply_immediately=True)

    # ------------------------------------------------------------------
    # Logging & Helpers
    # ------------------------------------------------------------------

    def log(
        self,
        category: str,
        message: str,
        fire_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        is_manual_override: bool = False,
    ) -> MissionLogEntry:
        entry = MissionLogEntry(
            entry_id=_next_log_id(),
            sim_time_min=round(self.elapsed_min, 1),
            category=category,
            message=message,
            fire_id=fire_id,
            agent_id=agent_id,
            is_manual_override=is_manual_override,
        )
        self.mission_log.append(entry)
        return entry

    def get_fire(self, fire_id: str) -> Optional[FireIncident]:
        return next((f for f in self.fires if f.fire_id == fire_id), None)

    def get_agent(self, agent_id: str) -> Optional[BaseAgent]:
        return next((a for a in self.agents if a.agent_id == agent_id), None)

    def _nearest_base(self, agent: BaseAgent) -> BaseLocation:
        _, base = nearest_base_distance_km(agent.position.latitude, agent.position.longitude, self.config.bases)
        if base is not None:
            return base
        return BaseLocation("HOME", "Home Position", agent.home_position.latitude, agent.home_position.longitude)

    # ------------------------------------------------------------------
    # Deployment & Recommendations (Human-in-the-Loop + Autonomous)
    # ------------------------------------------------------------------

    def dispatch_unserved_fires(
        self,
        strategy: Optional[str] = None,
        apply_immediately: bool = True,
    ) -> List[DeploymentDecision]:
        """Generate deployment decisions for currently unserved active fires."""
        strat = (strategy or self.strategy).lower()
        already_primary = {
            a.assigned_fire_id
            for a in self.agents
            if a.assigned_fire_id is not None and a.assigned_role == AssignmentRole.PRIMARY_SUPPRESSION.value
        }
        already_fb = {
            a.assigned_fire_id
            for a in self.agents
            if a.assigned_fire_id is not None and a.assigned_role == AssignmentRole.FIREBREAK_SUPPORT.value
        }
        already_mon = {
            a.assigned_fire_id
            for a in self.agents
            if a.assigned_fire_id is not None and a.assigned_role == AssignmentRole.MONITORING.value
        }

        if strat == "nearest":
            new_decisions = nearest_deployment(
                self.fires,
                self.agents,
                config=self.config,
                apply_assignments=apply_immediately,
                skip_fire_ids=already_primary,
            )
        elif strat == "random":
            new_decisions = random_deployment(
                self.fires,
                self.agents,
                seed=self.seed + self.step_count,
                config=self.config,
                apply_assignments=apply_immediately,
                skip_fire_ids=already_primary,
            )
        else:
            new_decisions = optimized_deployment(
                self.fires,
                self.agents,
                weights=self.weights,
                config=self.config,
                apply_assignments=apply_immediately,
                assign_support_roles=self.assign_support_roles,
                skip_fire_ids=already_primary,
                skip_firebreak_ids=already_fb,
                skip_monitoring_ids=already_mon,
            )

        if apply_immediately:
            for d in new_decisions:
                self.decisions.append(d)
                if d.selected_agent_id:
                    if d.role == AssignmentRole.MONITORING.value:
                        f = self.get_fire(d.fire_id)
                        if f is not None:
                            f.monitored_by = d.selected_agent_id
                    self.log(
                        "deployment",
                        f"[{strat.upper()}] Assigned {d.selected_agent_id} ({d.role}) to {d.fire_id} (ETA {d.estimated_travel_time_min:.1f} min).",
                        fire_id=d.fire_id,
                        agent_id=d.selected_agent_id,
                    )
        else:
            # Replace stale pending queue with fresh recommendations
            self.pending_decisions = new_decisions
            self.log(
                "system",
                f"Generated {len(new_decisions)} {strat.upper()} deployment recommendation(s) awaiting commander approval.",
            )

        return new_decisions

    def approve_decision(self, decision_id: str, operator_note: str = "") -> Tuple_Result_Type:
        """Incident Commander approves a pending deployment recommendation."""
        dec = next((d for d in self.pending_decisions if d.decision_id == decision_id), None)
        if dec is None:
            return False, f"Pending decision {decision_id} not found."
        if dec.selected_agent_id is None:
            dec.status = DecisionStatus.REJECTED.value
            self.pending_decisions.remove(dec)
            self.decisions.append(dec)
            return False, "Cannot approve a non-assignment decision."

        agent = self.get_agent(dec.selected_agent_id)
        fire = self.get_fire(dec.fire_id)
        if agent is None or fire is None:
            return False, "Referenced agent or fire no longer exists."
        if not fire.is_active:
            return False, f"Approval blocked: Fire {fire.fire_id} is already {fire.status}."

        ok, msg = agent.can_accept_mission()
        if not ok:
            return False, f"Approval blocked: {msg}"

        res_ok, _, res_msg, _ = evaluate_mission_feasibility(agent, fire, config=self.config)
        if not res_ok:
            return False, f"Approval blocked by resource safety check: {res_msg}"

        effective_km = dec.distance_km
        if dec.distance_source == "haversine_approximation" and not agent.is_aerial and dec.estimated_travel_time_min is not None:
            effective_km = max(dec.distance_km or 0.0, (agent.speed_kmh * dec.estimated_travel_time_min) / 60.0)
        agent.assign_fire(
            fire=fire,
            role=dec.role,
            travel_distance_km=effective_km,
            eta_min=dec.estimated_travel_time_min,
        )
        if dec.role == AssignmentRole.MONITORING.value:
            fire.monitored_by = agent.agent_id
        dec.status = DecisionStatus.APPROVED.value
        dec.operator_note = operator_note or "Approved by Incident Commander"
        self.pending_decisions.remove(dec)
        self.decisions.append(dec)
        self.log(
            "approval",
            f"Commander APPROVED {agent.agent_id} -> {fire.fire_id} ({dec.role}).",
            fire_id=fire.fire_id,
            agent_id=agent.agent_id,
        )
        return True, f"Approved: {agent.agent_id} dispatched to {fire.fire_id}."

    def reject_decision(self, decision_id: str, reason: str = "Rejected by commander") -> Tuple_Result_Type:
        """Incident Commander rejects a pending deployment recommendation."""
        dec = next((d for d in self.pending_decisions if d.decision_id == decision_id), None)
        if dec is None:
            return False, f"Pending decision {decision_id} not found."
        dec.status = DecisionStatus.REJECTED.value
        dec.operator_note = reason
        self.pending_decisions.remove(dec)
        self.decisions.append(dec)
        self.log(
            "rejection",
            f"Commander REJECTED recommendation {dec.decision_id} ({dec.selected_agent_id} -> {dec.fire_id}): {reason}",
            fire_id=dec.fire_id,
            agent_id=dec.selected_agent_id,
        )
        return True, f"Rejected recommendation {dec.decision_id}."

    def manual_assign(
        self,
        agent_id: str,
        fire_id: str,
        role: Optional[str] = None,
        operator_note: str = "",
    ) -> Tuple_Result_Type:
        """Manually assign an agent while strictly enforcing safety/capability constraints."""
        agent = self.get_agent(agent_id)
        fire = self.get_fire(fire_id)
        if agent is None:
            return False, f"Agent {agent_id} not found."
        if fire is None:
            return False, f"Fire {fire_id} not found."
        if not fire.is_active:
            return False, f"Fire {fire_id} is already {fire.status}."

        if role is None:
            if agent.has_monitoring_capability:
                role = AssignmentRole.MONITORING.value
            elif agent.has_firebreak_capability:
                role = AssignmentRole.FIREBREAK_SUPPORT.value
            else:
                role = AssignmentRole.PRIMARY_SUPPRESSION.value

        avail_ok, avail_msg = agent.can_accept_mission()
        if not avail_ok:
            return False, f"Manual override blocked: {avail_msg}"

        cap_ok, cap_score, cap_msg = agent.check_capability(fire, role=role)
        if not cap_ok:
            return False, f"Manual override blocked (capability): {cap_msg}"

        acc_ok, acc_score, acc_msg = agent.check_accessibility(fire)
        if not acc_ok:
            return False, f"Manual override blocked (accessibility): {acc_msg}"

        res_ok, res_score, res_msg, _ = evaluate_mission_feasibility(agent, fire, config=self.config)
        if not res_ok:
            return False, f"Manual override blocked (resources): {res_msg}"

        agent.assign_fire(fire, role=role)
        if role == AssignmentRole.MONITORING.value:
            fire.monitored_by = agent.agent_id
        p_info = calculate_fire_priority(fire)
        dec = DeploymentDecision(
            decision_id=f"MAN-{next(_MANUAL_COUNTER):04d}",
            fire_id=fire.fire_id,
            strategy="manual_override",
            role=role,
            selected_agent_id=agent.agent_id,
            selected_agent_type=agent.agent_type.value,
            selected_agent_name=agent.name,
            fire_priority=p_info["priority_score"],
            fire_priority_label=p_info["priority_label"],
            distance_km=round(agent.distance_remaining_km, 3),
            estimated_travel_time_min=round(agent.eta_min, 2),
            accessibility_result=acc_msg,
            resource_result=res_msg,
            capability_result=cap_msg,
            optimization_score=round((cap_score + acc_score + res_score) / 3.0, 3),
            reason=f"Manual assignment by Incident Commander ({operator_note or 'no note provided'}). Verified capability, accessibility, and resource safety.",
            status=DecisionStatus.MANUAL_OVERRIDE.value,
            is_manual_override=True,
            operator_note=operator_note,
        )
        self.decisions.append(dec)
        self.log(
            "manual_override",
            f"MANUAL OVERRIDE: Assigned {agent.agent_id} -> {fire.fire_id} ({role}). Note: {operator_note or 'N/A'}",
            fire_id=fire.fire_id,
            agent_id=agent.agent_id,
            is_manual_override=True,
        )
        return True, f"Manual override succeeded: {agent.agent_id} assigned to {fire.fire_id}."

    def request_reassessment(self, trigger_reason: str = "commander_request") -> List[ReallocationRecommendation]:
        """Run dynamic reallocation evaluation and queue recommendations."""
        recs = reallocate_agents(
            fires=self.fires,
            agents=self.agents,
            trigger_reason=trigger_reason,
            weights=self.weights,
            config=self.config,
            auto_apply=False,
        )
        self.reallocation_queue = recs
        self.log(
            "reallocation",
            f"Reassessment ({trigger_reason}) produced {len(recs)} recommendation(s).",
        )
        return recs

    def apply_reallocation(self, recommendation_id: str) -> Tuple_Result_Type:
        """Apply a commander-approved reallocation recommendation."""
        rec = next((r for r in self.reallocation_queue if r.recommendation_id == recommendation_id), None)
        if rec is None:
            return False, f"Recommendation {recommendation_id} not found."
        agent = self.get_agent(rec.agent_id)
        if agent is None:
            return False, f"Agent {rec.agent_id} not found."

        if rec.action == "keep_current":
            rec.status = DecisionStatus.APPROVED.value
            self.log("reallocation", f"Confirmed keeping {agent.agent_id} on {rec.current_fire_id}.", agent_id=agent.agent_id, fire_id=rec.current_fire_id)
            return True, f"Kept {agent.agent_id} on {rec.current_fire_id}."

        if rec.action == "recall_to_base":
            if rec.current_fire_id:
                old_fire = self.get_fire(rec.current_fire_id)
                if old_fire is not None and old_fire.monitored_by == agent.agent_id:
                    old_fire.monitored_by = None
            agent.release(AvailabilityStatus.RETURNING.value)
            agent.return_base_id = self._nearest_base(agent).base_id
            rec.status = DecisionStatus.APPROVED.value
            self.log("reallocation", f"Recalled {agent.agent_id} to base ({rec.trigger_reason}).", agent_id=agent.agent_id)
            return True, f"Recalled {agent.agent_id} to base."

        if rec.action in {"reassign", "dispatch_reserve"} and rec.proposed_fire_id:
            target = self.get_fire(rec.proposed_fire_id)
            if target is None or not target.is_active:
                return False, f"Target fire {rec.proposed_fire_id} is no longer active."

            # Infer appropriate role for agent type & validate hard safety gates
            if agent.has_monitoring_capability:
                role = AssignmentRole.MONITORING.value
            elif agent.has_firebreak_capability:
                role = AssignmentRole.FIREBREAK_SUPPORT.value
            else:
                role = AssignmentRole.PRIMARY_SUPPRESSION.value

            cap_ok, _, cap_msg = agent.check_capability(target, role=role)
            if not cap_ok:
                return False, f"Reallocation blocked (capability): {cap_msg}"
            acc_ok, _, acc_msg = agent.check_accessibility(target)
            if not acc_ok:
                return False, f"Reallocation blocked (accessibility): {acc_msg}"
            res_ok, _, res_msg, _ = evaluate_mission_feasibility(agent, target, config=self.config)
            if not res_ok:
                return False, f"Reallocation blocked (resources): {res_msg}"

            if rec.current_fire_id:
                old_fire = self.get_fire(rec.current_fire_id)
                if old_fire is not None and old_fire.monitored_by == agent.agent_id:
                    old_fire.monitored_by = None
                agent.release(AvailabilityStatus.AVAILABLE.value)
            agent.assign_fire(target, role=role)
            if role == AssignmentRole.MONITORING.value:
                target.monitored_by = agent.agent_id
            rec.status = DecisionStatus.APPROVED.value
            self.log(
                "reallocation",
                f"Applied {rec.action}: {agent.agent_id} ({role}) -> {target.fire_id} (was {rec.current_fire_id or 'idle'}).",
                fire_id=target.fire_id,
                agent_id=agent.agent_id,
                is_manual_override=True,
            )
            return True, f"Reassigned {agent.agent_id} to {target.fire_id}."

        return False, "Unsupported reallocation action."

    # ------------------------------------------------------------------
    # Dynamic Scenario Event Injectors (Live Demo Controls)
    # ------------------------------------------------------------------

    def inject_new_fire(self, fire_dict: Mapping[str, Any]) -> FireIncident:
        """Add a new active fire dynamically and trigger reassessment."""
        new_fire = fire_from_dict(fire_dict, is_simulated=True)
        self.fires.append(new_fire)
        if new_fire.severity in {"critical", "high"}:
            self.high_risk_fire_ids.add(new_fire.fire_id)
        self.log(
            "scenario",
            f"NEW FIRE injected: {new_fire.fire_id} ({new_fire.severity}, access={new_fire.accessibility}, intensity={new_fire.fire_intensity:.0f}).",
            fire_id=new_fire.fire_id,
        )
        self.request_reassessment("new_fire_appeared")
        return new_fire

    def update_wind(self, wind_speed: float, wind_direction: str) -> None:
        """Update wind speed/direction across active fires and trigger reassessment."""
        new_wind = max(0.0, float(wind_speed))
        for f in self.fires:
            if f.is_active:
                old_factor = 1.0 + self.config.wind_growth_multiplier * f.wind_speed
                new_factor = 1.0 + self.config.wind_growth_multiplier * new_wind
                f.spread_rate = round(max(0.2, f.spread_rate * (new_factor / max(0.1, old_factor))), 2)
                f.wind_speed = new_wind
                f.wind_direction = str(wind_direction)
        self.log("scenario", f"Wind shifted to {new_wind:.0f} km/h {wind_direction}; reassessment triggered.")
        self.request_reassessment("wind_conditions_changed")

    def escalate_fire(self, fire_id: str, new_severity: str = "critical", intensity_boost: float = 18.0) -> Tuple_Result_Type:
        """Escalate a fire's severity & intensity to demonstrate dynamic response."""
        fire = self.get_fire(fire_id)
        if fire is None:
            return False, f"Fire {fire_id} not found."
        fire.severity = new_severity.lower()
        fire.fire_intensity = min(100.0, fire.fire_intensity + intensity_boost)
        fire.spread_rate = round(fire.spread_rate * 1.35, 2)
        if fire.severity in {"critical", "high"}:
            self.high_risk_fire_ids.add(fire.fire_id)
        self.log("scenario", f"Fire {fire_id} ESCALATED to {fire.severity.upper()} (intensity {fire.fire_intensity:.0f}).", fire_id=fire_id)
        self.request_reassessment("fire_severity_increased")
        return True, f"Escalated {fire_id} to {fire.severity}."

    def set_agent_unavailable(self, agent_id: str, reason: str = "mechanical_fault") -> Tuple_Result_Type:
        """Mark an agent offline/unavailable and request reassessment."""
        agent = self.get_agent(agent_id)
        if agent is None:
            return False, f"Agent {agent_id} not found."
        old_fire = agent.assigned_fire_id
        if old_fire:
            f_obj = self.get_fire(old_fire)
            if f_obj is not None and f_obj.monitored_by == agent.agent_id:
                f_obj.monitored_by = None
        agent.release(AvailabilityStatus.UNAVAILABLE.value)
        agent.notes = f"UNAVAILABLE: {reason}"
        self.log("scenario", f"Agent {agent_id} marked UNAVAILABLE ({reason}). Released from {old_fire or 'idle'}.", agent_id=agent_id, fire_id=old_fire)
        self.request_reassessment("agent_unavailable")
        return True, f"{agent_id} marked unavailable."

    def load_external_fires(self, fires: Sequence[Union[FireIncident, Mapping[str, Any]]], label: str = "External CSV") -> None:
        """Replace current fires with validated external records and cleanly reset fleet state."""
        normalized = [
            copy.deepcopy(f) if isinstance(f, FireIncident) else fire_from_dict(f, is_simulated=False)
            for f in fires
        ]
        self.scenario_name = label
        self.initial_fires = [copy.deepcopy(f) for f in normalized]
        prev_auto = self.auto_deploy
        self.auto_deploy = False
        self.reset(scenario_name=None)
        self.auto_deploy = prev_auto
        self.log("system", f"Loaded {len(normalized)} external fire record(s) ({label}); fleet and timers cleanly reset.")

    # ------------------------------------------------------------------
    # Simulation Step Execution
    # ------------------------------------------------------------------

    def pause(self) -> None:
        self.paused = True
        self.log("system", "Simulation PAUSED by operator.")

    def resume(self) -> None:
        self.paused = False
        self.log("system", "Simulation RESUMED by operator.")

    def reset(self, scenario_name: Optional[str] = None) -> None:
        """Reset simulation to initial state (or a newly selected scenario)."""
        if scenario_name is not None:
            self.scenario_name = scenario_name
            self.fires = build_scenario_fires(scenario_name)
            self.initial_fires = [copy.deepcopy(f) for f in self.fires]
        else:
            self.fires = [copy.deepcopy(f) for f in self.initial_fires]
        self.agents = [a.clone() for a in self.initial_agents]
        self.resource_manager = ResourceManager(
            warning_threshold_pct=self.config.low_resource_warning_pct,
            critical_threshold_pct=self.config.low_resource_critical_pct,
        )
        self.decisions = []
        self.pending_decisions = []
        self.reallocation_queue = []
        self.mission_log = []
        self.timeline = []
        self.elapsed_min = 0.0
        self.step_count = 0
        self.paused = False
        self.response_times_min = {}
        self.high_risk_response_times_min = {}
        self.containment_times_min = {}
        self.high_risk_fire_ids = {f.fire_id for f in self.fires if f.severity in {"critical", "high"}}
        self._agent_busy_steps = {a.agent_id: 0 for a in self.agents}
        self.log("system", f"Simulation RESET ({self.scenario_name}).")
        self._record_timeline_point()
        if self.auto_deploy:
            self.dispatch_unserved_fires(strategy=self.strategy, apply_immediately=True)

    def step(self, step_minutes: Optional[float] = None) -> Dict[str, Any]:
        """Advance the simulation by one discrete time step."""
        if self.paused:
            return {"status": "paused", "elapsed_min": self.elapsed_min}

        dt_min = float(step_minutes if step_minutes is not None else self.config.step_minutes)
        dt_hr = dt_min / 60.0
        self.elapsed_min += dt_min
        self.step_count += 1

        # Track agents actively working on each fire during this step
        suppression_power: Dict[str, float] = {f.fire_id: 0.0 for f in self.fires}
        intensity_drop: Dict[str, float] = {f.fire_id: 0.0 for f in self.fires}
        firebreak_gain: Dict[str, float] = {f.fire_id: 0.0 for f in self.fires}
        recon_active: set[str] = set()

        for agent in self.agents:
            if agent.availability == AvailabilityStatus.UNAVAILABLE.value:
                continue

            if agent.availability in {
                AvailabilityStatus.EN_ROUTE.value,
                AvailabilityStatus.ON_SCENE.value,
                AvailabilityStatus.RETURNING.value,
                AvailabilityStatus.REPLENISHING.value,
            }:
                self._agent_busy_steps[agent.agent_id] = self._agent_busy_steps.get(agent.agent_id, 0) + 1

            # --- EN_ROUTE: move toward assigned fire ---
            if agent.availability == AvailabilityStatus.EN_ROUTE.value and agent.assigned_fire_id:
                fire = self.get_fire(agent.assigned_fire_id)
                if fire is None or not fire.is_active:
                    agent.release(AvailabilityStatus.RETURNING.value)
                    agent.return_base_id = self._nearest_base(agent).base_id
                    continue

                max_step_km = agent.speed_kmh * dt_hr
                if agent.distance_remaining_km <= max_step_km:
                    moved_km = agent.distance_remaining_km
                    agent.distance_remaining_km = 0.0
                    agent.eta_min = 0.0
                    agent.position = GeoPosition(fire.latitude, fire.longitude)
                    agent.availability = AvailabilityStatus.ON_SCENE.value
                    agent.mission_status = MissionStatus.OPERATING.value
                    self.log("deployment", f"{agent.agent_id} ARRIVED on scene at {fire.fire_id}.", fire_id=fire.fire_id, agent_id=agent.agent_id)
                    if fire.fire_id not in self.response_times_min and agent.assigned_role == AssignmentRole.PRIMARY_SUPPRESSION.value:
                        self.response_times_min[fire.fire_id] = round(self.elapsed_min, 2)
                        if fire.fire_id in self.high_risk_fire_ids:
                            self.high_risk_response_times_min[fire.fire_id] = round(self.elapsed_min, 2)
                else:
                    moved_km = max_step_km
                    frac = moved_km / max(0.001, agent.distance_remaining_km)
                    agent.position = interpolate_position(agent.position, GeoPosition(fire.latitude, fire.longitude), frac)
                    agent.distance_remaining_km = max(0.0, agent.distance_remaining_km - moved_km)
                    agent.eta_min = (agent.distance_remaining_km / max(0.1, agent.speed_kmh)) * 60.0

                agent.total_distance_km += moved_km
                self.resource_manager.consume_for_travel(agent, moved_km, reason=f"en_route_to_{fire.fire_id}")

            # --- ON_SCENE: execute assigned mission ---
            elif agent.availability == AvailabilityStatus.ON_SCENE.value and agent.assigned_fire_id:
                fire = self.get_fire(agent.assigned_fire_id)
                if fire is None or not fire.is_active:
                    agent.missions_completed += 1
                    agent.release(AvailabilityStatus.RETURNING.value)
                    agent.return_base_id = self._nearest_base(agent).base_id
                    continue

                # Check if critical depletion forces safe return before continuing
                low_water = agent.uses_water and agent.remaining_water <= max(1.0, agent.water_capacity * 0.03)
                low_fuel = agent.uses_fuel and agent.remaining_fuel <= agent.fuel_capacity * max(0.10, self.config.low_resource_critical_pct / 100.0)
                low_bat = agent.uses_battery and agent.remaining_battery <= agent.battery_capacity * max(0.12, self.config.low_resource_critical_pct / 100.0)
                if low_water or low_fuel or low_bat:
                    cause = "water" if low_water else ("fuel" if low_fuel else "battery")
                    self.log("resource", f"{agent.agent_id} withdrawing from {fire.fire_id} for {cause} replenishment.", fire_id=fire.fire_id, agent_id=agent.agent_id)
                    if fire.monitored_by == agent.agent_id:
                        fire.monitored_by = None
                    agent.release(AvailabilityStatus.RETURNING.value)
                    agent.return_base_id = self._nearest_base(agent).base_id
                    continue

                self.resource_manager.consume_for_operation(agent, dt_min, reason=f"operating_at_{fire.fire_id}")
                agent.total_operating_min += dt_min

                rate = self.config.suppression_rates_pct_hr.get(agent.agent_type.value, 0.0)
                drop = self.config.intensity_reduction_per_hr.get(agent.agent_type.value, 0.0)

                if agent.has_monitoring_capability:
                    recon_active.add(fire.fire_id)
                    fire.monitored_by = agent.agent_id
                    fire.last_recon_update = f"T+{self.elapsed_min:.0f}m"
                    fire.hotspots_detected = max(1, int(round(fire.fire_intensity / 25.0)))
                    agent.mission_progress_pct = min(99.0, agent.mission_progress_pct + dt_hr * 45.0)
                elif agent.has_firebreak_capability:
                    fb_delta = dt_hr * 55.0
                    firebreak_gain[fire.fire_id] += fb_delta
                    suppression_power[fire.fire_id] += rate * dt_hr
                    intensity_drop[fire.fire_id] += drop * dt_hr
                    agent.mission_progress_pct = min(100.0, fire.firebreak_progress_pct + fb_delta)
                else:
                    suppression_power[fire.fire_id] += rate * dt_hr
                    intensity_drop[fire.fire_id] += drop * dt_hr
                    agent.mission_progress_pct = min(100.0, fire.containment_pct)

            # --- RETURNING: transit back to nearest base ---
            elif agent.availability == AvailabilityStatus.RETURNING.value:
                base = self._nearest_base(agent)
                base_pos = GeoPosition(base.latitude, base.longitude)
                dist = calculate_distance(agent.position.latitude, agent.position.longitude, base.latitude, base.longitude)
                max_step_km = agent.speed_kmh * dt_hr
                if dist <= max_step_km:
                    moved = dist
                    agent.position = base_pos
                    agent.availability = AvailabilityStatus.REPLENISHING.value
                    agent.mission_status = MissionStatus.REPLENISHING.value
                else:
                    moved = max_step_km
                    agent.position = interpolate_position(agent.position, base_pos, moved / max(0.001, dist))
                agent.total_distance_km += moved
                self.resource_manager.consume_for_travel(agent, moved, reason=f"return_to_{base.base_id}")

            # --- REPLENISHING: refill water, fuel, recharge battery ---
            elif agent.availability == AvailabilityStatus.REPLENISHING.value:
                done = True
                if agent.uses_water and agent.remaining_water < agent.water_capacity:
                    self.resource_manager.refill_water(agent, agent.water_capacity * (self.config.refill_rate_pct_per_min / 100.0) * dt_min)
                    if agent.remaining_water < agent.water_capacity - 0.1:
                        done = False
                if agent.uses_fuel and agent.remaining_fuel < agent.fuel_capacity:
                    self.resource_manager.refuel(agent, agent.fuel_capacity * (self.config.refuel_rate_pct_per_min / 100.0) * dt_min)
                    if agent.remaining_fuel < agent.fuel_capacity - 0.1:
                        done = False
                if agent.uses_battery and agent.remaining_battery < agent.battery_capacity:
                    self.resource_manager.recharge_battery(agent, agent.battery_capacity * (self.config.recharge_rate_pct_per_min / 100.0) * dt_min)
                    if agent.remaining_battery < agent.battery_capacity - 0.1:
                        done = False
                if done:
                    agent.release(AvailabilityStatus.AVAILABLE.value)
                    self.log("resource", f"{agent.agent_id} replenishment complete; back AVAILABLE.", agent_id=agent.agent_id)

        # --- Update fire states (simplified rule-based feedback loop) ---
        for fire in self.fires:
            if not fire.is_active:
                continue

            fire.firebreak_progress_pct = min(100.0, fire.firebreak_progress_pct + firebreak_gain[fire.fire_id])
            recon_mult = self.config.drone_recon_bonus_pct if fire.fire_id in recon_active else 1.0
            fb_damp = self.config.firebreak_spread_dampening if fire.firebreak_progress_pct >= 40.0 else 1.0

            # Difficulty scales moderately with fire size & intensity (simplified rule)
            difficulty = 0.65 + 0.35 * (fire.fire_intensity / 100.0) + 0.015 * fire.fire_area
            net_containment_gain = (suppression_power[fire.fire_id] * recon_mult) / max(0.5, difficulty)

            if net_containment_gain > 0:
                fire.containment_pct = min(100.0, fire.containment_pct + net_containment_gain)
                fire.fire_intensity = max(0.0, fire.fire_intensity - intensity_drop[fire.fire_id] * recon_mult)
                fire.status = FireStatus.CONTAINING.value
            else:
                # Uncontained fire grows according to simplified wind & spread rule
                growth_factor = 1.0 + self.config.wind_growth_multiplier * fire.wind_speed
                area_delta = fire.spread_rate * dt_hr * growth_factor * fb_damp
                fire.fire_area = round(fire.fire_area + area_delta, 2)
                fire.fire_intensity = min(100.0, round(fire.fire_intensity + self.config.uncontained_intensity_growth_per_hr * dt_hr * fb_damp, 2))
                fire.containment_pct = max(0.0, round(fire.containment_pct - 1.2 * dt_hr * fb_damp, 2))

            if fire.containment_pct >= 100.0:
                fire.status = FireStatus.CONTAINED.value
                fire.fire_intensity = max(0.0, min(10.0, fire.fire_intensity))
                if fire.fire_id not in self.containment_times_min:
                    self.containment_times_min[fire.fire_id] = round(self.elapsed_min, 2)
                self.log("containment", f"Fire {fire.fire_id} CONTAINED at T+{self.elapsed_min:.1f} min!", fire_id=fire.fire_id)
                # Release assigned agents gracefully
                for agent in self.agents:
                    if agent.assigned_fire_id == fire.fire_id:
                        agent.missions_completed += 1
                        agent.release(AvailabilityStatus.RETURNING.value)
                        agent.return_base_id = self._nearest_base(agent).base_id
                fire.monitored_by = None

        # Refresh alerts
        self.resource_manager.check_low_resource_alerts(self.agents)

        # Autonomous mode automatically dispatches idle agents to remaining fires
        if self.auto_deploy:
            self.dispatch_unserved_fires(strategy=self.strategy, apply_immediately=True)

        self._record_timeline_point()
        return self.get_metrics()

    def run_steps(self, n_steps: int) -> List[Dict[str, Any]]:
        """Run ``n_steps`` simulation ticks unless paused."""
        out: List[Dict[str, Any]] = []
        for _ in range(max(0, int(n_steps))):
            if self.paused:
                break
            out.append(self.step())
            if all(not f.is_active for f in self.fires):
                break
        return out

    def _record_timeline_point(self) -> None:
        contained = sum(1 for f in self.fires if not f.is_active)
        active = len(self.fires) - contained
        avg_contain = sum(f.containment_pct for f in self.fires) / max(1, len(self.fires))
        totals = self.resource_manager.get_totals_consumed()
        self.timeline.append(
            {
                "elapsed_min": round(self.elapsed_min, 1),
                "step": self.step_count,
                "active_fires": active,
                "contained_fires": contained,
                "avg_containment_pct": round(avg_contain, 1),
                "total_water_consumed_l": totals["total_water_consumed_l"],
                "total_fuel_consumed_l": totals["total_fuel_consumed_l"],
                "total_battery_consumed_pct": totals["total_battery_consumed_pct"],
            }
        )

    def all_fires_contained(self) -> bool:
        return all(not f.is_active for f in self.fires)

    def get_metrics(self) -> Dict[str, Any]:
        """Return live KPI & comparison metrics computed from actual simulation state."""
        total_fires = len(self.fires)
        contained_fires = sum(1 for f in self.fires if not f.is_active)
        active_fires = total_fires - contained_fires
        critical_active = sum(1 for f in self.fires if f.is_active and f.severity == "critical")
        available_agents = sum(1 for a in self.agents if a.is_available)
        active_missions = sum(
            1
            for a in self.agents
            if a.availability in {AvailabilityStatus.EN_ROUTE.value, AvailabilityStatus.ON_SCENE.value}
        )

        avg_resp = (
            sum(self.response_times_min.values()) / len(self.response_times_min)
            if self.response_times_min
            else None
        )
        avg_hr_resp = (
            sum(self.high_risk_response_times_min.values()) / len(self.high_risk_response_times_min)
            if self.high_risk_response_times_min
            else None
        )
        avg_contain_time = (
            sum(self.containment_times_min.values()) / len(self.containment_times_min)
            if self.containment_times_min
            else None
        )
        hr_contained = sum(1 for fid in self.high_risk_fire_ids if fid in self.containment_times_min)

        denom = max(1, self.step_count * len(self.agents))
        utilization_pct = (sum(self._agent_busy_steps.values()) / denom) * 100.0 if self.step_count > 0 else 0.0
        totals = self.resource_manager.get_totals_consumed()

        return {
            "strategy": self.strategy,
            "scenario_name": self.scenario_name,
            "elapsed_min": round(self.elapsed_min, 1),
            "step_count": self.step_count,
            "total_fires": total_fires,
            "active_fires": active_fires,
            "critical_fires": critical_active,
            "contained_fires": contained_fires,
            "containment_rate_pct": round((contained_fires / max(1, total_fires)) * 100.0, 1),
            "avg_containment_pct": round(sum(f.containment_pct for f in self.fires) / max(1, total_fires), 1),
            "total_agents": len(self.agents),
            "available_agents": available_agents,
            "active_missions": active_missions,
            "avg_response_time_min": round(avg_resp, 2) if avg_resp is not None else None,
            "high_risk_avg_response_min": round(avg_hr_resp, 2) if avg_hr_resp is not None else None,
            "high_risk_contained": hr_contained,
            "high_risk_total": len(self.high_risk_fire_ids),
            "avg_containment_time_min": round(avg_contain_time, 2) if avg_contain_time is not None else None,
            "resource_utilization_pct": round(utilization_pct, 1),
            "total_water_consumed_l": totals["total_water_consumed_l"],
            "total_fuel_consumed_l": totals["total_fuel_consumed_l"],
            "total_battery_consumed_pct": totals["total_battery_consumed_pct"],
            "alerts_count": len(self.resource_manager.alerts),
            "paused": self.paused,
        }

    def get_snapshot(self) -> Dict[str, Any]:
        """Return complete JSON-serializable state snapshot for external dashboards."""
        return {
            "timestamp": utc_now_iso(),
            "metrics": self.get_metrics(),
            "fires": [f.to_dict() for f in self.fires],
            "agents": [a.to_dict() for a in self.agents],
            "bases": [b.to_dict() for b in self.config.bases],
            "decisions": [d.to_dict() for d in self.decisions[-40:]],
            "pending_decisions": [d.to_dict() for d in self.pending_decisions],
            "reallocation_queue": [r.to_dict() for r in self.reallocation_queue],
            "alerts": [a.to_dict() for a in self.resource_manager.alerts],
        }


Tuple_Result_Type = tuple[bool, str]
