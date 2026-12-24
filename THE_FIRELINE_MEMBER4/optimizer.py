"""Intelligent deployment optimizer, nearest-fire allocator, dynamic reallocation,
and Explainable AI reasoning engine for THE FIRELINE - Member 4.

Default weighted scoring model (configurable & auto-normalized):
    Deployment Score = (0.50 * Risk Priority)
                     + (0.30 * Accessibility Suitability)
                     + (0.20 * Resource Suitability)

Hard gates applied BEFORE scoring:
    1. Availability (no duplicate assignments, not offline/returning/replenishing)
    2. Capability match (e.g., bulldozers never suppress water; drones monitor only)
    3. Accessibility & terrain suitability (e.g., fire engines require roads)
    4. Resource feasibility incl. safe return reserve

Zero Streamlit dependency. All public functions accept and return documented
Python dataclasses or plain dictionaries for easy team integration.
"""

from __future__ import annotations

import itertools
import random
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from agents import BaseAgent, estimate_travel_metrics
from models import (
    AssignmentRole,
    AvailabilityStatus,
    DecisionStatus,
    DeploymentDecision,
    FireIncident,
    OptimizationWeights,
    ReallocationRecommendation,
    RejectedCandidate,
    SEVERITY_TO_SCORE,
    ScoringBreakdown,
    SimulationConfig,
    normalize_fire_input,
    utc_now_iso,
)
from resource_manager import evaluate_mission_feasibility

_DECISION_COUNTER = itertools.count(1)
_REALLOC_COUNTER = itertools.count(1)


def _next_decision_id() -> str:
    return f"DEC-{next(_DECISION_COUNTER):05d}"


def _next_realloc_id() -> str:
    return f"REA-{next(_REALLOC_COUNTER):04d}"


# ---------------------------------------------------------------------------
# Fire Risk Prioritization
# ---------------------------------------------------------------------------


def calculate_fire_priority(fire: Union[FireIncident, Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute normalized risk priority score [0, 1] and component breakdown.

    Accepts a FireIncident or external dictionary. When optional fields like
    ``risk_score`` or ``predicted_spread`` are missing, derives them cleanly
    and reports warnings so missing inputs are never masked as verified data.
    """
    f = normalize_fire_input(fire)

    severity_norm = SEVERITY_TO_SCORE.get(f.severity, 0.50)
    intensity_norm = max(0.0, min(1.0, f.fire_intensity / 100.0))
    area_norm = max(0.0, min(1.0, f.fire_area / 40.0))
    spread_norm = max(0.0, min(1.0, f.spread_rate / 4.0))
    wind_norm = max(0.0, min(1.0, f.wind_speed / 50.0))
    assets_norm = max(0.0, min(1.0, f.vulnerable_assets))

    if f.predicted_spread is not None:
        pred_norm = max(0.0, min(1.0, f.predicted_spread / 60.0))
        pred_source = "external_prediction"
    else:
        projected_area = f.fire_area + (f.spread_rate * 2.0) * (1.0 + 0.015 * f.wind_speed)
        pred_norm = max(0.0, min(1.0, projected_area / 60.0))
        pred_source = "derived_estimate"

    # Intrinsic composite score from physical/contextual indicators
    intrinsic_score = (
        0.22 * severity_norm
        + 0.20 * intensity_norm
        + 0.12 * area_norm
        + 0.16 * spread_norm
        + 0.10 * wind_norm
        + 0.10 * assets_norm
        + 0.10 * pred_norm
    )

    if f.risk_score is not None:
        # Blend supplied Member-2/3 risk score heavily with live fire indicators
        priority_score = 0.55 * f.risk_score + 0.45 * intrinsic_score
        risk_source = "blended_with_external_risk_score"
    else:
        priority_score = intrinsic_score
        risk_source = "derived_from_fire_attributes"

    priority_score = round(max(0.0, min(1.0, priority_score)), 4)

    if priority_score >= 0.78 or f.severity == "critical":
        label = "CRITICAL"
    elif priority_score >= 0.60 or f.severity == "high":
        label = "HIGH"
    elif priority_score >= 0.38 or f.severity == "moderate":
        label = "MODERATE"
    else:
        label = "LOW"

    warnings: List[str] = []
    if f.missing_fields:
        warnings.append(
            f"Missing optional field(s) filled with defaults: {', '.join(f.missing_fields)}"
        )

    return {
        "fire_id": f.fire_id,
        "priority_score": priority_score,
        "priority_label": label,
        "risk_source": risk_source,
        "predicted_spread_source": pred_source,
        "components": {
            "severity": round(severity_norm, 3),
            "intensity": round(intensity_norm, 3),
            "area": round(area_norm, 3),
            "spread_rate": round(spread_norm, 3),
            "wind_speed": round(wind_norm, 3),
            "vulnerable_assets": round(assets_norm, 3),
            "predicted_spread": round(pred_norm, 3),
            "external_risk_score": round(f.risk_score, 3) if f.risk_score is not None else None,
        },
        "data_warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Candidate Evaluation & Explainable AI Text Generation
# ---------------------------------------------------------------------------


def _evaluate_candidate(
    agent: BaseAgent,
    fire: FireIncident,
    priority_info: Dict[str, Any],
    weights: OptimizationWeights,
    config: SimulationConfig,
    role: str,
    already_assigned_ids: set[str],
) -> Tuple[bool, Optional[ScoringBreakdown], Optional[RejectedCandidate], Dict[str, str]]:
    """Run all hard gates and compute the normalized weighted score for (agent, fire)."""
    travel = estimate_travel_metrics(agent, fire, road_distance_multiplier=config.road_distance_multiplier)
    dist_km = float(travel["distance_km"])
    eta_min = float(travel["estimated_travel_time_min"])
    dist_source = str(travel["distance_source"])

    # Gate 1: Duplicate prevention & availability
    if agent.agent_id in already_assigned_ids:
        return (
            False,
            None,
            RejectedCandidate(
                agent_id=agent.agent_id,
                agent_type=agent.agent_type.value,
                stage="duplicate",
                reason=f"Already selected for another assignment in this dispatch cycle.",
                distance_km=dist_km,
            ),
            {},
        )
    avail_ok, avail_msg = agent.can_accept_mission()
    if not avail_ok:
        return (
            False,
            None,
            RejectedCandidate(
                agent_id=agent.agent_id,
                agent_type=agent.agent_type.value,
                stage="availability",
                reason=avail_msg,
                distance_km=dist_km,
            ),
            {},
        )

    # Gate 2: Capability check
    cap_ok, cap_score, cap_msg = agent.check_capability(fire, role=role)
    if not cap_ok:
        return (
            False,
            None,
            RejectedCandidate(
                agent_id=agent.agent_id,
                agent_type=agent.agent_type.value,
                stage="capability",
                reason=cap_msg,
                distance_km=dist_km,
            ),
            {},
        )

    # Gate 3: Accessibility & terrain check
    acc_ok, acc_score, acc_msg = agent.check_accessibility(fire)
    if not acc_ok:
        return (
            False,
            None,
            RejectedCandidate(
                agent_id=agent.agent_id,
                agent_type=agent.agent_type.value,
                stage="accessibility",
                reason=acc_msg,
                distance_km=dist_km,
            ),
            {},
        )

    # Gate 4: Resource feasibility & safe return check
    res_ok, res_score, res_msg, res_details = evaluate_mission_feasibility(agent, fire, config=config)
    if not res_ok:
        return (
            False,
            None,
            RejectedCandidate(
                agent_id=agent.agent_id,
                agent_type=agent.agent_type.value,
                stage="resource",
                reason=res_msg,
                distance_km=dist_km,
            ),
            {},
        )

    norm_w = weights.normalized()
    risk_p = float(priority_info["priority_score"])
    # Factor capability suitability softly into effective accessibility & resource alignment
    # while strictly preserving the documented 3-term formula:
    # Deployment Score = w_risk * Risk + w_access * Access + w_resource * Resource
    # Add tiny tie-breaker on travel proximity & capability match (bounded <= 0.08 effect inside res/acc clarity)
    effective_acc = max(0.0, min(1.0, 0.80 * acc_score + 0.20 * cap_score))
    proximity_bonus = max(0.0, min(1.0, 1.0 - (eta_min / 120.0)))
    effective_res = max(0.0, min(1.0, 0.85 * res_score + 0.15 * proximity_bonus))

    weighted_score = (
        norm_w.risk_weight * risk_p
        + norm_w.accessibility_weight * effective_acc
        + norm_w.resource_weight * effective_res
    )
    weighted_score = round(weighted_score, 4)

    breakdown = ScoringBreakdown(
        risk_priority=round(risk_p, 4),
        accessibility_suitability=round(effective_acc, 4),
        resource_suitability=round(effective_res, 4),
        capability_match=round(cap_score, 4),
        weighted_score=weighted_score,
        distance_km=dist_km,
        distance_source=dist_source,
        estimated_travel_time_min=eta_min,
        is_feasible=True,
        weights_used=norm_w.to_dict(),
        risk_components=priority_info["components"],
        resource_details=res_details,
    )
    messages = {
        "accessibility": acc_msg,
        "resource": res_msg,
        "capability": cap_msg,
    }
    return True, breakdown, None, messages


def _build_selection_explanation(
    agent: BaseAgent,
    fire: FireIncident,
    priority_info: Dict[str, Any],
    breakdown: ScoringBreakdown,
    messages: Dict[str, str],
    strategy: str,
    role: str,
) -> str:
    """Generate a natural-language explanation strictly from evaluated decision inputs."""
    dist_note = (
        f"{breakdown.distance_km:.2f} km (Haversine straight-line approximation; ETA {breakdown.estimated_travel_time_min:.1f} min)"
        if breakdown.distance_source == "haversine_approximation"
        else f"{breakdown.distance_km:.2f} km ({breakdown.distance_source.replace('_', ' ')}; ETA {breakdown.estimated_travel_time_min:.1f} min)"
    )

    if strategy == "nearest":
        return (
            f"{agent.agent_type.value.replace('_', ' ').title()} {agent.agent_id} ({agent.name}) selected "
            f"for Fire {fire.fire_id} [{priority_info['priority_label']}, score {priority_info['priority_score']:.2f}] "
            f"via Nearest Eligible strategy at {dist_note}. "
            f"{messages['accessibility']} {messages['resource']}"
        )
    if strategy == "random":
        return (
            f"{agent.agent_type.value.replace('_', ' ').title()} {agent.agent_id} ({agent.name}) selected "
            f"for Fire {fire.fire_id} [{priority_info['priority_label']}] via Random Eligible baseline "
            f"at {dist_note}. All hard safety gates passed: {messages['resource']}"
        )

    w = breakdown.weights_used
    role_label = role.replace("_", " ")
    return (
        f"{agent.agent_type.value.replace('_', ' ').title()} {agent.agent_id} ({agent.name}) selected "
        f"for Fire {fire.fire_id} ({role_label}) because risk priority is "
        f"{priority_info['priority_label']} ({breakdown.risk_priority:.2f}, severity={fire.severity}, "
        f"access={fire.accessibility}), estimated travel is {dist_note}, "
        f"capability match is {breakdown.capability_match:.2f}, and mission resources are feasible "
        f"({messages['resource']}). "
        f"Weighted score = ({w['risk_weight']:.2f}*{breakdown.risk_priority:.2f}) + "
        f"({w['accessibility_weight']:.2f}*{breakdown.accessibility_suitability:.2f}) + "
        f"({w['resource_weight']:.2f}*{breakdown.resource_suitability:.2f}) = {breakdown.weighted_score:.3f}."
    )


def _active_fires_list(fires: Iterable[Union[FireIncident, Mapping[str, Any]]]) -> List[FireIncident]:
    normalized = [normalize_fire_input(f) for f in fires]
    return [f for f in normalized if f.is_active]


def _apply_assignment_if_requested(
    apply_assignments: bool,
    agent: BaseAgent,
    fire: FireIncident,
    role: str,
    breakdown: ScoringBreakdown,
) -> str:
    if apply_assignments:
        effective_km = (
            breakdown.distance_km * 1.25
            if breakdown.distance_source == "haversine_approximation"
            else breakdown.distance_km
        )
        # Keep remaining travel distance aligned with estimated ETA for ground units
        if breakdown.distance_source == "haversine_approximation" and not agent.is_aerial:
            effective_km = max(breakdown.distance_km, (agent.speed_kmh * breakdown.estimated_travel_time_min) / 60.0)
        agent.assign_fire(
            fire=fire,
            role=role,
            travel_distance_km=effective_km,
            eta_min=breakdown.estimated_travel_time_min,
        )
        return DecisionStatus.ACTIVE.value
    return DecisionStatus.PENDING_APPROVAL.value


# ---------------------------------------------------------------------------
# Strategy 1: Nearest Eligible Deployment
# ---------------------------------------------------------------------------


def nearest_deployment(
    fires: Sequence[Union[FireIncident, Mapping[str, Any]]],
    agents: Sequence[BaseAgent],
    config: Optional[SimulationConfig] = None,
    apply_assignments: bool = True,
    role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
    skip_fire_ids: Optional[set[str]] = None,
) -> List[DeploymentDecision]:
    """Assign the nearest eligible (available, capable, accessible, feasible) agent.

    Never selects on distance alone — every candidate passes capability,
    availability, accessibility, and resource safety checks.
    """
    cfg = config or SimulationConfig()
    weights = OptimizationWeights()
    active_fires = _active_fires_list(fires)
    skip = skip_fire_ids or set()
    assigned_ids: set[str] = set()
    decisions: List[DeploymentDecision] = []

    for fire in active_fires:
        if fire.fire_id in skip:
            continue
        p_info = calculate_fire_priority(fire)
        eligible: List[Tuple[float, float, BaseAgent, ScoringBreakdown, Dict[str, str]]] = []
        rejected: List[RejectedCandidate] = []

        for agent in agents:
            ok, bd, rej, msgs = _evaluate_candidate(
                agent, fire, p_info, weights, cfg, role=role, already_assigned_ids=assigned_ids
            )
            if ok and bd is not None:
                eligible.append((bd.distance_km, bd.estimated_travel_time_min, agent, bd, msgs))
            elif rej is not None:
                rejected.append(rej)

        if not eligible:
            decisions.append(
                DeploymentDecision(
                    decision_id=_next_decision_id(),
                    fire_id=fire.fire_id,
                    strategy="nearest",
                    role=role,
                    fire_priority=p_info["priority_score"],
                    fire_priority_label=p_info["priority_label"],
                    reason=f"No eligible agent available for Fire {fire.fire_id} ({len(rejected)} candidate(s) rejected by hard gates).",
                    rejected_candidates=rejected,
                    status=DecisionStatus.NO_AGENT_AVAILABLE.value,
                    data_warnings=p_info["data_warnings"],
                )
            )
            continue

        # Sort by distance first, travel time as tie-breaker
        eligible.sort(key=lambda item: (item[0], item[1]))
        _, _, best_agent, best_bd, best_msgs = eligible[0]
        for _, _, alt_agent, alt_bd, _ in eligible[1:]:
            rejected.append(
                RejectedCandidate(
                    agent_id=alt_agent.agent_id,
                    agent_type=alt_agent.agent_type.value,
                    stage="farther_distance",
                    reason=(
                        f"Eligible but farther ({alt_bd.distance_km:.2f} km vs {best_bd.distance_km:.2f} km "
                        f"for selected {best_agent.agent_id})."
                    ),
                    distance_km=alt_bd.distance_km,
                    score=alt_bd.weighted_score,
                )
            )

        assigned_ids.add(best_agent.agent_id)
        status = _apply_assignment_if_requested(apply_assignments, best_agent, fire, role, best_bd)
        decisions.append(
            DeploymentDecision(
                decision_id=_next_decision_id(),
                fire_id=fire.fire_id,
                strategy="nearest",
                role=role,
                selected_agent_id=best_agent.agent_id,
                selected_agent_type=best_agent.agent_type.value,
                selected_agent_name=best_agent.name,
                fire_priority=p_info["priority_score"],
                fire_priority_label=p_info["priority_label"],
                distance_km=best_bd.distance_km,
                distance_source=best_bd.distance_source,
                estimated_travel_time_min=best_bd.estimated_travel_time_min,
                accessibility_result=best_msgs["accessibility"],
                resource_result=best_msgs["resource"],
                capability_result=best_msgs["capability"],
                optimization_score=best_bd.weighted_score,
                score_breakdown=best_bd,
                reason=_build_selection_explanation(
                    best_agent, fire, p_info, best_bd, best_msgs, "nearest", role
                ),
                rejected_candidates=rejected,
                status=status,
                data_warnings=p_info["data_warnings"],
            )
        )

    return decisions


# ---------------------------------------------------------------------------
# Strategy 2: Random Eligible Deployment (Fair Comparison Baseline)
# ---------------------------------------------------------------------------


def random_deployment(
    fires: Sequence[Union[FireIncident, Mapping[str, Any]]],
    agents: Sequence[BaseAgent],
    seed: int = 42,
    config: Optional[SimulationConfig] = None,
    apply_assignments: bool = True,
    role: str = AssignmentRole.PRIMARY_SUPPRESSION.value,
    skip_fire_ids: Optional[set[str]] = None,
) -> List[DeploymentDecision]:
    """Randomly select among eligible agents with a reproducible seed."""
    rng = random.Random(seed)
    cfg = config or SimulationConfig()
    weights = OptimizationWeights()
    active_fires = _active_fires_list(fires)
    skip = skip_fire_ids or set()
    assigned_ids: set[str] = set()
    decisions: List[DeploymentDecision] = []

    shuffled_fires = list(active_fires)
    rng.shuffle(shuffled_fires)

    for fire in shuffled_fires:
        if fire.fire_id in skip:
            continue
        p_info = calculate_fire_priority(fire)
        eligible: List[Tuple[BaseAgent, ScoringBreakdown, Dict[str, str]]] = []
        rejected: List[RejectedCandidate] = []

        for agent in agents:
            ok, bd, rej, msgs = _evaluate_candidate(
                agent, fire, p_info, weights, cfg, role=role, already_assigned_ids=assigned_ids
            )
            if ok and bd is not None:
                eligible.append((agent, bd, msgs))
            elif rej is not None:
                rejected.append(rej)

        if not eligible:
            decisions.append(
                DeploymentDecision(
                    decision_id=_next_decision_id(),
                    fire_id=fire.fire_id,
                    strategy="random",
                    role=role,
                    fire_priority=p_info["priority_score"],
                    fire_priority_label=p_info["priority_label"],
                    reason=f"No eligible agent available for Fire {fire.fire_id}.",
                    rejected_candidates=rejected,
                    status=DecisionStatus.NO_AGENT_AVAILABLE.value,
                    data_warnings=p_info["data_warnings"],
                )
            )
            continue

        chosen_idx = rng.randrange(len(eligible))
        best_agent, best_bd, best_msgs = eligible[chosen_idx]
        for idx, (alt_agent, alt_bd, _) in enumerate(eligible):
            if idx == chosen_idx:
                continue
            rejected.append(
                RejectedCandidate(
                    agent_id=alt_agent.agent_id,
                    agent_type=alt_agent.agent_type.value,
                    stage="random_not_selected",
                    reason=f"Eligible but not drawn by seeded random baseline (seed={seed}).",
                    distance_km=alt_bd.distance_km,
                    score=alt_bd.weighted_score,
                )
            )

        assigned_ids.add(best_agent.agent_id)
        status = _apply_assignment_if_requested(apply_assignments, best_agent, fire, role, best_bd)
        decisions.append(
            DeploymentDecision(
                decision_id=_next_decision_id(),
                fire_id=fire.fire_id,
                strategy="random",
                role=role,
                selected_agent_id=best_agent.agent_id,
                selected_agent_type=best_agent.agent_type.value,
                selected_agent_name=best_agent.name,
                fire_priority=p_info["priority_score"],
                fire_priority_label=p_info["priority_label"],
                distance_km=best_bd.distance_km,
                distance_source=best_bd.distance_source,
                estimated_travel_time_min=best_bd.estimated_travel_time_min,
                accessibility_result=best_msgs["accessibility"],
                resource_result=best_msgs["resource"],
                capability_result=best_msgs["capability"],
                optimization_score=best_bd.weighted_score,
                score_breakdown=best_bd,
                reason=_build_selection_explanation(
                    best_agent, fire, p_info, best_bd, best_msgs, "random", role
                ),
                rejected_candidates=rejected,
                status=status,
                data_warnings=p_info["data_warnings"],
            )
        )

    return decisions


# ---------------------------------------------------------------------------
# Strategy 3: Intelligent Weighted Multi-Agent Optimized Deployment
# ---------------------------------------------------------------------------


def _assign_role_coordinated(
    sorted_fires: List[Tuple[FireIncident, Dict[str, Any]]],
    agents: Sequence[BaseAgent],
    weights: OptimizationWeights,
    cfg: SimulationConfig,
    role: str,
    assigned_ids: set[str],
    apply_assignments: bool,
    skip_fire_ids: set[str],
) -> List[DeploymentDecision]:
    """Coordinated priority-ordered allocation for a specific role.

    Uses a scarcity-aware adjustment so aerial helicopters are preserved for
    remote/critical fires when road-bound fire engines score competitively on
    good-access fires. Modular hook allows plugging in a global linear sum
    assignment solver later.
    """
    decisions: List[DeploymentDecision] = []
    remote_high_fires_left = sum(
        1
        for f, p in sorted_fires
        if f.fire_id not in skip_fire_ids
        and (f.accessibility in {"poor", "none"} or f.terrain_type == "air_only")
        and p["priority_score"] >= 0.55
    )

    for fire, p_info in sorted_fires:
        if fire.fire_id in skip_fire_ids:
            continue

        is_remote_fire = fire.accessibility in {"poor", "none"} or fire.terrain_type == "air_only"
        eligible: List[Tuple[float, BaseAgent, ScoringBreakdown, Dict[str, str]]] = []
        rejected: List[RejectedCandidate] = []

        for agent in agents:
            ok, bd, rej, msgs = _evaluate_candidate(
                agent, fire, p_info, weights, cfg, role=role, already_assigned_ids=assigned_ids
            )
            if ok and bd is not None:
                # Coordination tie-adjustment: preserve scarce helicopters for unserved remote fires
                coord_score = bd.weighted_score
                if (
                    role == AssignmentRole.PRIMARY_SUPPRESSION.value
                    and agent.agent_type.value == "helicopter"
                    and not is_remote_fire
                    and remote_high_fires_left > 0
                ):
                    coord_score -= 0.08
                eligible.append((coord_score, agent, bd, msgs))
            elif rej is not None:
                rejected.append(rej)

        if not eligible:
            decisions.append(
                DeploymentDecision(
                    decision_id=_next_decision_id(),
                    fire_id=fire.fire_id,
                    strategy="optimized",
                    role=role,
                    fire_priority=p_info["priority_score"],
                    fire_priority_label=p_info["priority_label"],
                    reason=(
                        f"No eligible agent available for Fire {fire.fire_id} ({role.replace('_', ' ')}). "
                        f"{len(rejected)} candidate(s) evaluated and rejected."
                    ),
                    rejected_candidates=rejected,
                    status=DecisionStatus.NO_AGENT_AVAILABLE.value,
                    data_warnings=p_info["data_warnings"],
                )
            )
            continue

        # Sort descending by coordinated score, tie-break by shorter travel time
        eligible.sort(key=lambda item: (-item[0], item[2].estimated_travel_time_min))
        best_coord, best_agent, best_bd, best_msgs = eligible[0]

        for alt_coord, alt_agent, alt_bd, _ in eligible[1:]:
            note = (
                f"Lower coordinated score ({alt_bd.weighted_score:.3f} vs {best_bd.weighted_score:.3f} "
                f"for selected {best_agent.agent_id})."
            )
            if alt_coord < alt_bd.weighted_score:
                note += " Scarcity reserve applied to keep aerial unit available for remote/high-risk fire."
            rejected.append(
                RejectedCandidate(
                    agent_id=alt_agent.agent_id,
                    agent_type=alt_agent.agent_type.value,
                    stage="lower_score",
                    reason=note,
                    distance_km=alt_bd.distance_km,
                    score=alt_bd.weighted_score,
                )
            )

        assigned_ids.add(best_agent.agent_id)
        if is_remote_fire and best_agent.agent_type.value == "helicopter":
            remote_high_fires_left = max(0, remote_high_fires_left - 1)

        status = _apply_assignment_if_requested(apply_assignments, best_agent, fire, role, best_bd)
        decisions.append(
            DeploymentDecision(
                decision_id=_next_decision_id(),
                fire_id=fire.fire_id,
                strategy="optimized",
                role=role,
                selected_agent_id=best_agent.agent_id,
                selected_agent_type=best_agent.agent_type.value,
                selected_agent_name=best_agent.name,
                fire_priority=p_info["priority_score"],
                fire_priority_label=p_info["priority_label"],
                distance_km=best_bd.distance_km,
                distance_source=best_bd.distance_source,
                estimated_travel_time_min=best_bd.estimated_travel_time_min,
                accessibility_result=best_msgs["accessibility"],
                resource_result=best_msgs["resource"],
                capability_result=best_msgs["capability"],
                optimization_score=best_bd.weighted_score,
                score_breakdown=best_bd,
                reason=_build_selection_explanation(
                    best_agent, fire, p_info, best_bd, best_msgs, "optimized", role
                ),
                rejected_candidates=rejected,
                status=status,
                data_warnings=p_info["data_warnings"],
            )
        )

    return decisions


def optimized_deployment(
    fires: Sequence[Union[FireIncident, Mapping[str, Any]]],
    agents: Sequence[BaseAgent],
    weights: Optional[Union[OptimizationWeights, Mapping[str, float]]] = None,
    config: Optional[SimulationConfig] = None,
    apply_assignments: bool = True,
    assign_support_roles: bool = True,
    skip_fire_ids: Optional[set[str]] = None,
    skip_firebreak_ids: Optional[set[str]] = None,
    skip_monitoring_ids: Optional[set[str]] = None,
) -> List[DeploymentDecision]:
    """Perform coordinated, risk-prioritised multi-agent deployment.

    Steps:
        1. Rank active fires by normalized Risk Priority (highest first).
        2. Allocate primary suppression units (GroundCrew, FireEngine, Helicopter)
           using the configurable weighted scoring model and scarcity awareness.
        3. Optionally allocate Bulldozers for firebreak support on high-spread /
           high-severity accessible fires.
        4. Optionally allocate Drones for thermal/perimeter monitoring on highest
           priority unmonitored fires.
        5. Guarantee zero duplicate assignments across all roles.
    """
    cfg = config or SimulationConfig()
    if isinstance(weights, OptimizationWeights):
        opt_weights = weights.normalized()
    elif isinstance(weights, Mapping):
        opt_weights = OptimizationWeights(
            risk_weight=float(weights.get("risk_weight", 0.50)),
            accessibility_weight=float(weights.get("accessibility_weight", 0.30)),
            resource_weight=float(weights.get("resource_weight", 0.20)),
        ).normalized()
    else:
        opt_weights = OptimizationWeights().normalized()

    active_fires = _active_fires_list(fires)
    scored_fires = [(f, calculate_fire_priority(f)) for f in active_fires]
    scored_fires.sort(key=lambda item: (-item[1]["priority_score"], -item[0].fire_intensity))

    assigned_ids: set[str] = set()
    skip_primary = set(skip_fire_ids or set())

    decisions = _assign_role_coordinated(
        sorted_fires=scored_fires,
        agents=agents,
        weights=opt_weights,
        cfg=cfg,
        role=AssignmentRole.PRIMARY_SUPPRESSION.value,
        assigned_ids=assigned_ids,
        apply_assignments=apply_assignments,
        skip_fire_ids=skip_primary,
    )

    if assign_support_roles:
        # Bulldozer firebreak support for high/critical or fast-spreading accessible fires
        skip_fb = set(skip_firebreak_ids or set())
        firebreak_targets = [
            (f, p)
            for f, p in scored_fires
            if f.fire_id not in skip_fb
            and f.firebreak_progress_pct < 100.0
            and f.accessibility in {"good", "moderate"}
            and (p["priority_score"] >= 0.52 or f.spread_rate >= 1.5)
        ]
        if firebreak_targets:
            fb_decisions = _assign_role_coordinated(
                sorted_fires=firebreak_targets,
                agents=agents,
                weights=opt_weights,
                cfg=cfg,
                role=AssignmentRole.FIREBREAK_SUPPORT.value,
                assigned_ids=assigned_ids,
                apply_assignments=apply_assignments,
                skip_fire_ids=set(),
            )
            decisions.extend(
                [d for d in fb_decisions if d.status != DecisionStatus.NO_AGENT_AVAILABLE.value]
            )

        # Drone monitoring for highest-priority unmonitored active fires
        skip_mon = set(skip_monitoring_ids or set())
        recon_targets = [
            (f, p) for f, p in scored_fires if f.fire_id not in skip_mon and f.monitored_by is None
        ]
        if recon_targets:
            mon_decisions = _assign_role_coordinated(
                sorted_fires=recon_targets,
                agents=agents,
                weights=opt_weights,
                cfg=cfg,
                role=AssignmentRole.MONITORING.value,
                assigned_ids=assigned_ids,
                apply_assignments=apply_assignments,
                skip_fire_ids=set(),
            )
            decisions.extend(
                [d for d in mon_decisions if d.status != DecisionStatus.NO_AGENT_AVAILABLE.value]
            )

    return decisions


# ---------------------------------------------------------------------------
# Dynamic Agent Reallocation
# ---------------------------------------------------------------------------


def reallocate_agents(
    fires: Sequence[Union[FireIncident, Mapping[str, Any]]],
    agents: Sequence[BaseAgent],
    trigger_reason: str = "periodic_reassessment",
    weights: Optional[Union[OptimizationWeights, Mapping[str, float]]] = None,
    config: Optional[SimulationConfig] = None,
    auto_apply: bool = False,
) -> List[ReallocationRecommendation]:
    """Evaluate dynamic reassignment options WITHOUT blindly interrupting missions.

    Triggers handled:
        - new fire appeared
        - fire severity escalated
        - wind conditions changed
        - agent became unavailable
        - resources dropped below safe threshold
        - assigned fire was contained
    """
    cfg = config or SimulationConfig()
    if isinstance(weights, OptimizationWeights):
        opt_weights = weights.normalized()
    elif isinstance(weights, Mapping):
        opt_weights = OptimizationWeights(
            risk_weight=float(weights.get("risk_weight", 0.50)),
            accessibility_weight=float(weights.get("accessibility_weight", 0.30)),
            resource_weight=float(weights.get("resource_weight", 0.20)),
        ).normalized()
    else:
        opt_weights = OptimizationWeights().normalized()
    norm_fires = [normalize_fire_input(f) for f in fires]
    fire_map = {f.fire_id: f for f in norm_fires}
    active_fires = [f for f in norm_fires if f.is_active]
    active_ids = {f.fire_id for f in active_fires}
    priority_map = {f.fire_id: calculate_fire_priority(f) for f in norm_fires}

    recommendations: List[ReallocationRecommendation] = []
    covered_primary_fires = {
        a.assigned_fire_id
        for a in agents
        if a.assigned_fire_id in active_ids and a.assigned_role == AssignmentRole.PRIMARY_SUPPRESSION.value
    }
    unassigned_active = sorted(
        [f for f in active_fires if f.fire_id not in covered_primary_fires],
        key=lambda x: -priority_map[x.fire_id]["priority_score"],
    )

    # 1. Check active agents whose fire is contained or resources are critical
    for agent in agents:
        if agent.availability == AvailabilityStatus.UNAVAILABLE.value:
            if agent.assigned_fire_id:
                recommendations.append(
                    ReallocationRecommendation(
                        recommendation_id=_next_realloc_id(),
                        trigger_reason="agent_unavailable",
                        agent_id=agent.agent_id,
                        agent_type=agent.agent_type.value,
                        current_fire_id=agent.assigned_fire_id,
                        proposed_fire_id=None,
                        action="recall_to_base",
                        score_delta=0.0,
                        current_mission_progress_pct=agent.mission_progress_pct,
                        should_interrupt=True,
                        explanation=f"{agent.agent_id} is unavailable; release assignment from {agent.assigned_fire_id} and seek replacement.",
                    )
                )
            continue

        if agent.assigned_fire_id is None:
            continue

        cur_fire = fire_map.get(agent.assigned_fire_id)
        if cur_fire is None or not cur_fire.is_active:
            recommendations.append(
                ReallocationRecommendation(
                    recommendation_id=_next_realloc_id(),
                    trigger_reason="fire_contained",
                    agent_id=agent.agent_id,
                    agent_type=agent.agent_type.value,
                    current_fire_id=agent.assigned_fire_id,
                    proposed_fire_id=unassigned_active[0].fire_id if unassigned_active else None,
                    action="recall_to_base",
                    score_delta=0.0,
                    current_mission_progress_pct=100.0,
                    should_interrupt=True,
                    explanation=f"Assigned fire {agent.assigned_fire_id} is already contained; release {agent.agent_id} for return/redeployment.",
                )
            )
            if auto_apply:
                agent.release(AvailabilityStatus.AVAILABLE.value)
            continue

        # Check critical resource depletion
        low_res_msg = None
        if agent.uses_water and agent.water_capacity > 0 and (agent.remaining_water / agent.water_capacity) * 100.0 <= cfg.low_resource_critical_pct:
            low_res_msg = f"water at {(agent.remaining_water / agent.water_capacity) * 100.0:.1f}%"
        elif agent.uses_fuel and agent.fuel_capacity > 0 and (agent.remaining_fuel / agent.fuel_capacity) * 100.0 <= cfg.low_resource_critical_pct:
            low_res_msg = f"fuel at {(agent.remaining_fuel / agent.fuel_capacity) * 100.0:.1f}%"
        elif agent.uses_battery and agent.battery_capacity > 0 and (agent.remaining_battery / agent.battery_capacity) * 100.0 <= cfg.low_resource_critical_pct:
            low_res_msg = f"battery at {(agent.remaining_battery / agent.battery_capacity) * 100.0:.1f}%"

        if low_res_msg:
            recommendations.append(
                ReallocationRecommendation(
                    recommendation_id=_next_realloc_id(),
                    trigger_reason="insufficient_resources",
                    agent_id=agent.agent_id,
                    agent_type=agent.agent_type.value,
                    current_fire_id=agent.assigned_fire_id,
                    proposed_fire_id=None,
                    action="recall_to_base",
                    score_delta=0.0,
                    current_mission_progress_pct=agent.mission_progress_pct,
                    should_interrupt=True,
                    explanation=f"{agent.agent_id} has critically low {low_res_msg}; recommend safe return to base for replenishment.",
                )
            )
            if auto_apply:
                agent.release(AvailabilityStatus.RETURNING.value)
            continue

        # 2. Evaluate whether an unserved higher-priority fire justifies interrupting
        if unassigned_active and agent.assigned_role == AssignmentRole.PRIMARY_SUPPRESSION.value:
            target = unassigned_active[0]
            cur_p = priority_map[cur_fire.fire_id]["priority_score"]
            tgt_p = priority_map[target.fire_id]["priority_score"]

            cap_ok, _, _ = agent.check_capability(target, role=AssignmentRole.PRIMARY_SUPPRESSION.value)
            acc_ok, _, _ = agent.check_accessibility(target)
            res_ok, _, _, _ = evaluate_mission_feasibility(agent, target, config=cfg)

            if not (cap_ok and acc_ok and res_ok):
                continue

            delta = round(tgt_p - cur_p, 4)
            is_protected = agent.mission_progress_pct >= cfg.reallocation_progress_protection_pct or cur_fire.containment_pct >= 70.0
            should_switch = (delta >= cfg.reallocation_min_score_delta) and not is_protected

            if should_switch:
                explanation = (
                    f"Fire {target.fire_id} (priority {tgt_p:.2f}) significantly outweighs {cur_fire.fire_id} "
                    f"(priority {cur_p:.2f}, Δ=+{delta:.2f}), and {agent.agent_id} is only "
                    f"{agent.mission_progress_pct:.0f}% through its current mission. Reassignment recommended."
                )
                action = "reassign"
            else:
                reason_bits = []
                if is_protected:
                    reason_bits.append(
                        f"{cur_fire.fire_id} is near completion ({cur_fire.containment_pct:.0f}% contained / {agent.mission_progress_pct:.0f}% progress)"
                    )
                if delta < cfg.reallocation_min_score_delta:
                    reason_bits.append(f"priority gain Δ={delta:+.2f} is below threshold ({cfg.reallocation_min_score_delta:.2f})")
                explanation = (
                    f"Recommend KEEPING {agent.agent_id} on {cur_fire.fire_id} rather than interrupting for {target.fire_id} "
                    f"because {'; '.join(reason_bits)}."
                )
                action = "keep_current"

            rec = ReallocationRecommendation(
                recommendation_id=_next_realloc_id(),
                trigger_reason=trigger_reason,
                agent_id=agent.agent_id,
                agent_type=agent.agent_type.value,
                current_fire_id=cur_fire.fire_id,
                proposed_fire_id=target.fire_id,
                action=action,
                score_delta=delta,
                current_mission_progress_pct=round(agent.mission_progress_pct, 1),
                should_interrupt=should_switch,
                explanation=explanation,
            )
            recommendations.append(rec)

            if auto_apply and should_switch:
                agent.release(AvailabilityStatus.AVAILABLE.value)
                agent.assign_fire(target, role=AssignmentRole.PRIMARY_SUPPRESSION.value)
                unassigned_active.pop(0)

    # 3. Recommend reserve dispatches for remaining unserved fires
    if unassigned_active:
        available_reserve = [a for a in agents if a.is_available]
        if available_reserve:
            reserve_decisions = optimized_deployment(
                fires=unassigned_active,
                agents=available_reserve,
                weights=opt_weights,
                config=cfg,
                apply_assignments=auto_apply,
                assign_support_roles=False,
            )
            for d in reserve_decisions:
                if d.selected_agent_id:
                    recommendations.append(
                        ReallocationRecommendation(
                            recommendation_id=_next_realloc_id(),
                            trigger_reason=trigger_reason,
                            agent_id=d.selected_agent_id,
                            agent_type=d.selected_agent_type or "",
                            current_fire_id=None,
                            proposed_fire_id=d.fire_id,
                            action="dispatch_reserve",
                            score_delta=round(d.optimization_score or 0.0, 4),
                            current_mission_progress_pct=0.0,
                            should_interrupt=False,
                            explanation=f"Dispatch available reserve {d.selected_agent_id} to unserved Fire {d.fire_id}: {d.reason}",
                        )
                    )

    return recommendations


# ---------------------------------------------------------------------------
# Integration Result Serializer
# ---------------------------------------------------------------------------


def get_deployment_results(decisions: Sequence[DeploymentDecision]) -> Dict[str, Any]:
    """Serialize deployment decisions into a clean JSON-ready summary dictionary
    suitable for direct consumption by other team modules or Streamlit views.
    """
    assigned = [d for d in decisions if d.selected_agent_id is not None]
    unassigned = [d for d in decisions if d.selected_agent_id is None]

    # Build both full multi-role lists AND primary-preferred summary per fire
    # so support units (bulldozers/drones) never overwrite primary suppression.
    all_by_fire: Dict[str, List[Dict[str, Any]]] = {}
    primary_by_fire: Dict[str, Dict[str, Any]] = {}
    for d in assigned:
        entry = {
            "agent_id": d.selected_agent_id,
            "agent_type": d.selected_agent_type,
            "role": d.role,
            "score": d.optimization_score,
            "distance_km": d.distance_km,
            "distance_source": d.distance_source,
            "eta_min": d.estimated_travel_time_min,
            "status": d.status,
        }
        all_by_fire.setdefault(d.fire_id, []).append(entry)
        if d.fire_id not in primary_by_fire or d.role == AssignmentRole.PRIMARY_SUPPRESSION.value:
            primary_by_fire[d.fire_id] = entry

    return {
        "generated_at": utc_now_iso(),
        "total_decisions": len(decisions),
        "assigned_count": len(assigned),
        "unassigned_count": len(unassigned),
        "decisions": [d.to_dict() for d in decisions],
        "assignments_by_fire": primary_by_fire,
        "all_assignments_by_fire": all_by_fire,
    }
