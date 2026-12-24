"""Grid-based multi-agent firefighting coordination & lifecycle for Mission 01."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix


class AgentStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    ASSIGNED = "ASSIGNED"
    MOVING = "MOVING"
    SUPPRESSING = "SUPPRESSING"
    COOLDOWN = "COOLDOWN"


@dataclass
class FirefightingUnit:
    """Explicitly constrained firefighting unit operating on the 64x64x100m grid."""

    unit_id: str
    unit_type: str  # "fire_engine" | "ground_crew" | "helicopter" | "water_tanker"
    row: int
    col: int
    travel_speed_m_per_min: float
    suppression_capacity: int  # max cells extinguished/treated per suppression step
    suppression_radius_cells: int
    max_resource: float  # water/suppressant units
    remaining_resource: float
    resource_cost_per_suppression: float
    cooldown_steps: int = 1
    dispatch_delay_min: float = 0.0
    setup_delay_min: float = 0.0
    status: AgentStatus = AgentStatus.AVAILABLE
    assigned_target: Optional[tuple[int, int]] = None
    cooldown_remaining: int = 0
    dispatch_remaining_min: float = 0.0
    setup_remaining_min: float = 0.0
    operational_phase: str = "AVAILABLE"
    last_reassigned_step: int = -10
    total_distance_m: float = 0.0
    total_consumed: float = 0.0
    suppressed_cells_count: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "unit_id": self.unit_id,
            "unit_type": self.unit_type,
            "row": self.row,
            "col": self.col,
            "status": self.status.value,
            "assigned_target": list(self.assigned_target) if self.assigned_target else None,
            "travel_speed_m_per_min": self.travel_speed_m_per_min,
            "suppression_capacity": self.suppression_capacity,
            "remaining_resource": round(self.remaining_resource, 2),
            "max_resource": self.max_resource,
            "cooldown_remaining": self.cooldown_remaining,
            "total_distance_m": round(self.total_distance_m, 1),
            "total_consumed": round(self.total_consumed, 2),
            "suppressed_cells_count": self.suppressed_cells_count,
        }


def default_mission01_fleet(grid_shape: tuple[int, int] = (64, 64)) -> list[FirefightingUnit]:
    """Create a realistic, resource-limited firefighting fleet on the 64x64 grid."""
    rows, cols = grid_shape
    return [
        FirefightingUnit(
            unit_id="ENG-01",
            unit_type="fire_engine",
            row=max(0, rows // 4),
            col=max(0, cols // 4),
            travel_speed_m_per_min=450.0,  # ~27 km/h off-highway/forest road
            suppression_capacity=3,
            suppression_radius_cells=1,
            max_resource=120.0,
            remaining_resource=120.0,
            resource_cost_per_suppression=15.0,
            cooldown_steps=1,
        ),
        FirefightingUnit(
            unit_id="ENG-02",
            unit_type="fire_engine",
            row=min(rows - 1, (3 * rows) // 4),
            col=max(0, cols // 4),
            travel_speed_m_per_min=450.0,
            suppression_capacity=3,
            suppression_radius_cells=1,
            max_resource=120.0,
            remaining_resource=120.0,
            resource_cost_per_suppression=15.0,
            cooldown_steps=1,
        ),
        FirefightingUnit(
            unit_id="CREW-01",
            unit_type="ground_crew",
            row=max(0, rows // 4),
            col=min(cols - 1, (3 * cols) // 4),
            travel_speed_m_per_min=150.0,  # ~9 km/h foot/utility
            suppression_capacity=2,
            suppression_radius_cells=1,
            max_resource=80.0,
            remaining_resource=80.0,
            resource_cost_per_suppression=10.0,
            cooldown_steps=1,
        ),
        FirefightingUnit(
            unit_id="HELI-01",
            unit_type="helicopter",
            row=min(rows - 1, (3 * rows) // 4),
            col=min(cols - 1, (3 * cols) // 4),
            travel_speed_m_per_min=1800.0,  # ~108 km/h aerial
            suppression_capacity=5,
            suppression_radius_cells=2,
            max_resource=150.0,
            remaining_resource=150.0,
            resource_cost_per_suppression=25.0,
            cooldown_steps=1,
        ),
        FirefightingUnit(
            unit_id="TANK-01",
            unit_type="water_tanker",
            row=rows // 2,
            col=max(0, cols // 8),
            travel_speed_m_per_min=350.0,
            suppression_capacity=4,
            suppression_radius_cells=1,
            max_resource=200.0,
            remaining_resource=200.0,
            resource_cost_per_suppression=20.0,
            cooldown_steps=1,
        ),
    ]


def default_realistic_mission01_fleet(
    grid_shape: tuple[int, int] = (64, 64),
    *,
    dispatch_scale: float = 1.0,
    setup_scale: float = 1.0,
    max_units: int = 5,
) -> list[FirefightingUnit]:
    """Realistic fleet with documented synthetic dispatch and setup/deployment delays."""
    base = default_mission01_fleet(grid_shape)
    delays = {
        "fire_engine": (2.0, 3.0),
        "ground_crew": (2.5, 4.0),
        "helicopter": (4.0, 1.0),
        "water_tanker": (3.0, 3.5),
    }
    for u in base:
        d_m, s_m = delays.get(u.unit_type, (2.0, 3.0))
        u.dispatch_delay_min = round(d_m * float(dispatch_scale), 2)
        u.setup_delay_min = round(s_m * float(setup_scale), 2)
    return base[: max(1, min(len(base), int(max_units)))]


class GridAgentCoordinator:
    """Coordinate firefighting unit lifecycle and apply interventions to Member 2."""

    def __init__(
        self,
        units: list[FirefightingUnit],
        cell_size_m: float = 100.0,
        road_tortuosity_factor: float = 1.0,
    ) -> None:
        self.units = units
        self.cell_size_m = float(cell_size_m)
        self.road_tortuosity_factor = max(1.0, float(road_tortuosity_factor))
        self.optimization_history: list[dict[str, Any]] = []
        self.reassignment_audit: list[dict[str, Any]] = []

    def _distance_m(self, r1: int, c1: int, r2: int, c2: int, *, unit_type: str = "helicopter") -> float:
        euclid = float(np.hypot((r2 - r1) * self.cell_size_m, (c2 - c1) * self.cell_size_m))
        if unit_type == "helicopter":
            return euclid
        return euclid * self.road_tortuosity_factor

    def _eligible_units(self, *, allow_reassign_moving: bool = False) -> list[FirefightingUnit]:
        eligible: list[FirefightingUnit] = []
        for u in self.units:
            if u.remaining_resource < u.resource_cost_per_suppression:
                continue
            if u.status == AgentStatus.AVAILABLE:
                eligible.append(u)
            elif allow_reassign_moving and u.status in (AgentStatus.ASSIGNED, AgentStatus.MOVING):
                eligible.append(u)
        return eligible

    def assign_static(self, targets: list[tuple[int, int]]) -> dict[str, Any]:
        """Assign AVAILABLE units once to fixed nearest targets without conflict."""
        eligible = self._eligible_units(allow_reassign_moving=False)
        used_targets: set[tuple[int, int]] = set()
        assignments: list[dict[str, Any]] = []
        for u in eligible:
            remaining_targets = [t for t in targets if t not in used_targets]
            if not remaining_targets:
                break
            best_t = min(
                remaining_targets,
                key=lambda t: self._distance_m(u.row, u.col, t[0], t[1]),
            )
            used_targets.add(best_t)
            u.assigned_target = best_t
            u.status = AgentStatus.ASSIGNED
            u.dispatch_remaining_min = u.dispatch_delay_min
            u.setup_remaining_min = u.setup_delay_min
            u.operational_phase = "DISPATCHING" if u.dispatch_delay_min > 0 else "EN_ROUTE"
            dist_m = self._distance_m(u.row, u.col, best_t[0], best_t[1])
            assignments.append(
                {
                    "unit_id": u.unit_id,
                    "target": list(best_t),
                    "distance_m": round(dist_m, 1),
                    "eta_min": round(dist_m / max(u.travel_speed_m_per_min, 1e-3), 2),
                }
            )
        rec = {
            "method": "static_nearest",
            "optimal": False,
            "assignments": assignments,
            "unallocated_units": [u.unit_id for u in self.units if u.assigned_target is None],
        }
        self.optimization_history.append(rec)
        return rec

    def assign_milp(
        self,
        scored_targets: list[tuple[int, int, float]],
        *,
        allow_reassign_moving: bool = False,
    ) -> dict[str, Any]:
        """Solve global constrained MILP assignment maximizing risk reduction minus travel cost."""
        eligible = self._eligible_units(allow_reassign_moving=allow_reassign_moving)
        # Keep targets not already locked by a SUPPRESSING unit
        locked_targets = {
            u.assigned_target
            for u in self.units
            if u.status == AgentStatus.SUPPRESSING and u.assigned_target is not None
        }
        targets = [t for t in scored_targets if (t[0], t[1]) not in locked_targets]
        if not eligible or not targets:
            rec = {
                "method": "scipy_milp_highs",
                "optimal": True,
                "assignments": [],
                "unallocated_units": [u.unit_id for u in eligible],
            }
            self.optimization_history.append(rec)
            return rec

        # Build decision variables (u_idx, t_idx, utility, dist_m, eta_min)
        variables: list[tuple[int, int, float, float, float]] = []
        for ui, u in enumerate(eligible):
            for ti, (tr, tc, risk_val) in enumerate(targets):
                dist_m = self._distance_m(u.row, u.col, tr, tc)
                eta_min = dist_m / max(u.travel_speed_m_per_min, 1e-3)
                # Utility rewards high risk * unit capacity and penalizes travel time
                utility = max(
                    0.01,
                    float(risk_val) * float(u.suppression_capacity) * 20.0 - 0.8 * eta_min,
                )
                variables.append((ui, ti, utility, dist_m, eta_min))

        n_vars = len(variables)
        c = np.array([-v[2] for v in variables], dtype=np.float64)
        integrality = np.ones(n_vars, dtype=np.int32)
        bounds = Bounds(np.zeros(n_vars), np.ones(n_vars))

        rows_i: list[int] = []
        cols_i: list[int] = []
        vals: list[float] = []
        rhs: list[float] = []
        c_row = 0

        # At most 1 target per unit
        for ui in range(len(eligible)):
            for vi, (v_ui, *_rest) in enumerate(variables):
                if v_ui == ui:
                    rows_i.append(c_row)
                    cols_i.append(vi)
                    vals.append(1.0)
            rhs.append(1.0)
            c_row += 1

        # At most 1 unit per target cell (conflict prevention)
        for ti in range(len(targets)):
            for vi, (_v_ui, v_ti, *_rest) in enumerate(variables):
                if v_ti == ti:
                    rows_i.append(c_row)
                    cols_i.append(vi)
                    vals.append(1.0)
            rhs.append(1.0)
            c_row += 1

        A = csr_matrix((vals, (rows_i, cols_i)), shape=(c_row, n_vars))
        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=LinearConstraint(A, lb=np.zeros(c_row), ub=np.asarray(rhs)),
        )

        assignments: list[dict[str, Any]] = []
        assigned_units: set[int] = set()
        if res.success and res.x is not None:
            for vi, val in enumerate(res.x):
                if val > 0.5:
                    ui, ti, util, dist_m, eta_min = variables[vi]
                    u = eligible[ui]
                    tr, tc, _ = targets[ti]
                    u.assigned_target = (tr, tc)
                    if u.status == AgentStatus.AVAILABLE:
                        u.dispatch_remaining_min = u.dispatch_delay_min
                        u.setup_remaining_min = u.setup_delay_min
                    u.status = AgentStatus.ASSIGNED
                    u.operational_phase = "DISPATCHING" if u.dispatch_remaining_min > 0 else "EN_ROUTE"
                    assigned_units.add(ui)
                    assignments.append(
                        {
                            "unit_id": u.unit_id,
                            "target": [tr, tc],
                            "distance_m": round(dist_m, 1),
                            "eta_min": round(eta_min, 2),
                            "expected_utility": round(util, 2),
                        }
                    )

        rec = {
            "method": "scipy_milp_highs",
            "optimal": bool(res.success),
            "assignments": assignments,
            "unallocated_units": [
                eligible[ui].unit_id for ui in range(len(eligible)) if ui not in assigned_units
            ],
        }
        self.optimization_history.append(rec)
        return rec

    def step_units(self, controller, dt_seconds: float) -> dict[str, Any]:
        """Advance every unit through its lifecycle and apply suppression to Member 2."""
        dt_min = float(dt_seconds) / 60.0
        total_suppressed = 0
        step_distance_m = 0.0
        step_consumed = 0.0
        state_grid = controller.fire.get_state()
        rows, cols = state_grid.shape

        for u in self.units:
            if u.status == AgentStatus.COOLDOWN:
                u.cooldown_remaining -= 1
                u.operational_phase = "REPLENISHING"
                if u.cooldown_remaining <= 0:
                    u.cooldown_remaining = 0
                    u.assigned_target = None
                    u.status = AgentStatus.AVAILABLE
                    u.operational_phase = "AVAILABLE"
                u.history.append({"status": u.status.value, "phase": u.operational_phase, "row": u.row, "col": u.col})
                continue

            avail_min = dt_min
            if u.status in (AgentStatus.ASSIGNED, AgentStatus.MOVING):
                if u.assigned_target is None:
                    u.status = AgentStatus.AVAILABLE
                    u.operational_phase = "AVAILABLE"
                    continue

                # Phase 1: Dispatch delay (cannot move or suppress)
                if u.dispatch_remaining_min > 0.0:
                    spent = min(avail_min, u.dispatch_remaining_min)
                    u.dispatch_remaining_min -= spent
                    avail_min -= spent
                    u.operational_phase = "DISPATCHING"
                    if u.dispatch_remaining_min > 0.0 or avail_min <= 1e-6:
                        u.history.append({"status": u.status.value, "phase": u.operational_phase, "row": u.row, "col": u.col})
                        continue

                # Phase 2: Travel to target
                tr, tc = u.assigned_target
                dist_m = self._distance_m(u.row, u.col, tr, tc, unit_type=u.unit_type)
                if dist_m > self.cell_size_m * 0.5:
                    max_move_m = u.travel_speed_m_per_min * avail_min
                    if dist_m <= max_move_m:
                        travel_used_min = dist_m / max(u.travel_speed_m_per_min, 1e-3)
                        avail_min = max(0.0, avail_min - travel_used_min)
                        u.total_distance_m += dist_m
                        step_distance_m += dist_m
                        u.row, u.col = tr, tc
                        u.operational_phase = "SETTING_UP" if u.setup_remaining_min > 0 else "SUPPRESSING"
                    else:
                        frac = max_move_m / dist_m
                        new_r = max(0, min(rows - 1, int(round(u.row + frac * (tr - u.row)))))
                        new_c = max(0, min(cols - 1, int(round(u.col + frac * (tc - u.col)))))
                        moved_m = self._distance_m(u.row, u.col, new_r, new_c, unit_type=u.unit_type)
                        u.total_distance_m += moved_m
                        step_distance_m += moved_m
                        u.row, u.col = new_r, new_c
                        u.status = AgentStatus.MOVING
                        u.operational_phase = "EN_ROUTE"
                        u.history.append({"status": u.status.value, "phase": u.operational_phase, "row": u.row, "col": u.col})
                        continue
                else:
                    u.row, u.col = tr, tc

                # Phase 3: Setup & deployment delay upon arrival
                if u.setup_remaining_min > 0.0:
                    spent = min(avail_min, u.setup_remaining_min)
                    u.setup_remaining_min -= spent
                    avail_min -= spent
                    u.operational_phase = "SETTING_UP"
                    if u.setup_remaining_min > 0.0 or avail_min <= 1e-6:
                        u.status = AgentStatus.MOVING
                        u.history.append({"status": u.status.value, "phase": u.operational_phase, "row": u.row, "col": u.col})
                        continue

                u.status = AgentStatus.SUPPRESSING
                u.operational_phase = "SUPPRESSING"

            if u.status == AgentStatus.SUPPRESSING:
                if u.remaining_resource >= u.resource_cost_per_suppression:
                    rad = u.suppression_radius_cells
                    r0, r1 = max(0, u.row - rad), min(rows, u.row + rad + 1)
                    c0, c1 = max(0, u.col - rad), min(cols, u.col + rad + 1)
                    burning_coords = np.argwhere(controller.fire.get_state()[r0:r1, c0:c1] == 1)
                    extinguish_mask = np.zeros((rows, cols), dtype=bool)
                    treated = 0
                    for br, bc in burning_coords[: u.suppression_capacity]:
                        extinguish_mask[r0 + int(br), c0 + int(bc)] = True
                        treated += 1
                    extinguished = int(controller.fire.extinguish(extinguish_mask))
                    # Also dampen unburned perimeter fuel in radius (fireline wet-down)
                    unburned_patch = (controller.fire.get_state()[r0:r1, c0:c1] == 0) & (
                        controller.landscape.is_burnable[r0:r1, c0:c1]
                    )
                    if np.any(unburned_patch):
                        moisture_slice = controller.fuel.fuel_moisture[r0:r1, c0:c1]
                        moisture_slice[unburned_patch] = np.minimum(
                            0.85, moisture_slice[unburned_patch] + 0.25
                        )
                        controller.fuel.calculate_flammability()
                    u.remaining_resource = max(
                        0.0, u.remaining_resource - u.resource_cost_per_suppression
                    )
                    u.total_consumed += u.resource_cost_per_suppression
                    step_consumed += u.resource_cost_per_suppression
                    u.suppressed_cells_count += extinguished
                    total_suppressed += extinguished
                    if u.cooldown_steps > 0:
                        u.status = AgentStatus.COOLDOWN
                        u.cooldown_remaining = u.cooldown_steps
                    else:
                        u.assigned_target = None
                        u.status = AgentStatus.AVAILABLE
                else:
                    u.assigned_target = None
                    u.status = AgentStatus.AVAILABLE

            u.history.append({"status": u.status.value, "row": u.row, "col": u.col})

        return {
            "suppressed_cells": total_suppressed,
            "step_distance_m": round(step_distance_m, 1),
            "step_consumed": round(step_consumed, 2),
            "units": [u.to_dict() for u in self.units],
        }

    def reassess_and_reallocate(
        self,
        scored_targets: list[tuple[int, int, float]],
        *,
        trigger_event: str,
        event_detail: str = "",
        reassignment_penalty: float = 12.0,
        blocked_targets: set[tuple[int, int]] | None = None,
        failed_unit_ids: set[str] | None = None,
        step_idx: int = 0,
    ) -> dict[str, Any]:
        """Event-driven reassessment: evaluate moving/assigned units against new threats with safety & cost checks."""
        blocked = blocked_targets or set()
        failed = failed_unit_ids or set()

        for u in self.units:
            if u.unit_id in failed:
                u.remaining_resource = 0.0
                u.assigned_target = None
                u.status = AgentStatus.COOLDOWN

        filtered_targets = [(r, c, s) for (r, c, s) in scored_targets if (r, c) not in blocked]
        if not filtered_targets:
            rec = {
                "step": step_idx,
                "trigger_event": trigger_event,
                "event_detail": event_detail,
                "unit_id": None,
                "previous_assignment": None,
                "proposed_assignment": None,
                "travel_already_completed_m": 0.0,
                "additional_travel_m": 0.0,
                "reason": "No accessible unblocked targets",
                "expected_benefit": 0.0,
                "estimated_cost": 0.0,
                "constraint_check": "PASSED",
                "approved": False,
                "executed": False,
                "decision": "NO_ACTION",
            }
            self.reassignment_audit.append(rec)
            return {"executed_reassignments": 0, "decisions": [rec]}

        prev_targets = {u.unit_id: u.assigned_target for u in self.units}
        prev_statuses = {u.unit_id: u.status for u in self.units}
        prev_phases = {u.unit_id: u.operational_phase for u in self.units}
        target_score_map = {(r, c): float(s) for (r, c, s) in filtered_targets}
        milp_res = self.assign_milp(filtered_targets, allow_reassign_moving=True)

        executed = 0
        decisions: list[dict[str, Any]] = []
        for u in self.units:
            old_t = prev_targets.get(u.unit_id)
            new_t = u.assigned_target
            if old_t is not None and new_t == old_t:
                u.status = prev_statuses[u.unit_id]
                u.operational_phase = prev_phases[u.unit_id]
            elif old_t is not None and new_t is not None and old_t != new_t:
                old_score = target_score_map.get(old_t, 0.2) * u.suppression_capacity * 20.0
                new_score = target_score_map.get(new_t, 0.2) * u.suppression_capacity * 20.0
                dist_old = self._distance_m(u.row, u.col, old_t[0], old_t[1], unit_type=u.unit_type)
                dist_new = self._distance_m(u.row, u.col, new_t[0], new_t[1], unit_type=u.unit_type)
                benefit = round(new_score - old_score, 2)
                cost = round(reassignment_penalty + max(0.0, (dist_new - dist_old) / max(u.travel_speed_m_per_min, 1e-3)) * 0.8, 2)
                safe = u.remaining_resource >= u.resource_cost_per_suppression and new_t not in blocked
                anti_osc = (step_idx - u.last_reassigned_step) >= 2 or ("RESOURCE_FAILURE" in trigger_event) or ("ROUTE_BLOCKED" in trigger_event)
                if safe and anti_osc and benefit > cost:
                    executed += 1
                    u.last_reassigned_step = step_idx
                    decision = "EXECUTED"
                    approved = True
                    reason = f"Net benefit ({benefit} > cost {cost}) under {trigger_event}"
                else:
                    # Restore exact prior assignment & status to prevent silent overwrite or oscillation
                    u.assigned_target = old_t
                    u.status = prev_statuses[u.unit_id]
                    u.operational_phase = prev_phases[u.unit_id]
                    decision = "REJECTED"
                    approved = False
                    if not safe:
                        reason = "Safety/resource constraint failed"
                    elif not anti_osc:
                        reason = "Anti-oscillation cooldown active"
                    else:
                        reason = "Insufficient net benefit over reassignment penalty"
                rec = {
                    "step": step_idx,
                    "trigger_event": trigger_event,
                    "event_detail": event_detail,
                    "unit_id": u.unit_id,
                    "previous_assignment": list(old_t),
                    "proposed_assignment": list(new_t),
                    "travel_already_completed_m": round(u.total_distance_m, 1),
                    "additional_travel_m": round(max(0.0, dist_new - dist_old), 1),
                    "reason": reason,
                    "expected_benefit": benefit,
                    "estimated_cost": cost,
                    "constraint_check": "PASSED" if safe else "BLOCKED",
                    "approved": approved,
                    "executed": approved,
                    "decision": decision,
                }
                self.reassignment_audit.append(rec)
                decisions.append(rec)

        return {"executed_reassignments": executed, "decisions": decisions, "milp": milp_res}
