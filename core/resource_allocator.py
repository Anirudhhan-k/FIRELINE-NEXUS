from __future__ import annotations

from time import perf_counter
from typing import Mapping, Optional

import numpy as np

try:
    from scipy.optimize import Bounds, LinearConstraint, milp
    from scipy.sparse import csr_matrix
except ImportError:  # pragma: no cover
    milp = None  # type: ignore[assignment]
    Bounds = LinearConstraint = csr_matrix = None  # type: ignore[assignment]

from .resource_manager import ResourceManager


class ResourceAllocator:
    """Constrained MILP (HiGHS) resource allocator with greedy fallback.

    Maximizes total weighted zone-priority coverage minus travel-time penalty
    subject to single-assignment, availability, and per-zone resource-type limits.
    Produces human-approval-required recommendations only.
    """

    RESOURCE_SUITABILITY = {
        "fire_team": 1.0,
        "fire_engine": 1.25,
        "water_tanker": 1.15,
        "drone": 0.75,
        "medical": 0.60,
    }

    def __init__(
        self,
        resource_manager: ResourceManager,
        speed_m_per_minute: float = 600.0,
        *,
        use_milp: bool = True,
    ) -> None:
        if not np.isfinite(speed_m_per_minute) or speed_m_per_minute <= 0:
            raise ValueError("speed_m_per_minute must be positive")
        self.resource_manager = resource_manager
        self.speed_m_per_minute = float(speed_m_per_minute)
        self.use_milp = bool(use_milp)

    @staticmethod
    def _distance_minutes(
        origin: Mapping[str, object],
        destination: Mapping[str, object],
        cell_size_m: float,
        speed_m_per_minute: float,
    ) -> float:
        distance = np.hypot(
            (int(destination["row"]) - int(origin["row"])) * cell_size_m,
            (int(destination["col"]) - int(origin["col"])) * cell_size_m,
        )
        return float(distance / speed_m_per_minute)

    @staticmethod
    def _required_types_for_priority(priority: float) -> list[str]:
        required_types = ["fire_team", "drone"]
        if priority >= 70:
            required_types += ["fire_engine", "water_tanker", "medical"]
        elif priority >= 40:
            required_types += ["fire_engine", "water_tanker"]
        return required_types

    def _solve_milp(
        self,
        ordered_zones: list[dict[str, object]],
        zone_required_types: list[list[str]],
        cell_size_m: float,
    ) -> tuple[dict[int, list[tuple[dict[str, object], float]]], dict[str, object]]:
        """Solve global resource-to-zone assignment with SciPy HiGHS MILP solver."""
        available_resources = self.resource_manager.list_available()
        variables: list[tuple[int, int, str, dict[str, object], float, float]] = []
        # (zone_idx, res_idx, resource_type, resource_dict, travel_min, utility)
        for z_idx, zone in enumerate(ordered_zones):
            priority = float(zone["response_priority"])
            z_coord = {"row": int(zone["row"]), "col": int(zone["col"])}
            req_set = set(zone_required_types[z_idx])
            for r_idx, resource in enumerate(available_resources):
                rtype = str(resource["type"])
                if rtype not in req_set:
                    continue
                travel = self._distance_minutes(
                    resource["location"],
                    z_coord,
                    cell_size_m,
                    self.speed_m_per_minute,
                )
                suitability = self.RESOURCE_SUITABILITY[rtype]
                # Ensure high-priority zone strictly dominates low-priority zone
                # even if slightly farther away, plus reward lower travel time.
                utility = max(0.01, (priority + 10.0) * suitability - 0.5 * travel)
                variables.append((z_idx, r_idx, rtype, resource, travel, utility))

        started = perf_counter()
        if not variables:
            return {}, {
                "solver": "scipy_milp_highs",
                "optimal": True,
                "solve_time_ms": round((perf_counter() - started) * 1000.0, 3),
                "objective_value": 0.0,
            }

        n_vars = len(variables)
        # milp minimizes c^T x -> negate utility
        c = np.array([-item[5] for item in variables], dtype=np.float64)
        integrality = np.ones(n_vars, dtype=np.int32)
        bounds = Bounds(np.zeros(n_vars), np.ones(n_vars))

        rows_idx: list[int] = []
        cols_idx: list[int] = []
        data_vals: list[float] = []
        rhs_ub: list[float] = []
        constraint_row = 0

        # Constraint 1: each resource assigned to at most 1 zone.
        by_resource: dict[int, list[int]] = {}
        by_zone_type: dict[tuple[int, str], list[int]] = {}
        for v_idx, (z_idx, r_idx, rtype, *_rest) in enumerate(variables):
            by_resource.setdefault(r_idx, []).append(v_idx)
            by_zone_type.setdefault((z_idx, rtype), []).append(v_idx)

        for v_list in by_resource.values():
            for v_idx in v_list:
                rows_idx.append(constraint_row)
                cols_idx.append(v_idx)
                data_vals.append(1.0)
            rhs_ub.append(1.0)
            constraint_row += 1

        # Constraint 2: each (zone, resource_type) gets at most 1 unit.
        for v_list in by_zone_type.values():
            for v_idx in v_list:
                rows_idx.append(constraint_row)
                cols_idx.append(v_idx)
                data_vals.append(1.0)
            rhs_ub.append(1.0)
            constraint_row += 1

        A = csr_matrix(
            (data_vals, (rows_idx, cols_idx)),
            shape=(constraint_row, n_vars),
        )
        constraint = LinearConstraint(
            A,
            lb=np.zeros(constraint_row, dtype=np.float64),
            ub=np.asarray(rhs_ub, dtype=np.float64),
        )
        res = milp(
            c=c,
            integrality=integrality,
            bounds=bounds,
            constraints=constraint,
        )
        solve_ms = (perf_counter() - started) * 1000.0
        if not res.success or res.x is None:
            return {}, {
                "solver": "scipy_milp_highs",
                "optimal": False,
                "solve_time_ms": round(solve_ms, 3),
                "objective_value": 0.0,
                "status_message": str(getattr(res, "message", "failed")),
            }

        assigned: dict[int, list[tuple[dict[str, object], float]]] = {}
        for v_idx, val in enumerate(res.x):
            if val > 0.5:
                z_idx, _r_idx, _rtype, resource, travel, _util = variables[v_idx]
                assigned.setdefault(z_idx, []).append((resource, travel))

        return assigned, {
            "solver": "scipy_milp_highs",
            "optimal": bool(res.status == 0),
            "solve_time_ms": round(solve_ms, 3),
            "objective_value": round(float(-res.fun), 3),
        }

    def allocate(
        self,
        zones: list[dict[str, object]],
        cell_size_m: float = 30.0,
    ) -> dict[str, object]:
        if not np.isfinite(cell_size_m) or cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive")
        self.resource_manager.reset_assignments()
        allocations: list[dict[str, object]] = []
        shortages: dict[str, int] = {}

        ordered_zones = sorted(
            zones,
            key=lambda zone: (
                -float(zone["response_priority"]),
                int(zone["row"]),
                int(zone["col"]),
            ),
        )
        zone_required_types = [
            self._required_types_for_priority(float(zone["response_priority"]))
            for zone in ordered_zones
        ]

        solver_meta: dict[str, object]
        milp_assignments: dict[int, list[tuple[dict[str, object], float]]] = {}
        used_milp = False
        if self.use_milp and milp is not None and ordered_zones:
            milp_assignments, solver_meta = self._solve_milp(
                ordered_zones,
                zone_required_types,
                cell_size_m,
            )
            used_milp = bool(solver_meta.get("optimal", False))
        else:
            solver_meta = {
                "solver": "greedy_fallback",
                "optimal": False,
                "solve_time_ms": 0.0,
            }

        for z_idx, zone in enumerate(ordered_zones):
            row, col = int(zone["row"]), int(zone["col"])
            priority = float(zone["response_priority"])
            required_types = zone_required_types[z_idx]
            recommended: list[dict[str, object]] = []

            if used_milp:
                for resource, travel in milp_assignments.get(z_idx, []):
                    resource_type = str(resource["type"])
                    if self.resource_manager.reserve(
                        str(resource["id"]),
                        str(zone["zone_id"]),
                    ):
                        recommended.append(
                            {
                                "resource_id": str(resource["id"]),
                                "resource_type": resource_type,
                                "capacity": float(resource["capacity"]),
                                "estimated_response_minutes": round(travel, 2),
                                "origin": dict(resource["location"]),
                            }
                        )
                for resource_type in required_types:
                    if not any(
                        item["resource_type"] == resource_type
                        for item in recommended
                    ):
                        shortages[resource_type] = (
                            shortages.get(resource_type, 0) + 1
                        )
            else:
                for resource_type in required_types:
                    available = self.resource_manager.list_available(resource_type)
                    if not available:
                        shortages[resource_type] = shortages.get(resource_type, 0) + 1
                        continue
                    best = None
                    best_key = None
                    for resource in available:
                        travel = self._distance_minutes(
                            resource["location"],
                            {"row": row, "col": col},
                            cell_size_m,
                            self.speed_m_per_minute,
                        )
                        suitability = self.RESOURCE_SUITABILITY[resource_type]
                        score = priority * suitability - travel
                        key = (-score, travel, str(resource["id"]))
                        if best_key is None or key < best_key:
                            best_key = key
                            best = (resource, travel)
                    if best is not None:
                        resource, travel = best
                        if self.resource_manager.reserve(
                            str(resource["id"]),
                            str(zone["zone_id"]),
                        ):
                            recommended.append(
                                {
                                    "resource_id": str(resource["id"]),
                                    "resource_type": resource_type,
                                    "capacity": float(resource["capacity"]),
                                    "estimated_response_minutes": round(travel, 2),
                                    "origin": dict(resource["location"]),
                                }
                            )
                        else:
                            shortages[resource_type] = (
                                shortages.get(resource_type, 0) + 1
                            )

            unmet_types = [
                resource_type
                for resource_type in required_types
                if not any(
                    item["resource_type"] == resource_type
                    for item in recommended
                )
            ]
            if not unmet_types:
                status = "fully_allocated"
            elif recommended:
                status = "partially_allocated"
            else:
                status = "insufficient_resources"
            allocations.append(
                {
                    "zone_id": str(zone["zone_id"]),
                    "row": row,
                    "col": col,
                    "priority_score": priority,
                    "recommended_resources": recommended,
                    "status": status,
                    "unmet_resource_types": unmet_types,
                }
            )
        return {
            "allocations": allocations,
            "resource_shortages": shortages,
            "remaining_available_resources": (
                self.resource_manager.list_available()
            ),
            "solver_info": solver_meta,
            "allocation_status": (
                "all_zones_allocated"
                if all(item["status"] == "fully_allocated" for item in allocations)
                else (
                    "partial_allocation"
                    if any(
                        item["status"] in (
                            "fully_allocated",
                            "partially_allocated",
                        )
                        for item in allocations
                    )
                    else "insufficient_resources"
                )
            ),
        }
