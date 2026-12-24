from __future__ import annotations

from typing import Mapping, Optional

import numpy as np

from .evacuation_planner import EvacuationPlanner
from .fire_priority_analyzer import FirePriorityAnalyzer
from .resource_allocator import ResourceAllocator
from .resource_manager import ResourceManager
from .route_optimizer import RouteOptimizer


class DecisionEngine:
    """Compose Module 9 results with resource, route and evacuation support."""

    def __init__(
        self,
        resource_manager: Optional[ResourceManager] = None,
        priority_analyzer: Optional[FirePriorityAnalyzer] = None,
        resource_allocator: Optional[ResourceAllocator] = None,
        route_optimizer: Optional[RouteOptimizer] = None,
        evacuation_planner: Optional[EvacuationPlanner] = None,
        cell_size_m: float = 30.0,
    ) -> None:
        if not np.isfinite(cell_size_m) or cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive")
        self.resource_manager = resource_manager or ResourceManager()
        self.priority_analyzer = priority_analyzer or FirePriorityAnalyzer()
        self.resource_allocator = resource_allocator or ResourceAllocator(
            self.resource_manager
        )
        self.route_optimizer = route_optimizer or RouteOptimizer()
        self.evacuation_planner = evacuation_planner or EvacuationPlanner(
            self.route_optimizer
        )
        self.cell_size_m = float(cell_size_m)

    def generate_decision(
        self,
        prediction: Mapping[str, object],
        *,
        fire_grid: object | None = None,
        intensity_grid: object | None = None,
        velocity_grid: object | None = None,
        settlements: object | None = None,
        resources: object | None = None,
    ) -> dict[str, object]:
        if not isinstance(prediction, Mapping):
            raise ValueError("prediction must be a mapping")
        if resources is not None:
            if not isinstance(resources, (list, tuple)):
                raise ValueError("resources must be a list")
            self.resource_manager.synchronize_resources(resources)

        zones = self.priority_analyzer.analyze(
            prediction,
            fire_grid=fire_grid,
            intensity_grid=intensity_grid,
            velocity_grid=velocity_grid,
        )
        allocation = self.resource_allocator.allocate(
            zones,
            cell_size_m=self.cell_size_m,
        )

        recommended_routes: list[dict[str, object]] = []
        for allocation_item in allocation["allocations"]:
            zone_row = int(allocation_item["row"])
            zone_col = int(allocation_item["col"])
            destination = (zone_row, zone_col)
            origin = (
                settlements[0]
                if (
                    settlements
                    and isinstance(settlements, (list, tuple))
                    and settlements
                    and isinstance(settlements[0], Mapping)
                    and "row" in settlements[0]
                )
                else None
            )
            if origin is not None:
                origin_node = (int(origin["row"]), int(origin["col"]))
                if origin_node in self.route_optimizer.graph:
                    route = self.route_optimizer.shortest_route(
                        origin_node,
                        destination,
                    )
                else:
                    route = {
                        "route": [],
                        "cost": None,
                        "status": "unverified_or_unavailable",
                        "verified": False,
                    }
            else:
                route = {
                    "route": [],
                    "cost": None,
                    "status": "unverified_or_unavailable",
                    "verified": False,
                }
            recommended_routes.append(
                {
                    "zone_id": allocation_item["zone_id"],
                    "route": route,
                    "status": route["status"],
                }
            )

        settlement_input = (
            list(settlements)
            if settlements is not None
            else list(prediction.get("threatened_settlements", []))
        )
        evacuation = self.evacuation_planner.plan(
            settlement_input,
            zones,
        )

        explanations = [
            zone["explanation"]
            for zone in zones
        ]
        return {
            "priority_fire_zones": zones,
            "zone_risk_scores": {
                str(zone["zone_id"]): float(zone["response_priority"])
                for zone in zones
            },
            "recommended_firefighting_resources": allocation["allocations"],
            "resource_allocation_status": allocation["allocation_status"],
            "optimization_solver": allocation.get("solver_info", {}),
            "estimated_response_times": {
                str(item["zone_id"]): [
                    {
                        "resource_id": resource["resource_id"],
                        "minutes": resource["estimated_response_minutes"],
                    }
                    for resource in item["recommended_resources"]
                ]
                for item in allocation["allocations"]
            },
            "recommended_routes": recommended_routes,
            "threatened_settlements": settlement_input,
            "evacuation_priority": evacuation,
            "resource_shortages": allocation["resource_shortages"],
            "explanation": explanations,
            "decision_status": "human_approval_required",
            "approval": {
                "status": "pending_human_approval",
                "approved_by": None,
                "approved_at": None,
                "approved_actions": [],
                "modified_actions": [],
                "rejected_actions": [],
            },
            "prediction_disclaimer": (
                "Decision-support prototype only. Recommendations are not "
                "autonomous emergency dispatch instructions."
            ),
        }
