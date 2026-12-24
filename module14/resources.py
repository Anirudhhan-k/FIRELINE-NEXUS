from __future__ import annotations

from typing import Any

from .infrastructure import haversine_m, record_coordinate


def allocate_resources(resources: list[dict[str, Any]], demands: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    remaining = {str(r.get("resource_id", r.get("id", i))): max(0.0, float(r.get("capacity", r.get("available_capacity", 0.0)) or 0.0)) for i, r in enumerate(resources)}
    allocations: list[dict[str, Any]] = []
    unmet: list[dict[str, Any]] = []
    ordered = sorted(demands, key=lambda x: (-float(x.get("priority_score", 0.0)), str(x.get("demand_id", x.get("name", "")))))
    for demand in ordered:
        required = max(0.0, float(demand.get("demand", demand.get("required_capacity", 1.0)) or 0.0))
        target = record_coordinate(demand)
        candidates = []
        for resource in resources:
            rid = str(resource.get("resource_id", resource.get("id", "")))
            if remaining.get(rid, 0) <= 0:
                continue
            source = record_coordinate(resource)
            distance = haversine_m(source[0], source[1], target[0], target[1]) if source and target else float("inf")
            candidates.append((distance, rid))
        if candidates:
            _, rid = min(candidates)
            assigned = min(required, remaining[rid])
            remaining[rid] -= assigned
            allocations.append({"demand_id": str(demand.get("demand_id", demand.get("name", "unknown"))), "resource_id": rid,
                                "allocated_capacity": assigned, "selection_reason": "highest priority available resource with minimum geographic distance"})
            required -= assigned
        if required > 0:
            unmet.append({"demand_id": str(demand.get("demand_id", demand.get("name", "unknown"))), "unmet_capacity": required,
                          "reason": "insufficient available resource capacity"})
    return allocations, unmet
