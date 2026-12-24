from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np

from .route_optimizer import RouteOptimizer


class EvacuationPlanner:
    """Recommend evacuation only when verified geographic/road data exists."""

    def __init__(
        self,
        route_optimizer: Optional[RouteOptimizer] = None,
        verified_destinations: Optional[Iterable[Mapping[str, object]]] = None,
    ) -> None:
        self.route_optimizer = route_optimizer or RouteOptimizer()
        self.verified_destinations: list[dict[str, object]] = []
        for destination in verified_destinations or []:
            self.add_verified_destination(destination)
        self.destination_remaining_capacity = {
            str(destination["id"]): int(destination["capacity"])
            for destination in self.verified_destinations
        }

    def add_verified_destination(
        self,
        destination: Mapping[str, object],
    ) -> dict[str, object]:
        if not isinstance(destination, Mapping):
            raise ValueError("destination must be a mapping")
        required = {"id", "node"}
        missing = required - set(destination)
        if missing:
            raise ValueError(f"destination missing fields: {sorted(missing)}")
        record = {
            "id": str(destination["id"]),
            "node": destination["node"],
            "capacity": int(destination.get("capacity", 0)),
            "accessible": bool(destination.get("accessible", False)),
        }
        if record["capacity"] < 0:
            raise ValueError("destination capacity must be non-negative")
        self.verified_destinations.append(record)
        return dict(record)

    def plan(
        self,
        settlements: Iterable[Mapping[str, object]],
        zones: Iterable[Mapping[str, object]],
        risk_threshold: float = 70.0,
    ) -> dict[str, object]:
        if not np.isfinite(risk_threshold) or not 0 <= risk_threshold <= 100:
            raise ValueError("risk_threshold must be between 0 and 100")

        recommendations: list[dict[str, object]] = []
        for settlement in settlements:
            if not isinstance(settlement, Mapping):
                raise ValueError("settlement must be a mapping")
            row = settlement.get("row")
            col = settlement.get("col")
            if (
                isinstance(row, (bool, np.bool_))
                or isinstance(col, (bool, np.bool_))
                or not isinstance(row, (int, np.integer))
                or not isinstance(col, (int, np.integer))
            ):
                raise ValueError("settlement coordinates must be integers")
            row, col = int(row), int(col)
            nearest_zone_score = 0.0
            nearest_zone = None
            for zone in zones:
                distance = np.hypot(
                    row - int(zone["row"]),
                    col - int(zone["col"]),
                )
                zone_score = float(zone["response_priority"]) - 0.2 * distance
                if zone_score > nearest_zone_score:
                    nearest_zone_score = zone_score
                    nearest_zone = zone
            threat_score = float(np.clip(nearest_zone_score, 0.0, 100.0))
            if threat_score >= risk_threshold:
                priority = "Critical"
            elif threat_score >= 50:
                priority = "High"
            elif threat_score >= 30:
                priority = "Moderate"
            else:
                priority = "Low"

            routes = []
            for destination in self.verified_destinations:
                if not destination["accessible"]:
                    continue
                remaining = self.destination_remaining_capacity.get(
                    str(destination["id"]),
                    int(destination["capacity"]),
                )
                if remaining <= 0:
                    continue
                origin = settlement.get("node")
                if origin is None:
                    continue
                route = self.route_optimizer.shortest_route(
                    origin,
                    destination["node"],
                )
                if route["verified"]:
                    routes.append(
                        {
                            "destination_id": destination["id"],
                            "route": route["route"],
                            "cost": route["cost"],
                            "verified": True,
                        }
                    )
                    if routes:
                        destination_id = str(destination["id"])
                        self.destination_remaining_capacity[destination_id] = (
                            remaining - 1
                        )
                        break
            recommendations.append(
                {
                    "settlement": str(
                        settlement.get(
                            "name",
                            f"settlement_{row}_{col}",
                        )
                    ),
                    "row": row,
                    "col": col,
                    "evacuation_priority": priority,
                    "threat_score": round(threat_score, 2),
                    "recommend_evacuation": (
                        priority in ("Critical", "High") and bool(routes)
                    ),
                    "verified_routes": routes,
                    "route_status": (
                        "verified_routes_available"
                        if routes
                        else "no_verified_safe_route"
                    ),
                    "caveat": (
                        "Decision-support recommendation only; authorities must verify "
                        "routes, conditions and safe destinations."
                    ),
                }
            )
        return {
            "evacuation_recommendations": recommendations,
            "settlement_count": len(recommendations),
            "verified_destination_count": len(
                [
                    destination
                    for destination in self.verified_destinations
                    if destination["accessible"]
                ]
            ),
        }
