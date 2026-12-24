"""Module 15 — Emergency Response Optimization Engine.

Builds directly on `emergency_response` (`EmergencyResponseManager` + Member 4 fleet)
without duplicating resource management or dispatch authorization.
"""

from __future__ import annotations

import math
from typing import Any

from emergency_response import (
    EmergencyResponseManager,
    allocate_equipment,
    calculate_water_requirements,
    compute_required_equipment,
    discover_nearby_resources,
    get_emergency_response_manager,
    rank_and_select_vehicles,
)
from firms.geography import haversine_km

from .models import POPULATION_INFRASTRUCTURE_CATALOG, DataProvenance, ExplainableRecommendation


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return 360.0 - d if d > 180.0 else d


class Module15Engine:
    """Emergency intelligence, evacuation planning, and multi-scenario optimization."""

    def __init__(self, manager: EmergencyResponseManager | None = None) -> None:
        self.manager = manager or get_emergency_response_manager()

    def assess_emergency_intelligence(self, incident_id: str) -> dict[str, Any]:
        inc = self.manager.get_incident(incident_id)
        plan = self.manager.build_response_plan(incident_id)

        fire_lat, fire_lon = float(inc["latitude"]), float(inc["longitude"])
        spread_dir = float(inc["predicted_spread_direction_deg"])
        exposed_assets: list[dict[str, Any]] = []

        for asset in POPULATION_INFRASTRUCTURE_CATALOG:
            dist_km = haversine_km(fire_lat, fire_lon, asset["latitude"], asset["longitude"])
            bearing = _bearing_deg(fire_lat, fire_lon, asset["latitude"], asset["longitude"])
            downwind = _angle_diff_deg(bearing, spread_dir) <= 55.0
            threat_score = round(
                min(1.0, (max(0.1, 15.0 - dist_km) / 15.0) * (1.25 if downwind else 0.75) * float(inc["fire_probability"])),
                3,
            )
            if dist_km <= 25.0:
                exposed_assets.append(
                    {
                        **asset,
                        "distance_km": round(dist_km, 2),
                        "downwind_of_spread": downwind,
                        "threat_score": threat_score,
                    }
                )
        exposed_assets.sort(key=lambda a: a["threat_score"], reverse=True)

        discovery = discover_nearby_resources(
            fire_lat, fire_lon, radius_km=100.0, vehicles=self.manager.list_vehicles()
        )
        return {
            "incident": inc,
            "threatened_assets": exposed_assets,
            "water_plan": plan["water_plan"],
            "equipment_plan": plan["equipment_plan"],
            "selected_vehicle": plan["selected_vehicle"],
            "nearby_water_sources": discovery["water_sources"],
            "provenance": {
                "incident_detection": DataProvenance.SIMULATED.value if inc["is_synthetic"] else DataProvenance.CACHED.value,
                "fleet_and_equipment": DataProvenance.SIMULATED.value,
                "water_requirement": DataProvenance.ESTIMATED.value if plan["water_plan"]["estimable"] else DataProvenance.UNAVAILABLE.value,
                "routes": DataProvenance.ESTIMATED.value,
                "population_exposure": DataProvenance.ESTIMATED.value,
            },
        }

    def plan_evacuation_corridors(self, incident_id: str) -> dict[str, Any]:
        inc = self.manager.get_incident(incident_id)
        fire_lat, fire_lon = float(inc["latitude"]), float(inc["longitude"])
        spread_dir = float(inc["predicted_spread_direction_deg"])
        fire_radius_km = max(0.3, float(inc["estimated_perimeter_m"]) / (2.0 * math.pi * 1000.0))

        corridors: list[dict[str, Any]] = []
        for asset in POPULATION_INFRASTRUCTURE_CATALOG:
            dist_km = haversine_km(fire_lat, fire_lon, asset["latitude"], asset["longitude"])
            if dist_km > 25.0:
                continue
            bearing_to_asset = _bearing_deg(fire_lat, fire_lon, asset["latitude"], asset["longitude"])
            downwind = _angle_diff_deg(bearing_to_asset, spread_dir) <= 50.0
            hub = asset["safe_assembly_hub"]
            hub_dist_km = haversine_km(asset["latitude"], asset["longitude"], hub["latitude"], hub["longitude"])
            hub_bearing = _bearing_deg(asset["latitude"], asset["longitude"], hub["latitude"], hub["longitude"])

            # Route is unsafe if it heads back toward the fire or asset is already inside spread buffer
            route_toward_fire = _angle_diff_deg(hub_bearing, (bearing_to_asset + 180.0) % 360.0) <= 35.0
            unsafe = (dist_km <= fire_radius_km + 0.8) or (downwind and route_toward_fire)
            uncertain = float(inc["uncertainty_level"]) >= 0.55

            if dist_km <= 3.0 or (dist_km <= 6.0 and downwind):
                priority = "IMMEDIATE_EVACUATION"
            elif dist_km <= 10.0:
                priority = "EVACUATION_WARNING"
            else:
                priority = "MONITOR"

            corridors.append(
                {
                    "asset_id": asset["asset_id"],
                    "zone_name": asset["name"],
                    "estimated_population": asset["estimated_population"],
                    "distance_from_fire_km": round(dist_km, 2),
                    "evacuation_priority": priority,
                    "assembly_hub": hub,
                    "estimated_route_km": round(hub_dist_km * 1.25, 2),
                    "route_status": "BLOCKED_OR_UNSAFE" if unsafe else ("UNCERTAIN" if uncertain else "ESTIMATED_OPEN"),
                    "confidence": round(max(0.15, 1.0 - float(inc["uncertainty_level"])), 2),
                    "limitations": [
                        "Route is an estimated corridor; no live road-closure or traffic feed is connected.",
                        "Confirm local police/forest clearance before ordering civilian movement.",
                    ],
                    "data_provenance": DataProvenance.ESTIMATED.value,
                }
            )

        corridors.sort(key=lambda c: c["distance_from_fire_km"])
        return {
            "incident_id": incident_id,
            "corridors": corridors,
            "data_provenance": DataProvenance.ESTIMATED.value,
        }

    def optimize_multi_scenario(
        self,
        incident_ids: list[str] | None = None,
        *,
        limited_water_factor: float = 0.45,
    ) -> dict[str, Any]:
        """Evaluate 5 optimization scenarios with explainable trade-offs."""
        all_incs = [self.manager._incidents[iid] for iid in (incident_ids or list(self.manager._incidents.keys()))]
        if not all_incs:
            raise ValueError("At least one registered incident is required for Module 15 optimization.")

        primary_inc = all_incs[0]
        ranking = rank_and_select_vehicles(self.manager._agents, primary_inc)
        feasible = [c for c in ranking["all_evaluated"] if c["availability"] == "available" and c["feasible"]]
        if not feasible:
            raise ValueError("No feasible available vehicles for optimization.")

        # 1. Minimum response time
        fastest = min(feasible, key=lambda c: c["estimated_travel_time_min"])
        # 2. Minimum resource consumption (prefer lowest water/fuel footprint still feasible)
        leanest = min(
            feasible,
            key=lambda c: (c.get("remaining_water", 0.0) if c.get("water_capacity", 0.0) > 0 else 0.0, c["travel_distance_km"]),
        )
        # 3. Maximum population protection (prioritize incident closest to highest population)
        pop_scores = []
        for inc in all_incs:
            best_pop = max(
                (
                    a["estimated_population"] / max(0.5, haversine_km(inc.latitude, inc.longitude, a["latitude"], a["longitude"]))
                    for a in POPULATION_INFRASTRUCTURE_CATALOG
                ),
                default=0.0,
            )
            pop_scores.append((inc, best_pop))
        top_pop_inc, top_pop_val = max(pop_scores, key=lambda item: item[1])

        # 4. Limited-resource emergency scenario (reduced fleet water)
        water_req = calculate_water_requirements(primary_inc, fastest)
        req_l = float(water_req.get("estimated_initial_water_liters") or 0.0)
        avail_limited = round(float(fastest.get("remaining_water", 0.0)) * limited_water_factor, 1)
        limited_shortage = max(0.0, round(req_l - avail_limited, 1))

        # 5. Multiple simultaneous fires (greedy conflict-free vehicle assignment across incidents)
        assigned_ids: set[str] = set()
        multi_assignments: list[dict[str, Any]] = []
        for inc in all_incs:
            r_inc = rank_and_select_vehicles(self.manager._agents, inc)
            avail_v = [c for c in r_inc["all_evaluated"] if c["availability"] == "available" and c["feasible"] and c["agent_id"] not in assigned_ids]
            chosen = avail_v[0] if avail_v else None
            if chosen:
                assigned_ids.add(chosen["agent_id"])
            multi_assignments.append(
                {
                    "incident_id": inc.incident_id,
                    "assigned_vehicle_id": chosen["agent_id"] if chosen else None,
                    "eta_min": chosen["estimated_travel_time_min"] if chosen else None,
                    "shortage": chosen is None,
                }
            )

        scenarios: list[ExplainableRecommendation] = [
            ExplainableRecommendation(
                scenario="min_response_time",
                reason=f"Selected {fastest['agent_id']} ({fastest['name']}) with lowest estimated travel time ({fastest['estimated_travel_time_min']} min).",
                supporting_evidence=[f"Travel distance {fastest['travel_distance_km']} km ({fastest['distance_source']})"],
                resource_requirements={"vehicle_id": fastest["agent_id"], "water_liters": water_req.get("estimated_initial_water_liters")},
                expected_benefit="Minimizes initial attack delay.",
                confidence=round(max(0.2, 1.0 - primary_inc.uncertainty_level), 2),
                uncertainties=["Road speed and traffic conditions are estimated without live traffic telemetry."],
                alternative_actions=[f"Dispatch {c['agent_id']} ({c['estimated_travel_time_min']} min)" for c in feasible[1:3]],
                provenance={"fleet": DataProvenance.SIMULATED.value, "routes": DataProvenance.ESTIMATED.value},
            ),
            ExplainableRecommendation(
                scenario="min_resource_consumption",
                reason=f"Selected {leanest['agent_id']} ({leanest['name']}) to minimize water/fuel commitment.",
                supporting_evidence=[f"Distance {leanest['travel_distance_km']} km, water {leanest['remaining_water']} L"],
                resource_requirements={"vehicle_id": leanest["agent_id"]},
                expected_benefit="Preserves heavy tanker reserves for escalation.",
                confidence=round(max(0.2, 1.0 - primary_inc.uncertainty_level), 2),
                uncertainties=["Lower water reserve increases refill frequency if fire intensity escalates."],
                alternative_actions=[f"Escalate to {fastest['agent_id']}"],
                provenance={"fleet": DataProvenance.SIMULATED.value},
            ),
            ExplainableRecommendation(
                scenario="max_population_protection",
                reason=f"Prioritized incident {top_pop_inc.incident_id} due to highest population proximity score ({top_pop_val:.1f}).",
                supporting_evidence=[f"Incident severity={top_pop_inc.incident_severity}, spread_60m={top_pop_inc.spread_60m_prob:.2f}"],
                resource_requirements={"priority_incident_id": top_pop_inc.incident_id, "vehicle_id": fastest["agent_id"]},
                expected_benefit="Protects highest-density settlements and evacuation corridors first.",
                confidence=round(max(0.2, 1.0 - top_pop_inc.uncertainty_level), 2),
                uncertainties=["Population counts are static reference estimates."],
                alternative_actions=["Trigger immediate evacuation warning for downwind zones."],
                provenance={"population": DataProvenance.ESTIMATED.value},
            ),
            ExplainableRecommendation(
                scenario="limited_resource_shortage",
                reason=f"Evaluated constrained water ({avail_limited} L available vs {req_l} L estimated demand).",
                supporting_evidence=[f"Simulated shortage deficit: {limited_shortage} L"],
                resource_requirements={"water_deficit_liters": limited_shortage, "refill_required": limited_shortage > 0},
                expected_benefit="Identifies refill/tanker deficit before dispatch.",
                confidence=0.72,
                uncertainties=["Water demand is an empirical estimate; verify hydrant capacity on scene."],
                alternative_actions=["Request secondary water tanker or stage at nearest Nilgiris water source."],
                provenance={"water_requirement": DataProvenance.ESTIMATED.value},
            ),
            ExplainableRecommendation(
                scenario="multi_incident_simultaneous",
                reason=f"Allocated {len(assigned_ids)} unique vehicles across {len(all_incs)} simultaneous incidents without double-allocation.",
                supporting_evidence=[f"Assignments: {multi_assignments}"],
                resource_requirements={"assignments": multi_assignments},
                expected_benefit="Prevents conflicting double-assignment of units.",
                confidence=0.78,
                uncertainties=["Unassigned incidents occur if simultaneous fires exceed available fleet."],
                alternative_actions=["Request mutual-aid vehicles if any incident shows shortage=True."],
                provenance={"fleet": DataProvenance.SIMULATED.value},
            ),
        ]

        return {
            "incident_count": len(all_incs),
            "requires_human_approval": True,
            "dispatch_mode": DataProvenance.SIMULATED.value,
            "scenarios": [s.__dict__ for s in scenarios],
        }
