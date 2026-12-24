import json
from pathlib import Path

import numpy as np
import pytest

from core.resource_manager import ResourceManager
from core.fire_priority_analyzer import FirePriorityAnalyzer
from core.resource_allocator import ResourceAllocator
from core.route_optimizer import RouteOptimizer
from core.evacuation_planner import EvacuationPlanner
from core.decision_engine import DecisionEngine


def resources(count=3):
    result = []
    for index in range(count):
        result.append(
            {
                "id": f"team_{index}",
                "type": "fire_team",
                "capacity": 10,
                "available": True,
                "location": {"row": index, "col": 0},
            }
        )
    result.extend(
        [
            {"id": "engine_1", "type": "fire_engine", "capacity": 8, "available": True, "location": {"row": 0, "col": 0}},
            {"id": "tank_1", "type": "water_tanker", "capacity": 10000, "available": True, "location": {"row": 0, "col": 1}},
            {"id": "drone_1", "type": "drone", "capacity": 1, "available": True, "location": {"row": 0, "col": 0}},
        ]
    )
    return result


def prediction(risk=90, spread=0.8):
    return {
        "current_risk_score": risk,
        "predicted_spread_probability": spread,
        "high_risk_coordinates": [
            {"row": 5, "col": 5, "spread_probability": spread},
            {"row": 10, "col": 12, "spread_probability": spread * 0.8},
        ],
        "threatened_settlements": [
            {"name": "Synthetic Town", "row": 6, "col": 6, "radius": 2}
        ],
        "threatened_infrastructure": [
            {"name": "Synthetic Road", "row": 10, "col": 13, "radius": 1}
        ],
    }


def test_resource_registration():
    manager = ResourceManager(resources())
    assert manager.get_resource("team_0")["type"] == "fire_team"


def test_resource_reservation_prevents_duplicate_assignment():
    manager = ResourceManager(resources(1))
    assert manager.reserve("team_0", "zone_1")
    assert not manager.reserve("team_0", "zone_2")


def test_resource_release():
    manager = ResourceManager(resources(1))
    manager.reserve("team_0", "zone_1")
    assert manager.release("team_0")
    assert "team_0" not in manager.assignments


def test_resource_reassignment():
    manager = ResourceManager(resources(1))
    assert manager.reassign("team_0", "zone_2")
    assert manager.assignments["team_0"] == "zone_2"


def test_invalid_resource_type():
    manager = ResourceManager()
    with pytest.raises(ValueError):
        manager.register_resource(
            {"id": "x", "type": "aircraft", "capacity": 1, "available": True}
        )


def test_priority_analyzer_ranks_multiple_zones():
    zones = FirePriorityAnalyzer().analyze(prediction())
    assert len(zones) == 2
    assert zones[0]["response_priority"] >= zones[1]["response_priority"]


def test_priority_scores_bounded():
    zones = FirePriorityAnalyzer().analyze(prediction(risk=200, spread=2))
    assert all(0 <= zone["response_priority"] <= 100 for zone in zones)


def test_priority_analyzer_invalid_weights():
    with pytest.raises(ValueError):
        FirePriorityAnalyzer(risk_weight=0.5, intensity_weight=0.5)


def test_resource_allocator_multiple_zones():
    manager = ResourceManager(resources(5))
    allocator = ResourceAllocator(manager)
    zones = FirePriorityAnalyzer().analyze(prediction())
    allocation = allocator.allocate(zones)
    assert len(allocation["allocations"]) == 2
    assert allocation["allocations"]


def test_limited_resources_shortage():
    manager = ResourceManager(
        [
            {"id": "team_1", "type": "fire_team", "capacity": 10, "available": True, "location": {"row": 0, "col": 0}}
        ]
    )
    allocator = ResourceAllocator(manager)
    zones = [
        {"zone_id": "a", "row": 1, "col": 1, "response_priority": 90},
        {"zone_id": "b", "row": 20, "col": 20, "response_priority": 80},
    ]
    allocation = allocator.allocate(zones)
    assert allocation["resource_shortages"]


def test_resources_not_assigned_twice():
    manager = ResourceManager(resources(5))
    allocator = ResourceAllocator(manager)
    zones = [
        {"zone_id": "a", "row": 1, "col": 1, "response_priority": 90},
        {"zone_id": "b", "row": 2, "col": 2, "response_priority": 80},
    ]
    allocation = allocator.allocate(zones)
    ids = [
        item["resource_id"]
        for zone in allocation["allocations"]
        for item in zone["recommended_resources"]
    ]
    assert len(ids) == len(set(ids))


def test_route_shortest_path():
    graph = {
        "base": [("a", 2), ("b", 5)],
        "a": [("base", 2), ("zone", 2)],
        "b": [("base", 5), ("zone", 10)],
        "zone": [("a", 2), ("b", 10)],
    }
    optimizer = RouteOptimizer(graph)
    route = optimizer.shortest_route("base", "zone")
    assert route["verified"]
    assert route["route"] == ["base", "a", "zone"]


def test_route_blocked_alternative():
    graph = {
        "base": [("a", 1), ("b", 2)],
        "a": [("base", 1), ("zone", 1)],
        "b": [("base", 2), ("zone", 1)],
        "zone": [("a", 1), ("b", 1)],
    }
    optimizer = RouteOptimizer(graph)
    optimizer.block_edge("base", "a")
    route = optimizer.shortest_route("base", "zone")
    assert route["route"] == ["base", "b", "zone"]


def test_route_blocked_no_route():
    graph = {"base": [("zone", 1)], "zone": [("base", 1)]}
    optimizer = RouteOptimizer(graph)
    optimizer.block_edge("base", "zone")
    route = optimizer.shortest_route("base", "zone")
    assert not route["verified"]


def test_evacuation_without_verified_destination():
    planner = EvacuationPlanner(RouteOptimizer())
    result = planner.plan(
        [{"name": "Town", "row": 6, "col": 6, "node": "town"}],
        [{"row": 5, "col": 5, "response_priority": 80}],
    )
    recommendation = result["evacuation_recommendations"][0]
    assert recommendation["route_status"] == "no_verified_safe_route"
    assert not recommendation["recommend_evacuation"]


def test_evacuation_with_verified_route():
    graph = {
        "town": [("safe", 3)],
        "safe": [("town", 3)],
    }
    optimizer = RouteOptimizer(graph)
    planner = EvacuationPlanner(
        optimizer,
        [{"id": "safe_zone", "node": "safe", "capacity": 1000, "accessible": True}],
    )
    result = planner.plan(
        [{"name": "Town", "row": 6, "col": 6, "node": "town"}],
        [{"row": 5, "col": 5, "response_priority": 80}],
    )
    routes = result["evacuation_recommendations"][0]["verified_routes"]
    assert len(routes) == 1


def test_evacuation_invalid_coordinate():
    planner = EvacuationPlanner()
    with pytest.raises(ValueError):
        planner.plan([{"name": "Town", "row": 1.5, "col": 2}], [])


def test_decision_engine_json_structure():
    manager = ResourceManager(resources())
    engine = DecisionEngine(
        resource_manager=manager,
        cell_size_m=30,
    )
    result = engine.generate_decision(prediction())
    required = {
        "priority_fire_zones",
        "zone_risk_scores",
        "recommended_firefighting_resources",
        "resource_allocation_status",
        "estimated_response_times",
        "recommended_routes",
        "threatened_settlements",
        "evacuation_priority",
        "resource_shortages",
        "explanation",
    }
    assert required.issubset(result)
    assert result["decision_status"] == "human_approval_required"


def test_decision_engine_resource_shortage():
    manager = ResourceManager()
    engine = DecisionEngine(resource_manager=manager)
    result = engine.generate_decision(prediction())
    assert result["resource_shortages"]
    assert result["resource_allocation_status"] == "insufficient_resources"


def test_decision_engine_updates_when_wind_conditions_change():
    engine = DecisionEngine(resource_manager=ResourceManager(resources()))
    high = prediction(risk=95, spread=0.9)
    low = prediction(risk=20, spread=0.1)
    high_result = engine.generate_decision(high)
    low_result = engine.generate_decision(low)
    assert high_result["priority_fire_zones"][0]["response_priority"] >= low_result[
        "priority_fire_zones"
    ][0]["response_priority"]


def test_result_is_json_serializable(tmp_path: Path):
    engine = DecisionEngine(resource_manager=ResourceManager(resources()))
    result = engine.generate_decision(prediction())
    path = tmp_path / "decision.json"
    path.write_text(json.dumps(result), encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8")) == result


def test_priority_allocation_assigns_high_priority_first():
    manager = ResourceManager(
        [
            {"id": "team_1", "type": "fire_team", "capacity": 10, "available": True, "location": {"row": 0, "col": 0}},
        ]
    )
    allocator = ResourceAllocator(manager)
    zones = [
        {"zone_id": "low", "row": 1, "col": 1, "response_priority": 30},
        {"zone_id": "high", "row": 2, "col": 2, "response_priority": 90},
    ]
    allocation = allocator.allocate(zones)
    high = next(item for item in allocation["allocations"] if item["zone_id"] == "high")
    low = next(item for item in allocation["allocations"] if item["zone_id"] == "low")
    assert high["status"] in ("fully_allocated", "partially_allocated")
    assert not low["recommended_resources"]


def test_dynamic_resource_synchronization():
    manager = ResourceManager(
        [
            {"id": "team_1", "type": "fire_team", "capacity": 10, "available": True, "location": {"row": 0, "col": 0}},
        ]
    )
    manager.synchronize_resources(
        [
            {"id": "team_1", "type": "fire_team", "capacity": 20, "available": False, "location": {"row": 5, "col": 5}},
        ]
    )
    resource = manager.get_resource("team_1")
    assert not resource["available"]
    assert resource["capacity"] == 20
    assert resource["location"] == {"row": 5, "col": 5}


def test_evacuation_destination_capacity():
    graph = {"town": [("safe", 1)], "safe": [("town", 1)]}
    planner = EvacuationPlanner(
        RouteOptimizer(graph),
        [{"id": "safe", "node": "safe", "capacity": 1, "accessible": True}],
    )
    settlements = [
        {"name": "Town A", "row": 1, "col": 1, "node": "town"},
        {"name": "Town B", "row": 2, "col": 2, "node": "town"},
    ]
    zones = [{"row": 1, "col": 1, "response_priority": 80}]
    result = planner.plan(settlements, zones)
    routes = [
        item["verified_routes"][0]
        for item in result["evacuation_recommendations"]
        if item["verified_routes"]
    ]
    assert len(routes) == 1


def test_priority_analyzer_handles_scalar_threat_payload():
    result = FirePriorityAnalyzer().analyze(
        {
            "current_risk_score": 80,
            "predicted_spread_probability": 0.7,
            "high_risk_coordinates": [{"row": 5, "col": 5, "spread_probability": 0.7}],
            "threatened_settlements": ["town-a"],
            "threatened_infrastructure": [],
        }
    )
    assert len(result) == 1


def test_decision_engine_returns_approval_workflow():
    result = DecisionEngine(
        resource_manager=ResourceManager(resources())
    ).generate_decision(prediction())
    assert result["approval"]["status"] == "pending_human_approval"
    assert result["decision_status"] == "human_approval_required"
