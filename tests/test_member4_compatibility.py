"""Read-only compatibility contract for the frozen Member 4 package."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path


MEMBER4_DIR = Path(__file__).parents[1] / "THE_FIRELINE_MEMBER4"
if str(MEMBER4_DIR) not in sys.path:
    sys.path.insert(0, str(MEMBER4_DIR))

from agents import create_agents, get_available_agents  # noqa: E402
from models import fire_from_dict, fires_from_records  # noqa: E402
from optimizer import (  # noqa: E402
    calculate_fire_priority,
    get_deployment_results,
    nearest_deployment,
    optimized_deployment,
    reallocate_agents,
)
from resource_manager import (  # noqa: E402
    ResourceManager,
    evaluate_mission_feasibility,
    update_agent_resources,
)
from simulation_engine import WildfireCoordinationSimulator  # noqa: E402
from strategy_comparison import compare_strategies  # noqa: E402


def test_member4_documented_public_interfaces_remain_available() -> None:
    required = {
        "create_agents": create_agents,
        "get_available_agents": get_available_agents,
        "fire_from_dict": fire_from_dict,
        "fires_from_records": fires_from_records,
        "calculate_fire_priority": calculate_fire_priority,
        "nearest_deployment": nearest_deployment,
        "optimized_deployment": optimized_deployment,
        "reallocate_agents": reallocate_agents,
        "get_deployment_results": get_deployment_results,
        "update_agent_resources": update_agent_resources,
        "evaluate_mission_feasibility": evaluate_mission_feasibility,
        "ResourceManager": ResourceManager,
        "WildfireCoordinationSimulator": WildfireCoordinationSimulator,
        "compare_strategies": compare_strategies,
    }
    assert all(callable(symbol) for symbol in required.values())


def test_member4_simulator_commander_boundary_is_unchanged() -> None:
    methods = {
        name
        for name, member in inspect.getmembers(WildfireCoordinationSimulator, inspect.isfunction)
    }
    assert {
        "dispatch_unserved_fires",
        "approve_decision",
        "reject_decision",
        "manual_assign",
        "request_reassessment",
        "apply_reallocation",
        "get_snapshot",
    } <= methods


def test_member4_minimal_fire_contract_still_normalizes_inputs() -> None:
    fire = fire_from_dict(
        {"fire_id": "compat-1", "latitude": 11.4, "longitude": 76.7},
        is_simulated=False,
    )
    assert fire.fire_id == "compat-1"
    assert fire.is_simulated is False
    assert "severity" in fire.missing_fields
    assert len(fires_from_records([fire.to_dict()])) == 1
