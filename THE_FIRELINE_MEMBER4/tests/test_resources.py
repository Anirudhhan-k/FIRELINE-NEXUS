"""Automated tests for resource consumption, safety feasibility, alerts, and replenishment."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest

from agents import BulldozerAgent, DroneAgent, FireEngineAgent, GroundCrewAgent, HelicopterAgent
from models import fire_from_dict
from resource_manager import ResourceManager, evaluate_mission_feasibility, update_agent_resources


def test_water_fuel_battery_consumption_equations():
    crew = GroundCrewAgent("GC1", "Crew 1", 11.40, 76.70, water_capacity=400.0, remaining_water=400.0)
    update_agent_resources(crew, water_consumed=125.0)
    assert crew.remaining_water == pytest.approx(275.0)

    engine = FireEngineAgent("FE1", "Engine 1", 11.40, 76.70, water_capacity=3000.0, fuel_capacity=150.0)
    update_agent_resources(engine, water_consumed=500.0, fuel_consumed=30.0)
    assert engine.remaining_water == pytest.approx(2500.0)
    assert engine.remaining_fuel == pytest.approx(120.0)

    drone = DroneAgent("DR1", "Drone 1", 11.40, 76.70, battery_capacity=100.0, remaining_battery=100.0)
    update_agent_resources(drone, battery_consumed=35.5)
    assert drone.remaining_battery == pytest.approx(64.5)


def test_overconsumption_rejected_without_clamp():
    heli = HelicopterAgent("H1", "Heli 1", 11.40, 76.70, fuel_capacity=800.0, remaining_fuel=50.0)
    with pytest.raises(ValueError):
        update_agent_resources(heli, fuel_consumed=100.0, allow_clamp=False)
    assert heli.remaining_fuel == pytest.approx(50.0)


def test_mission_feasibility_checks_return_reserve():
    far_fire = fire_from_dict({"fire_id": "F_FAR", "latitude": 11.75, "longitude": 76.95, "severity": "critical"})
    low_drone = DroneAgent("DR_LOW", "Low Drone", 11.40, 76.70, remaining_battery=25.0)
    ok, score, msg, _ = evaluate_mission_feasibility(low_drone, far_fire)
    assert ok is False
    assert score == 0.0
    assert "battery" in msg.lower()

    low_dozer = BulldozerAgent("B_LOW", "Low Dozer", 11.40, 76.70, remaining_fuel=20.0)
    ok2, _, msg2, _ = evaluate_mission_feasibility(low_dozer, far_fire)
    assert ok2 is False
    assert "fuel" in msg2.lower()


def test_refill_refuel_recharge_and_alerts():
    rm = ResourceManager(warning_threshold_pct=25.0, critical_threshold_pct=12.0)
    engine = FireEngineAgent("FE1", "Engine 1", 11.40, 76.70, water_capacity=4000.0, remaining_water=400.0, fuel_capacity=160.0, remaining_fuel=30.0)
    drone = DroneAgent("DR1", "Drone 1", 11.40, 76.70, battery_capacity=100.0, remaining_battery=10.0)

    alerts = rm.check_low_resource_alerts([engine, drone])
    levels = {(a.agent_id, a.resource_type): a.level for a in alerts}
    assert levels[("FE1", "water")] == "critical"
    assert levels[("FE1", "fuel")] == "warning"
    assert levels[("DR1", "battery")] == "critical"

    assert rm.refill_water(engine) == pytest.approx(3600.0)
    assert rm.refuel(engine) == pytest.approx(130.0)
    assert rm.recharge_battery(drone) == pytest.approx(90.0)

    assert engine.remaining_water == pytest.approx(4000.0)
    assert engine.remaining_fuel == pytest.approx(160.0)
    assert drone.remaining_battery == pytest.approx(100.0)
    assert len(rm.check_low_resource_alerts([engine, drone])) == 0
    assert len(rm.history) == 3
