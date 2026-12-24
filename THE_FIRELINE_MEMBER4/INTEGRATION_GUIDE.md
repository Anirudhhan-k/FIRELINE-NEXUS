# INTEGRATION GUIDE — Connecting Member 4 to THE FIRELINE

This document explains how the team lead and Members 1–3 can integrate **Member 4 (Multi-Agent System & Intelligent Firefighting Coordination)** without modifying Member 4 internals or depending on `app.py`.

---

## 1. Module Architecture & Zero-UI Boundary

All core logic is completely decoupled from Streamlit:

- `models.py` — Input/output contracts and adapter helpers.
- `agents.py` — Agent instantiation, capabilities, distance/travel estimation.
- `resource_manager.py` — Consumption math, mission feasibility, alerts, replenishment.
- `optimizer.py` — Priority scoring, Nearest/Random/Optimized deployment, reallocation, Explainable AI.
- `simulation_engine.py` — Optional stepwise execution loop & commander override workflow.
- `strategy_comparison.py` — Fair benchmark runner + chart generators.

The final combined team dashboard does **not** have to use Member 4's `app.py`; it can import and invoke the functions below directly.

---

## 2. Fire Input Schema (From Simulator / Prediction Modules)

Pass a list of Python dictionaries (or `FireIncident` objects) to any optimizer or simulator function.

### Mandatory Fields

| Field | Type | Description |
|---|---|---|
| `fire_id` | `str` | Unique fire identifier (e.g., `"F01"`) |
| `latitude` | `float` | WGS-84 latitude in decimal degrees |
| `longitude` | `float` | WGS-84 longitude in decimal degrees |

### Optional Fields (Supported With Documented Defaults)

| Field | Type | Default if Omitted | Notes |
|---|---|---|---|
| `severity` | `str` | `"moderate"` | One of `low`, `moderate`, `high`, `critical` |
| `fire_intensity` | `float` | `55.0` | Normalized 0–100 intensity scale |
| `fire_area` | `float` | `10.0` | Active fire area in hectares |
| `spread_rate` | `float` | `1.2` | Rate of spread in ha/hr |
| `wind_speed` | `float` | `15.0` | Wind speed in km/h |
| `wind_direction` | `str` | `"NE"` | Compass string (`N`, `NE`, `E`, ...) |
| `accessibility` | `str` | `"moderate"` | `good`, `moderate`, `poor`, or `none` |
| `terrain_type` | `str` | `"mixed_forest"` | Descriptive tag (`forest_road`, `steep_ridge`, `air_only`, ...) |
| `vulnerable_assets` | `float` | `0.50` | 0–1 proximity score for homes/infrastructure/watershed |
| `risk_score` | `float \| None` | Derived | If provided (0–1) by prediction model, blended 55% external + 45% intrinsic |
| `predicted_spread` | `float \| None` | Derived | Projected spread area (ha) from Member 2/3 |
| `road_distance_km` | `float \| None` | `None` | Optional fire-level road distance from staging depot |
| `road_distance_km_by_agent` | `dict[str, float]` | `{}` | Optional exact road distance (km) keyed by `agent_id` |
| `travel_time_min_by_agent` | `dict[str, float]` | `{}` | Optional exact travel time (min) keyed by `agent_id` |

> **Transparency Guarantee:** Every omitted optional field is recorded in `FireIncident.missing_fields` and `FireIncident.assumed_defaults` and surfaced in `DeploymentDecision.data_warnings`. Missing information is never silently treated as verified observation.

---

## 3. Agent Output Schema

Every agent implements `.to_dict()`, returning:

```json
{
  "agent_id": "H01",
  "name": "Heli-Hawk 1",
  "agent_type": "helicopter",
  "current_position": {"latitude": 11.402, "longitude": 76.69},
  "availability": "en_route",
  "assigned_fire_id": "F03",
  "assigned_role": "primary_suppression",
  "mission_status": "en_route",
  "remaining_resources": {
    "water": {"applicable": true, "remaining": 2500.0, "capacity": 2500.0, "pct": 100.0, "unit": "L"},
    "fuel": {"applicable": true, "remaining": 820.0, "capacity": 900.0, "pct": 91.1, "unit": "L"},
    "battery": {"applicable": false, "remaining": null, "capacity": null, "pct": null, "unit": "%"}
  }
}
```

---

## 4. Public Reusable Functions & Exact Signatures

### `agents.py`
- `create_agents(records=None, csv_path=None, is_simulated=True) -> List[BaseAgent]`
- `get_available_agents(agents, agent_type=None, require_water_suppression=False, require_firebreak=False, require_monitoring=False) -> List[BaseAgent]`
- `calculate_distance(lat1, lon1, lat2, lon2) -> float` (Haversine distance in km)
- `estimate_travel_metrics(agent, fire, road_distance_multiplier=1.25) -> Dict[str, Any]`

### `resource_manager.py`
- `update_agent_resources(agent, water_consumed=0.0, fuel_consumed=0.0, battery_consumed=0.0, allow_clamp=False, reason="manual_update", manager=None) -> Dict[str, Any]`
- `evaluate_mission_feasibility(agent, fire, config=None) -> Tuple[bool, float, str, Dict[str, Any]]`

### `optimizer.py`
- `calculate_fire_priority(fire) -> Dict[str, Any]`
- `nearest_deployment(fires, agents, config=None, apply_assignments=True, role="primary_suppression", skip_fire_ids=None) -> List[DeploymentDecision]`
- `optimized_deployment(fires, agents, weights=None, config=None, apply_assignments=True, assign_support_roles=True, skip_fire_ids=None, skip_firebreak_ids=None, skip_monitoring_ids=None) -> List[DeploymentDecision]`
- `reallocate_agents(fires, agents, trigger_reason="periodic_reassessment", weights=None, config=None, auto_apply=False) -> List[ReallocationRecommendation]`
- `get_deployment_results(decisions) -> Dict[str, Any]`

### `strategy_comparison.py`
- `compare_strategies(fires=None, agents=None, scenario_name="Standard Multi-Fire", seeds=(42,), max_steps=80, step_minutes=5.0, weights=None, config=None, assign_support_roles=True, save_outputs=False, output_dir=None) -> Dict[str, Any]`

---

## 5. End-to-End Integration Example

```python
import sys
sys.path.insert(0, "path/to/THE_FIRELINE_MEMBER4")

from models import OptimizationWeights, fires_from_records
from agents import create_agents, get_available_agents
from optimizer import (
    calculate_fire_priority,
    optimized_deployment,
    reallocate_agents,
    get_deployment_results,
)
from resource_manager import update_agent_resources

# 1. Receive raw fire + prediction output from Members 1, 2, 3
incoming_fires = [
    {
        "fire_id": "F101",
        "latitude": 11.462,
        "longitude": 76.651,
        "severity": "critical",
        "fire_intensity": 91.0,
        "fire_area": 28.0,
        "spread_rate": 3.1,
        "wind_speed": 34.0,
        "wind_direction": "NE",
        "accessibility": "poor",
        "risk_score": 0.92,          # optional from prediction model
        "predicted_spread": 49.0,    # optional from spread predictor
    },
    {
        "fire_id": "F102",
        "latitude": 11.410,
        "longitude": 76.705,
        # Minimal input example — optional fields automatically defaulted & flagged
    },
]

fires = fires_from_records(incoming_fires, is_simulated=False)

# 2. Initialize fleet (from CSV, custom records, or bundled defaults)
agents = create_agents()

# 3. Run intelligent weighted deployment (default weights: 0.50 / 0.30 / 0.20)
decisions = optimized_deployment(
    fires=fires,
    agents=agents,
    weights=OptimizationWeights(risk_weight=0.50, accessibility_weight=0.30, resource_weight=0.20),
    apply_assignments=True,
    assign_support_roles=True,
)

# 4. Retrieve clean JSON-serializable output for the unified app
results = get_deployment_results(decisions)
print(results["assignments_by_fire"])      # primary-preferred summary per fire
print(results["all_assignments_by_fire"])  # full list of ALL roles per fire (suppression, firebreak, monitoring)

# 5. Later, when prediction/simulator detects a wind shift or new fire:
reallocation_recs = reallocate_agents(
    fires=fires,
    agents=agents,
    trigger_reason="wind_conditions_changed",
    auto_apply=False,
)
```

---

## 6. Connecting to the Final Team Streamlit App

In the unified multi-member Streamlit application:

1. Import `WildfireCoordinationSimulator` (from `simulation_engine.py`) and store it inside `st.session_state["member4_sim"]`.
2. Whenever Member 1/2/3 produces updated fire JSON/DataFrame rows, convert them with `fires_from_records(..., is_simulated=False)` and update `sim.fires` (or call `sim.inject_new_fire(...)` for incremental detections).
3. Call `sim.dispatch_unserved_fires(strategy="optimized", apply_immediately=False)` to display explainable recommendations for commander approval, OR pass `apply_immediately=True` for autonomous dispatch.
4. Call `sim.get_snapshot()` to pull clean dictionaries for maps, KPIs, and resource gauges.
5. Call `compare_strategies(fires=..., agents=...)` to benchmark strategies on the team's actual scenario.

---

## 7. Known Assumptions & Integration Limitations

- **Coordinate System**: All coordinates must be WGS-84 decimal degrees (`latitude`, `longitude`).
- **No Built-In Road Routing API**: Unless Members 1–3 supply `road_distance_km_by_agent` or `travel_time_min_by_agent`, ground units use Haversine distance multiplied by `SimulationConfig.road_distance_multiplier` (default `1.25`) and mark `distance_source = "haversine_approximation"`.
- **Single-Base vs Multi-Base Return**: Return-reserve feasibility checks distance to the nearest staging base listed in `SimulationConfig.bases`. Customize `bases` to match the real study area.
- **Pluggable Allocator**: `_assign_role_coordinated()` in `optimizer.py` uses priority-ordered scarcity-aware assignment so it runs in milliseconds with zero heavy solver dependencies. A global linear-sum-assignment solver can be dropped in cleanly without changing public signatures.
