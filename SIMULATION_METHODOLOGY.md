# THE FIRELINE — Simulation Methodology

- **Grid & Physics (`mission01`, `core`):** `64 × 64` cells at `100m` resolution (`4,096 ha` domain, `EPSG:32643`). Canonical simulation interval is `600s` (`10 min`), with `120s` (`2 min`) operational substeps in `evaluate_operational_credibility_suite()` so fire spreads continuously while units dispatch, travel, and set up.
- **Resource Lifecycle (`mission01/agent_coordinator.py`):** Units transition through `AVAILABLE -> DISPATCHING -> EN_ROUTE -> SETTING_UP -> SUPPRESSING -> REPLENISHING`. Suppression is blocked until dispatch delay, travel (`road_tortuosity_factor = 1.35` for ground vehicles, `1.0` for helicopters), and setup delay finish.
- **Adaptive Reassessment (`reassess_and_reallocate`):** Triggered by `WIND_SHIFT`, `SECONDARY_IGNITION`, `RESOURCE_FAILURE`, and `ROUTE_BLOCKED`. Enforces a 2-step anti-oscillation cooldown and `benefit > reassignment_penalty + travel_delta_cost` before executing reassignment.
- **BLACKOUT (`synthetic_firms/blackout_pipeline.py`):** Enforces `available_step <= checkpoint_step` with zero future packet or blind label leakage.
