# FIRELINE NEXUS — Member 4: Multi-Agent System & Intelligent Firefighting Coordination

Autonomous multi-agent coordination module developed independently as **Member 4's deliverable** for:

> **THE FIRELINE – Autonomous Wildfire Simulation & Containment Intelligence**

This package is **standalone, modular, and integration-ready**. It does **not** recreate the wildfire spread simulator or prediction model developed by Members 1–3, and its core logic has **zero dependency on Streamlit** or paid APIs.

---

## Key Capabilities

1. **Five Distinct Agent Classes (`agents.py`)**
   - `GroundCrewAgent` — Ground suppression, crew size, backpack water capacity, foot terrain constraints.
   - `FireEngineAgent` — Road-bound water tanker, diesel fuel & tank tracking, road-access restriction.
   - `HelicopterAgent` — Aerial Bambi-bucket drops, aviation fuel + safe return reserve check, remote/air-only access.
   - `BulldozerAgent` — Firebreak clearing & containment support (**strictly zero water spraying**), terrain suitability check.
   - `DroneAgent` — Thermal/IR monitoring, hotspot & perimeter updates (**strictly battery-powered recon, no water suppression**).
2. **Haversine Distance + Optional Road Inputs (`agents.py`)**
   - Uses Haversine formula for geodesic distances.
   - Accepts optional road distance / travel-time overrides per agent or fire.
   - Explicitly flags straight-line GPS distance as `haversine_approximation` for ground vehicles when road inputs are absent.
3. **Intelligent Deployment & Explainable AI (`optimizer.py`)**
   - **Nearest Eligible Deployment**: Filters availability, capability, accessibility, and resource feasibility *before* picking the nearest agent.
   - **Weighted Multi-Agent Optimization**:
     ```text
     Deployment Score = (0.50 × Risk Priority)
                      + (0.30 × Accessibility Suitability)
                      + (0.20 × Resource Suitability)
     ```
     Weights are configurable and auto-normalized. Includes scarcity awareness (reserving aerial helicopters for remote/high-risk fires) and conflict-free multi-role assignment across primary suppression, bulldozer firebreaks, and drone reconnaissance.
   - **Dynamic Reallocation**: Evaluates new fires, severity escalations, wind shifts, agent faults, low resources, and contained fires — protects near-complete missions rather than blindly interrupting active units.
   - **Explainable Decisions**: Every selection states exact evaluated metrics, distance source, formula breakdown, and rejected-agent stage/reason.
4. **Resource Management (`resource_manager.py`)**
   - Tracks explicit equations:
     - `Remaining Water = Initial Water - Consumed Water`
     - `Remaining Fuel = Initial Fuel - Consumed Fuel`
     - `Remaining Battery = Initial Battery - Consumed Battery`
   - Round-trip return reserve feasibility checks, configurable warning/critical alerts, refill/refuel/recharge actions, and full transaction audit log.
5. **Closed-Loop Simulation & Human-in-the-Loop Control (`simulation_engine.py`)**
   - Feedback loop: *Fire Information → Risk Assessment → Agent Deployment → Mission Execution → Updated Fire Conditions → Optimizer Reassessment*.
   - Incident Commander actions: approve, reject, manual safety-checked override, pause, resume, reset, reassessment, dynamic event injection.
6. **Fair Strategy Comparison (`strategy_comparison.py`)**
   - Benchmarks **Random Eligible** vs **Nearest Eligible** vs **Optimized (Weighted)** on identical initial fires, identical initial fleets, and reproducible seeds.
   - Computes real metrics directly from simulation runs (no fabricated improvements) and generates Plotly + Matplotlib charts.
7. **Command-Centre Dashboard (`app.py`)**
   - Dark-navy emergency-management Streamlit UI covering Overview, Interactive Tactical Map (offline-ready + optional OpenStreetMap toggle), Agents, Deployment Centre, Resources, Strategy Comparison, Simulation Control, and Incident Commander.

---

## Project Structure

```text
THE_FIRELINE_MEMBER4/
├── agents.py               # BaseAgent + 5 agent types + Haversine & helpers
├── optimizer.py            # Priority scoring, nearest/random/optimized, reallocation, XAI
├── resource_manager.py     # Consumption, feasibility, alerts, replenishment, history
├── simulation_engine.py    # Stepwise coordination simulation & commander controls
├── strategy_comparison.py  # Reproducible Random vs Nearest vs Optimized benchmark + charts
├── models.py               # Shared data contracts, defaults, and dict<->model adapters
├── app.py                  # Interactive Streamlit command-centre dashboard
├── data/
│   ├── sample_fires.csv    # Explicitly SIMULATED multi-fire dataset
│   └── sample_agents.csv   # Explicitly SIMULATED 12-agent fleet (all 5 types)
├── outputs/                # Generated CSV, JSON & PNG comparison reports
├── tests/
│   ├── test_agents.py
│   ├── test_optimizer.py
│   └── test_resources.py
├── requirements.txt
├── README.md
└── INTEGRATION_GUIDE.md
```

---

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

Run automated tests:

```bash
pytest -v
```

Run a standalone strategy benchmark & save charts/reports to `outputs/`:

```bash
python -c "from strategy_comparison import compare_strategies; r = compare_strategies(seeds=(42, 49, 56), save_outputs=True); print(r['summary_df'].to_string(index=False))"
```

---

## Academic Assumptions & Disclaimers

- **Simulated Sample Data**: All coordinates and resource values in `data/sample_fires.csv` and `data/sample_agents.csv` are explicitly simulated training data for standalone testing and demonstration.
- **Simplified Simulation Rules**: Fire spread, intensity decay, and containment percentages in `simulation_engine.py` follow configurable illustrative rules. They are **not** a validated physical wildfire combustion model.
- **Road Approximation**: When actual road distance or travel-time matrices are not supplied, ground-vehicle distances fall back to Haversine straight-line distance multiplied by a configurable factor and are explicitly labeled `haversine_approximation`.
- **Missing Inputs**: Any omitted optional field in external fire records is logged inside `missing_fields` and `assumed_defaults` and surfaced as a data warning in decision records.
- **No External APIs Required**: Runs fully offline out of the box. The OpenStreetMap tile layer in `app.py` is strictly optional.

See [INTEGRATION_GUIDE.md](INTEGRATION_GUIDE.md) for instructions on connecting Members 1–3.
