# THE FIRELINE — Project Overview

## Problem Statement
Wildfire response in mountainous, ecologically sensitive regions like the **Nilgiris Biosphere** suffers from fragmented observation pipelines, uncalibrated spread predictions, partial observability during sensor/telemetry outages, and static dispatch plans that fail to adapt to sudden wind shifts or secondary ignitions.

## Proposed Solution
**THE FIRELINE** is an integrated, offline-capable wildfire simulation, Earth observation, uncertainty quantification, and human-supervised emergency decision-support platform unifying:
- **Physics-Based Wildfire Simulation (`core/`, `mission01/`)**: `64×64×100m` (`EPSG:32643`) cellular automaton with terrain slope, aspect, fuel moisture, wind, and realistic dispatch/travel/setup/replenishment unit phases.
- **THE BLACKOUT Partial Observability (`synthetic_firms/`, `module14/`)**: Reconstructs active burning states and 30m/60m spread forecasts under dropped/delayed sensor packets (`available_step` enforced).
- **Multi-Satellite & Field Intelligence (`firms/`, `module19/`, `module32/`, `module34/`)**: NASA FIRMS (`MODIS_NRT`, `VIIRS_SNPP_NRT`, `VIIRS_NOAA20_NRT`, `VIIRS_NOAA21_NRT`) SQLite cache, geotagged evidence, and causal satellite correlation.
- **Adaptive Resource Reallocation (`mission01/agent_coordinator.py`, `module30/`, `module31/`, `module37/`)**: Constrained MILP optimization (`scipy.optimize.milp`) with event-driven reassessment (`reassess_and_reallocate`), anti-oscillation cooldown, and human-supervised `CommandRole` RBAC.
- **FIRELINE NEXUS (`app.py`, `app/nexus_ui.py`) & FastAPI (`api/app.py`)**: Unified dark intelligence-console UI and REST/SSE backend.
