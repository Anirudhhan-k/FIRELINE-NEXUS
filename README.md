
<p align="center">
  <img
    src="assets/fireline-banner.png"
    alt="THE FIRELINE"
    width="100%"
  />
</p>


<div align="center">

# 🔥 THE FIRELINE NEXUS


### Autonomous Wildfire Intelligence & Emergency Decision-Support Platform

**See the fire. Predict the spread. Protect what matters.**

<p>
  <img src="https://img.shields.io/badge/Project-Wildfire_Intelligence-orange?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Focus-AI%20%26%20Simulation-blue?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Domain-Emergency_Response-red?style=for-the-badge" />
</p>

<p>
  <b>Built for Ooty Hacks 2026</b>
</p>

---

</div>


**THE FIRELINE** (Ooty Hacks 2026) is an integrated wildfire simulation, Earth observation, uncertainty quantification, critical infrastructure protection, and human-supervised emergency response platform built for the **Nilgiris Biosphere** and extensible globally.

## Problem & Solution
Wildfire response often suffers from fragmented data, uncalibrated spread forecasts, blind spots during sensor outages, and disconnected agency workflows. **THE FIRELINE** unifies:
- **Authoritative Physics Simulation (`core/`, `mission01/`, `integration/`)**: `64×64×100m` (`EPSG:32643`) cellular automaton with wind, slope, aspect, fuel moisture, and 10-minute (`600s`) time steps.
- **THE BLACKOUT Partial Observability (`synthetic_firms/`, `module14/`)**: Reconstructs hidden fire states and 30m/60m forecasts when sensor packets are delayed or dropped.
- **Multi-Satellite & Drone Intelligence (`firms/`, `module19/`, `module34/`)**: NASA FIRMS (`MODIS_NRT`, `VIIRS_SNPP_NRT`, `VIIRS_NOAA20_NRT`, `VIIRS_NOAA21_NRT`), SQLite persistence, dNBR/NDVI burn-scar analysis, and secure drone/field imagery ingestion.
- **Geospatial Digital Twin & UQ (`module18/`, `module33/`, `module35/`)**: Interactive 3D terrain explorer, elevation transect profiler, GeoJSON exports, reproducible ensemble UQ, OAT sensitivity, and CAL01 benchmarks.
- **Human-Supervised Emergency Operations (`module28`–`module32`, `module36`–`module38`, `module40`)**: Early warnings, evacuation safety, resource allocation, C2 RBAC (`CommandRole`), real-time field intelligence + SSE, infrastructure exposure, multi-agency SITREPs, post-fire recovery, and a 14-stage end-to-end workflow.
- **Security & Reliability (`module23/`, `module39/`)**: PBKDF2/Argon2 password hashing, rate limiting, restricted CORS, `X-Correlation-ID` tracing, non-root `Dockerfile`, and verified SQLite backup/restore.

## Technology Stack
- **Backend**: Python 3.13, FastAPI, Pydantic, SQLite (`data/firms_observations.sqlite3`), NumPy, SciPy, scikit-learn, Pillow
- **Frontend**: Streamlit (`FIRELINE NEXUS` in `app.py` / `app/nexus_ui.py`), Plotly 2D/3D, MapLibre GL
- **Deployment & QA**: Docker (`Dockerfile`, `docker-compose.yml`), `pytest`, Streamlit `AppTest`

## Quickstart
```bash
# 1. Create virtual environment & install dependencies
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. Configure environment (optional for offline mode; required for live NASA FIRMS)
copy .env.example .env   # or: cp .env.example .env

# 3. Start FastAPI backend (Terminal 1)
uvicorn api.app:app --host 127.0.0.1 --port 8000

# 4. Start FIRELINE NEXUS dashboard (Terminal 2)
# Point NEXUS to live FastAPI HTTP (optional; defaults to in-process FastAPI offline)
# Windows PowerShell: $env:FIRELINE_API_URL="http://127.0.0.1:8000"
streamlit run app.py
```

## Shutdown
Press `Ctrl+C` in each terminal (`uvicorn` and `streamlit`). Operational state is persisted in `data/fireline_operational.sqlite3` (WAL mode) and satellite observations in `data/firms_observations.sqlite3`.

## Verification & Documentation
- Run full test suite: `python -m pytest -q --tb=short`
- Module inventory & architecture: [docs/FIRELINE_MODULE_INVENTORY.md](docs/FIRELINE_MODULE_INVENTORY.md), [docs/FIRELINE_FINAL_ARCHITECTURE.md](docs/FIRELINE_FINAL_ARCHITECTURE.md)
- Hackathon scripts & evaluation audit: [docs/HACKATHON_PRESENTATION_AND_EVALUATION.md](docs/HACKATHON_PRESENTATION_AND_EVALUATION.md)
- Known limitations: [docs/FIRELINE_LIMITATIONS.md](docs/FIRELINE_LIMITATIONS.md)
