# THE FIRELINE — System Architecture

- **Presentation Layer (`app.py`, `app/nexus_ui.py`, `app/nexus_theme.py`, `module25/nexus_service.py`)**: Streamlit **FIRELINE NEXUS** interface with 6 navigation groups (`COMMAND`, `INTELLIGENCE`, `SIMULATION`, `OPERATIONS`, `SCIENTIFIC ANALYSIS`, `SYSTEM`), MapLibre GL maps, Plotly 2D/3D visualizations, and structured panels.
- **API & Security Layer (`api/app.py`, `module23/`, `module39/`)**: FastAPI 2.0 application with restricted `CORSMiddleware`, per-IP `RateLimiter`, `X-Correlation-ID` tracing, `APIMetricsTracker`, PBKDF2/Argon2 credential hashing, and server-side `CommandRole` RBAC.
- **Simulation & AI Core (`core/`, `mission01/`, `integration/`, `module18/`, `module21/`, `module22/`, `module35/`)**: Member 2 CA physics, `GridAgentCoordinator` MILP + event-driven reallocation, 3-way leakage-safe AI spread training, and reproducible ensemble UQ.
- **Data & Persistence (`data/firms_observations.sqlite3`, `data/field_evidence/`, `data/drone_imagery/`, `reports/`)**: SQLite archive for `257,800` FIRMS observations; operational stores in Modules 30–40 are process-local in-memory.
