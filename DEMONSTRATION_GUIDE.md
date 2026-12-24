# THE FIRELINE — Live Demonstration Guide

1. **Launch Backend & UI:**
   - `uvicorn api.app:app --host 0.0.0.0 --port 8000`
   - `.venv\Scripts\python.exe -m streamlit run app.py`
2. **Mission Control (Landing Page):** Select **Nilgiris** in the sidebar. Inspect the **MapLibre** map (`CACHED_DATA_AVAILABLE` or `NO_ACTIVE_DETECTIONS`), **Source Transparency** table, and **Nilgiris 64×64×100m Cell Inspector**. Optionally click **Run 10-Step Nilgiris Hackathon Demo (Simulated)**.
3. **Command & Control (C2):** Open `COMMAND -> Command & Control (C2)`. Click **Run Operational Realism Comparison** (`nx_op_run_btn`) to compare `BASELINE`, `OPTIMIZED`, and `ADAPTIVE`, inspect the 5-seed statistical robustness table, wind-shift commitment table, and reassignment audit.
4. **Model Validation & XAI:** Open `SCIENTIFIC ANALYSIS -> Model Validation & XAI` to inspect `CAL01` BLACKOUT metrics, Core AI threshold optimization curves, and Real-World NASA FIRMS vs. Simulated burned-area charts.
5. **Autonomous Ecosystem Hub (M40):** Open `COMMAND -> Autonomous Ecosystem Hub (M40)` and click **Export Unified Ecosystem Report (CSV)**.
