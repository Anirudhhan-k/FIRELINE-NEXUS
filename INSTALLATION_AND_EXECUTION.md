# THE FIRELINE — Installation & Execution

## Installation
```bash
python -m venv .venv
pip install -r requirements.txt
# Optional: copy .env.example to .env and set FIRMS_MAP_KEY for live NASA FIRMS retrieval
```

## Launch Commands
- **Start FastAPI Backend:** `uvicorn api.app:app --host 0.0.0.0 --port 8000`
- **Start FIRELINE NEXUS Dashboard:** `.venv\Scripts\python.exe -m streamlit run app.py` (or `streamlit run app.py`)
- **Run Full Test Suite:** `python -m pytest -q --tb=short`
