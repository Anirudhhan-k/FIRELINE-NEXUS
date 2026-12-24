# Module 14 — Predictive Intelligence and Emergency Decision Support

Module 14 consumes existing Module 11, Module 12, and Module 13 outputs and produces deterministic, explainable screening outputs. It does not replace Module 13 physics, confirm satellite hotspots as ground fires, declare infrastructure damaged, or declare routes safe.

## Run

```powershell
python -c "from module14 import Module14Engine; Module14Engine().analyze()"
```

The default inputs are `outputs/module13/`, `outputs/`, and optional records under `data/module14/`. Paths are configurable through `Module14Config`.

## Optional inputs

- `infrastructure.csv` or `infrastructure.geojson`
- `settlements.csv` or `settlements.geojson`
- `roads.csv` or `roads.geojson`
- `resources.csv` or `resources.geojson`

Point records use `latitude` and `longitude`; GeoJSON Point features are also accepted. Invalid coordinates are counted and skipped. Missing optional datasets produce empty outputs, never fabricated records.

## Outputs

`outputs/module14/` contains:

- `module14_summary.json`
- `module14_metadata.json`
- `infrastructure_exposure.csv`
- `impact_forecast.csv`
- `settlement_risk.csv`
- `evacuation_priorities.csv`
- `resource_allocation.csv`
- `alerts.json`
- `decision_report.json`
- `threat_zones.geojson`

## Method and limitations

Infrastructure and settlement exposure use configurable haversine distance bands to the simulated Module 13 perimeter. These are screening categories, not probabilities of damage. Impact rows are generated only for horizons covered by the simulation timeline; unsupported horizons are explicitly marked. Resource allocation is a deterministic nearest-resource greedy baseline with capacity and unmet-demand reporting. Population exposure is reported only when a supplied optional dataset contains population data. All recommendations require human review.

## API

The existing FastAPI application exposes:

- `GET /api/v14/health`
- `POST /api/v14/analyze`
- `GET /api/v14/overview`
- `GET /api/v14/infrastructure`
- `GET /api/v14/impact-forecast`
- `GET /api/v14/settlement-risk`
- `GET /api/v14/evacuation`
- `GET /api/v14/resources`
- `GET /api/v14/alerts`
- `GET /api/v14/decisions`
- `GET /api/v14/exports`

The Streamlit dashboard includes a dedicated Decision Support tab.

## Scientific limitations and future enhancements

THE FIRELINE currently uses a Streamlit and Plotly-based visualization architecture. The following capabilities remain future development priorities:

1. GPU-accelerated terrain visualization using CesiumJS or MapLibre-based rendering.
2. Authenticated satellite imagery tile services.
3. Polygon and rectangular interactive geospatial selection.
4. Distance and area measurement tools.
5. GPU-accelerated hotspot clustering for large datasets.
6. Live NASA FIRMS monitoring, subject to API configuration and successful ingestion.

No satellite observations, fire locations, risk values, or simulation frames are artificially fabricated. Synthetic datasets are identified as synthetic. Module 13 simulation outputs are experimental and must not be interpreted as verified real-world predictions without independent observational validation.
