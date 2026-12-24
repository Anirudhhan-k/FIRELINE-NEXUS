# Limitations

- Spatial and temporal resolution are limited by the configured grid and step.
- Environmental layers are not guaranteed to represent live conditions.
- Prediction uncertainty is model-derived and not a calibrated operational
  confidence interval.
- The 64×64 Member 3 forecast window does not represent the full 100×100 grid
  in one cellular forecast.
- Member 4 routes use documented approximate distance logic when road inputs
  are absent.
- Resource consumption, containment and suppression are simulated academic
  rules.
- There is no authentication, role-based access control or persistent approval
  database in this prototype.
- The platform is not suitable for real-world emergency deployment without
  verified GIS/weather feeds, calibration, security, failover and operational
  validation.
## Visualization and live-monitoring limitations

THE FIRELINE currently uses Streamlit and Plotly for visualization. The following are future development priorities:

- CesiumJS or MapLibre GPU-accelerated terrain rendering.
- Authenticated satellite imagery tile services.
- Polygon and rectangular geospatial selection.
- Distance and area measurement tools.
- GPU-accelerated hotspot clustering for large datasets.
- Live NASA FIRMS monitoring, subject to API configuration and successful ingestion.

No satellite observations, fire locations, risk values, or simulation frames are artificially fabricated. Synthetic datasets are identified as synthetic. Simulation outputs require independent observational validation before real-world interpretation.
