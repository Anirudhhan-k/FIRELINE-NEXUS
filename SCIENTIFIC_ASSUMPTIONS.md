# Scientific Assumptions

- Fire propagation uses the existing two-dimensional cellular propagation model
  in `core/propagation.py`; it is not a validated combustion or operational
  fire-behaviour model.
- Terrain, slope, fuel, moisture, wind, temperature, humidity and rainfall
  influence propagation through the existing engine rules and configured
  multipliers.
- Fireline intensity and burned-area values are model outputs at the configured
  grid resolution, not field measurements.
- Member 3's risk and spread predictions are prototype outputs. No trained
  Random Forest or real-world accuracy claim is made without supplied labelled
  data and a documented evaluation.
- Member 3's cellular forecast uses an exact 64×64 window extracted from the
  authoritative grid when the native grid is larger.
- Member 4 containment, resource consumption, travel time and route estimates
  use simplified academic rules. Haversine distance is not road routing.
- A suppression intervention marks approved selected burning cells as burned in
  Member 2. This is a simulated state transition, not verified suppression
  effectiveness.
- Incident Commander approval is required before the orchestrator applies an
  intervention. Rejected missions do not modify Member 2 state.
