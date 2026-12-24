# THE FIRELINE Integration Report

## Current architecture

Member 1 environmental exports are loaded by `integration.data_adapter` into
`EnvironmentBundle`. Member 2 remains the authoritative physics engine through
`integration.fire_adapter`. Member 3 consumes the validated environment and
fire snapshot through `integration.prediction_adapter`. Member 4 remains a
standalone package and is invoked only through `integration.coordination_adapter`.

`integration.orchestrator.FirelineOrchestrator` owns the shared scenario state,
prediction cache, coordination state, commander history and intervention
history.

## Files created or changed

- `integration/contracts.py`: response and suppression contracts.
- `integration/coordination_adapter.py`: frozen Member 4 boundary.
- `integration/fire_adapter.py`: validated approved-intervention boundary.
- `integration/orchestrator.py`: closed-loop state owner.
- `api/app.py`: integrated state and commander endpoints.
- `app.py`, `app/dashboard.py`, `app/integrated_dashboard.py`: orchestrator-backed dashboard entry points.
- `tests/test_member4_compatibility.py`, `tests/test_orchestrator.py`, `tests/test_integrated_api.py`.
- `pyproject.toml`, `requirements.txt`: compatible dependency ranges and package discovery.
- `predictive_ai/sample_training.py`: reproducible sample-only Random Forest training.
- `data/nilgiris_sample/`: supplied Nilgiris sample files with preserved provenance.

No Member 4 implementation files were changed.

## Coordinate and data rules

Member 1/2/3 preserve the EPSG:32643 projected grid. Member 4 receives WGS-84
cell-center coordinates. Row/column indices are never passed as latitude or
longitude. Approximate Member 4 travel distances remain labeled
`haversine_approximation`; incomplete incident data remains labeled
`missing_fields`.

## Validation

The full pytest suite was executed after integration changes. The exact result
must be recorded from the current run rather than inferred from earlier audit
documents.

## Known blockers

- Member 3's optional Random Forest interface reports `NOT TRAINED` without
  labelled training data.
- Member 3's spread and Monte Carlo models use a 64×64 forecast window.
- Bundled environmental data is synthetic/prototype data.
- Member 4 travel and containment calculations are academic approximations.
