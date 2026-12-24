# Data Provenance

- Bundled environmental arrays are located under `output/` and are loaded by
  `integration.data_adapter`.
- The bundled metadata identifies the grid as EPSG:32643 with 100 m cells and
  a 100×100 layout.
- The available bundled landscape, weather, fuel and wind layers are synthetic
  or prototype-generated unless metadata explicitly marks another provenance.
- Preprocessing validates array dimensions, finite values, value ranges,
  burnability, confidence and validity masks.
- Missing values are handled by adapter validation and explicit provenance
  warnings; they are not silently presented as verified observations.
- No external satellite, road, weather-service or historical-fire dataset was
  added by this integration.
- Member 3 has no bundled trained Random Forest artifact. Its status remains
  `NOT TRAINED` unless valid labelled training data is supplied.

## Supplied Nilgiris sample dataset

The five files under `data/nilgiris_sample/` were supplied for this project:

- `nilgiris_environmental_grid_sample.csv` supplies 100 synthetic grid rows and
  synthetic `fire_state` labels for reproducible sample-only Random Forest
  training.
- `synthetic_fire_incidents.csv` supplies fabricated Member 4 coordination
  records; it is not used as verified incident truth.
- `real_world_reference_facts.csv` contains district/ecosystem reference facts
  with source URLs and must not be broadcast to individual grid cells.
- `nasa_firms_import_template.csv` is an empty schema for future FIRMS imports;
  it contains no NASA observations.
- `README.md` is preserved as the source dataset's provenance guidance.

The sample Random Forest is trained by
`predictive_ai.sample_training.train_sample_random_forest`. Its status is
`TRAINED_ON_SYNTHETIC_SAMPLE` and `model_used_for_live_risk` remains `false`;
the current live risk pipeline therefore remains explicitly separate from the
sample experiment.
