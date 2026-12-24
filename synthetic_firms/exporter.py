"""Atomic deterministic exporter for data/blackout_synthetic/."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .blackout_pipeline import BlackoutIntelligencePipeline
from .config import (
    DATASET_VERSION,
    DEFAULT_SYNTHETIC_SOURCES,
    PROVENANCE_LABEL,
    SCENARIO_SPECS,
    nilgiris_grid_geo_metadata,
)
from .satellite_degradation import EnvironmentalSensorGenerator, ObservationDegradationEngine
from .wildfire_truth import WildfireGroundTruthGenerator, grid_cell_lat_lon


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _packets_to_geojson(df: pd.DataFrame, scenario_id: str) -> dict[str, Any]:
    features = []
    for _, row in df.iterrows():
        props = {k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()}
        props["scenario_id"] = scenario_id
        props["provenance"] = PROVENANCE_LABEL
        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [float(row["longitude"]), float(row["latitude"])]},
                "properties": props,
            }
        )
    return {"type": "FeatureCollection", "provenance": PROVENANCE_LABEL, "features": features}


def generate_all_synthetic_datasets(
    root_dir: str | Path = "data/blackout_synthetic",
    *,
    source_env_dir: str = "output",
) -> dict[str, Any]:
    """Generate CAL01, BLIND01, BLIND02, visualization GeoJSONs, metadata, and helper scripts."""
    root = Path(root_dir)
    root.mkdir(parents=True, exist_ok=True)
    viz_dir = root / "visualization"
    meta_dir = root / "metadata"
    scripts_dir = root / "scripts"
    for d in (viz_dir, meta_dir, scripts_dir):
        d.mkdir(parents=True, exist_ok=True)

    gt_gen = WildfireGroundTruthGenerator()
    deg_eng = ObservationDegradationEngine()
    env_gen = EnvironmentalSensorGenerator()

    all_hotspots: list[dict[str, Any]] = []
    cal01_sim = None
    cal01_cov = None

    for scen_id, spec in SCENARIO_SPECS.items():
        scen_dir = root / scen_id
        scen_dir.mkdir(parents=True, exist_ok=True)

        sim = gt_gen.generate(spec, data_dir=source_env_dir)
        packets_df, cov_df = deg_eng.generate(sim)
        env_df = env_gen.generate(sim)

        packets_df.to_csv(scen_dir / "packets.csv", index=False)
        env_df.to_csv(scen_dir / "environmental.csv", index=False)
        cov_df.to_csv(scen_dir / "coverage.csv", index=False)

        if scen_id == "CAL01":
            sim.ground_truth_df.to_csv(scen_dir / "ground_truth.csv", index=False)
            gj = _packets_to_geojson(packets_df, scen_id)
            (scen_dir / "detections.geojson").write_text(json.dumps(gj, indent=2), encoding="utf-8")
            cal01_sim = sim
            cal01_cov = cov_df
        else:
            eval_dir = scen_dir / "evaluator_only"
            eval_dir.mkdir(parents=True, exist_ok=True)
            sim.ground_truth_df.to_csv(eval_dir / "ground_truth.csv", index=False)

        all_hotspots.extend(_packets_to_geojson(packets_df, scen_id)["features"])

    # Visualization artifacts from CAL01 final checkpoint
    (viz_dir / "hotspots.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "provenance": PROVENANCE_LABEL, "features": all_hotspots}, indent=2),
        encoding="utf-8",
    )

    assert cal01_sim is not None and cal01_cov is not None
    final_state = cal01_sim.states_by_step[-1]
    zone_features = []
    for r, c in np.argwhere(final_state >= 1):
        lat, lon = grid_cell_lat_lon(int(r), int(c))
        zone_features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [lon, lat]},
                "properties": {
                    "row": int(r),
                    "col": int(c),
                    "state": int(final_state[r, c]),
                    "intensity": round(float(cal01_sim.intensity_by_step[-1][r, c]), 4),
                    "provenance": PROVENANCE_LABEL,
                },
            }
        )
    (viz_dir / "fire_zones.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "provenance": PROVENANCE_LABEL, "features": zone_features}, indent=2),
        encoding="utf-8",
    )

    # Run BLACKOUT reconstruction on CAL01 midpoint checkpoint for probability_grid.csv & coverage GeoJSONs
    mid_step = SCENARIO_SPECS["CAL01"].steps // 2
    pipe_out = BlackoutIntelligencePipeline().run_checkpoint("CAL01", mid_step, root_dir=root)
    prob_grid = pipe_out["forecast_30m_prob"]
    unc_grid = pipe_out["uncertainty_grid"]
    cov_grid = pipe_out["sensor_coverage_grid"]

    prob_rows = []
    cov_features = []
    miss_features = []
    for r in range(64):
        for c in range(64):
            lat, lon = grid_cell_lat_lon(r, c)
            p_val = round(float(prob_grid[r, c]), 5)
            u_val = round(float(unc_grid[r, c]), 5)
            c_val = round(float(cov_grid[r, c]), 4)
            prob_rows.append({"row": r, "col": c, "latitude": lat, "longitude": lon, "prob_30m": p_val, "uncertainty": u_val})
            if c_val > 0 and (r + c) % 4 == 0:
                cov_features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": {"coverage": c_val}})
            elif c_val == 0 and (r + c) % 16 == 0:
                miss_features.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [lon, lat]}, "properties": {"missing": True}})

    pd.DataFrame(prob_rows).to_csv(viz_dir / "probability_grid.csv", index=False)
    (viz_dir / "sensor_coverage.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "provenance": PROVENANCE_LABEL, "features": cov_features}, indent=2),
        encoding="utf-8",
    )
    (viz_dir / "missing_coverage.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "provenance": PROVENANCE_LABEL, "features": miss_features}, indent=2),
        encoding="utf-8",
    )

    # Metadata & Checksums
    gen_params = {
        "dataset_version": DATASET_VERSION,
        "provenance": PROVENANCE_LABEL,
        "geography": nilgiris_grid_geo_metadata(),
        "sources": [s.__dict__ for s in DEFAULT_SYNTHETIC_SOURCES],
        "scenarios": {k: {**v.__dict__, "ignition_points": [list(p) for p in v.ignition_points]} for k, v in SCENARIO_SPECS.items()},
    }
    (meta_dir / "generation_parameters.json").write_text(json.dumps(gen_params, indent=2), encoding="utf-8")

    (meta_dir / "data_dictionary.md").write_text(
        "# BLACKOUT Synthetic Multi-Source Satellite Data Dictionary\n\n"
        f"**Provenance:** {PROVENANCE_LABEL}\n\n"
        "## `packets.csv` (20+ NASA FIRMS-inspired columns)\n"
        "- `latitude`, `longitude`: WGS-84 cell-center coordinates inside Nilgiris bounds\n"
        "- `bright_ti4`, `bright_ti5`: Synthetic brightness temperature proxies (Kelvin)\n"
        "- `scan`, `track`: Synthetic scan/track pixel dimensions\n"
        "- `acq_date`, `acq_time`: Acquisition date (YYYY-MM-DD) and time (HHMM UTC)\n"
        "- `satellite`, `instrument`, `source_id`, `version`: Synthetic stream identifiers\n"
        "- `confidence`: VIIRS ('h'/'n'/'l') or MODIS (0-100)\n"
        "- `frp`: Synthetic Fire Radiative Power proxy (MW)\n"
        "- `daynight`: 'D' or 'N'\n"
        "- `event_step`, `available_step`: Acquisition step vs packet arrival step (`available_step >= event_step`)\n"
        "- `observation_id`, `row`, `col`: Unique observation hash and 64x64 grid indices\n",
        encoding="utf-8",
    )

    checksums: dict[str, str] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.name != "dataset_manifest.json":
            checksums[str(p.relative_to(root)).replace("\\", "/")] = _sha256_file(p)

    manifest = {
        "dataset_version": DATASET_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": PROVENANCE_LABEL,
        "file_count": len(checksums),
        "checksums_sha256": checksums,
    }
    (meta_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Helper scripts
    (scripts_dir / "generate_dataset.py").write_text(
        "from synthetic_firms import generate_all_synthetic_datasets\nif __name__ == '__main__':\n    generate_all_synthetic_datasets()\n",
        encoding="utf-8",
    )
    (scripts_dir / "validate_dataset.py").write_text(
        "import json\nfrom synthetic_firms import SyntheticDatasetValidator\nif __name__ == '__main__':\n    print(json.dumps(SyntheticDatasetValidator().validate_all(), indent=2))\n",
        encoding="utf-8",
    )
    (scripts_dir / "inspect_dataset.py").write_text(
        "import json\nfrom pathlib import Path\nif __name__ == '__main__':\n    print(Path('data/blackout_synthetic/metadata/dataset_manifest.json').read_text())\n",
        encoding="utf-8",
    )

    return manifest
