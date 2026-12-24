"""Module 10: dataset validation and environmental intelligence.

This module consumes the supplied Nilgiris CSV samples without modifying them.
It produces explicit validation, spatial, incident, vegetation and experimental
risk outputs for downstream inspection and physics-engine preparation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

ENVIRONMENTAL_REQUIRED = {
    "cell_id", "grid_row", "grid_col", "latitude", "longitude", "elevation_m",
    "slope_deg", "vegetation_type", "fuel_load_kg_m2", "air_temperature_c",
    "relative_humidity_pct", "wind_speed_m_s", "wind_direction_deg",
    "rainfall_24h_mm", "drought_index_0_100", "fire_state",
    "fire_intensity_kw_m", "scenario_timestamp", "data_provenance",
}
ENVIRONMENTAL_NUMERIC = {
    "grid_row", "grid_col", "latitude", "longitude", "elevation_m", "slope_deg",
    "fuel_load_kg_m2", "air_temperature_c", "relative_humidity_pct",
    "wind_speed_m_s", "wind_direction_deg", "rainfall_24h_mm",
    "drought_index_0_100", "fire_intensity_kw_m", "risk_score_demo",
}
VEGETATION_CATEGORIES = (
    "montane_grassland", "moist_deciduous", "shola_forest", "scrub", "tea_plantation"
)
FIRE_STATES = {"unburned", "heating", "burning", "burned", "suppressed"}
INCIDENT_REQUIRED = {
    "fire_id", "latitude", "longitude", "severity", "risk_score_demo",
    "spread_rate_demo_m_min", "fire_area_demo_ha", "incident_status",
    "data_provenance", "provenance_note",
}
INCIDENT_SEVERITIES = {"low", "medium", "moderate", "high", "critical"}
INCIDENT_STATUSES = {"active", "contained", "monitoring", "extinguished", "rejected"}
FIRMS_COLUMNS = (
    "latitude", "longitude", "bright_ti4", "scan", "track", "acq_date",
    "acq_time", "satellite", "instrument", "confidence", "version", "bright_ti5",
    "frp", "daynight",
)


@dataclass(frozen=True)
class DatasetBundle:
    environmental: pd.DataFrame
    incidents: pd.DataFrame
    reference_facts: pd.DataFrame
    firms: pd.DataFrame
    source_dir: Path


def _json_value(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if pd.isna(value):
        return None
    return value


def _records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    return [{key: _json_value(value) for key, value in row.items()} for row in frame.to_dict(orient="records")]


def _safe_numeric(frame: pd.DataFrame, columns: set[str]) -> pd.DataFrame:
    result = frame.copy()
    for column in columns:
        if column in result:
            result[column] = pd.to_numeric(result[column], errors="coerce")
    return result


def load_datasets(data_dir: str | Path = "dataset/THE_FIRELINE_SAMPLE_DATASET") -> DatasetBundle:
    """Load all four CSV files without mutating or overwriting source data."""
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {root}")
    paths = {
        "environmental": root / "nilgiris_environmental_grid_sample.csv",
        "incidents": root / "synthetic_fire_incidents.csv",
        "reference_facts": root / "real_world_reference_facts.csv",
        "firms": root / "nasa_firms_import_template.csv",
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required dataset file(s) missing: {missing}")
    return DatasetBundle(
        environmental=_safe_numeric(pd.read_csv(paths["environmental"]), ENVIRONMENTAL_NUMERIC),
        incidents=_safe_numeric(pd.read_csv(paths["incidents"]), {
            "latitude", "longitude", "risk_score_demo", "spread_rate_demo_m_min", "fire_area_demo_ha"
        }),
        reference_facts=pd.read_csv(paths["reference_facts"]),
        firms=pd.read_csv(paths["firms"]),
        source_dir=root,
    )


def _schema_report(frame: pd.DataFrame, required: set[str], name: str, id_column: Optional[str] = None) -> dict[str, Any]:
    missing_columns = sorted(required - set(frame.columns))
    missing_values = {column: int(frame[column].isna().sum()) for column in frame.columns if frame[column].isna().any()}
    duplicate_ids: list[Any] = []
    if id_column and id_column in frame:
        duplicate_ids = frame.loc[frame[id_column].duplicated(keep=False), id_column].dropna().tolist()
    return {
        "dataset": name,
        "rows": int(len(frame)),
        "columns": list(frame.columns),
        "required_columns_present": not missing_columns,
        "missing_columns": missing_columns,
        "missing_values": duplicate_ids if False else missing_values,
        "duplicate_ids": sorted({_json_value(value) for value in duplicate_ids}, key=str),
        "empty": bool(frame.empty),
    }


def _range_issues(frame: pd.DataFrame, column: str, low: float, high: float) -> list[int]:
    if column not in frame:
        return []
    values = pd.to_numeric(frame[column], errors="coerce")
    return [int(index) for index in frame.index[values.notna() & ((values < low) | (values > high))]]


def _outlier_report(frame: pd.DataFrame, columns: set[str]) -> dict[str, list[int]]:
    result: dict[str, list[int]] = {}
    for column in sorted(columns):
        if column not in frame:
            continue
        values = pd.to_numeric(frame[column], errors="coerce")
        clean = values.dropna()
        if len(clean) < 4:
            result[column] = []
            continue
        q1, q3 = clean.quantile([0.25, 0.75])
        iqr = float(q3 - q1)
        if iqr == 0:
            result[column] = []
            continue
        mask = values.notna() & ((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr))
        result[column] = [int(index) for index in frame.index[mask]]
    return result


def validate_datasets(datasets: DatasetBundle | None = None, data_dir: str | Path = "dataset/THE_FIRELINE_SAMPLE_DATASET") -> dict[str, Any]:
    """Validate schemas, ranges, duplicate identifiers and non-destructive outliers."""
    bundle = datasets or load_datasets(data_dir)
    environmental = bundle.environmental
    incidents = bundle.incidents
    firms = bundle.firms
    environmental_report = _schema_report(environmental, ENVIRONMENTAL_REQUIRED, "environmental_grid", "cell_id")
    incident_report = _schema_report(incidents, INCIDENT_REQUIRED, "synthetic_fire_incidents", "fire_id")
    reference_report = _schema_report(bundle.reference_facts, {"indicator", "value", "unit", "source_name", "source_url", "record_type"}, "real_world_reference_facts")
    firms_report = _schema_report(firms, set(FIRMS_COLUMNS), "nasa_firms_import", None)

    ranges = {
        "latitude": ("environmental_grid", -90.0, 90.0),
        "longitude": ("environmental_grid", -180.0, 180.0),
        "slope_deg": ("environmental_grid", 0.0, 90.0),
        "relative_humidity_pct": ("environmental_grid", 0.0, 100.0),
        "wind_speed_m_s": ("environmental_grid", 0.0, 150.0),
        "wind_direction_deg": ("environmental_grid", 0.0, 360.0),
        "rainfall_24h_mm": ("environmental_grid", 0.0, 5000.0),
        "drought_index_0_100": ("environmental_grid", 0.0, 100.0),
        "fuel_load_kg_m2": ("environmental_grid", 0.0, 100.0),
        "fire_intensity_kw_m": ("environmental_grid", 0.0, 1_000_000.0),
    }
    invalid_ranges = {
        column: _range_issues(environmental, column, low, high)
        for column, (dataset, low, high) in ranges.items()
        if dataset == "environmental_grid"
    }
    vegetation_values = set(environmental.get("vegetation_type", pd.Series(dtype=str)).dropna().str.lower())
    state_values = set(environmental.get("fire_state", pd.Series(dtype=str)).dropna().str.lower())
    grid_positions = set(zip(environmental.get("grid_row", []), environmental.get("grid_col", [])))
    expected_positions = {(row, col) for row in range(int(environmental["grid_row"].max()) + 1) for col in range(int(environmental["grid_col"].max()) + 1)} if not environmental.empty else set()
    return {
        "generated_at_utc": datetime.utcnow().isoformat() + "Z",
        "source_dir": str(bundle.source_dir),
        "provenance_policy": "Synthetic demo data and real-world reference facts remain explicitly separated.",
        "datasets": {
            "environmental_grid": environmental_report,
            "synthetic_fire_incidents": incident_report,
            "real_world_reference_facts": reference_report,
            "nasa_firms_import": {
                **firms_report,
                "status": "empty_template" if firms.empty else "records_present",
                "empty_template_is_failure": False,
            },
        },
        "environmental_checks": {
            "invalid_ranges": invalid_ranges,
            "invalid_vegetation_categories": sorted(vegetation_values - set(VEGETATION_CATEGORIES)),
            "invalid_fire_states": sorted(state_values - FIRE_STATES),
            "vegetation_categories_found": sorted(vegetation_values),
            "fire_states_found": sorted(state_values),
            "grid_rows": int(environmental["grid_row"].nunique()) if "grid_row" in environmental else 0,
            "grid_cols": int(environmental["grid_col"].nunique()) if "grid_col" in environmental else 0,
            "grid_positions": len(grid_positions),
            "missing_grid_positions": [list(position) for position in sorted(expected_positions - grid_positions)],
            "outliers_iqr": _outlier_report(environmental, ENVIRONMENTAL_NUMERIC),
        },
        "incidents": {
            "invalid_severity_rows": [int(i) for i, value in enumerate(incidents.get("severity", [])) if str(value).lower() not in INCIDENT_SEVERITIES],
            "invalid_status_rows": [int(i) for i, value in enumerate(incidents.get("incident_status", [])) if str(value).lower() not in INCIDENT_STATUSES],
        },
    }


def analyze_vegetation(datasets: DatasetBundle | None = None, data_dir: str | Path = "dataset/THE_FIRELINE_SAMPLE_DATASET") -> pd.DataFrame:
    bundle = datasets or load_datasets(data_dir)
    frame = bundle.environmental.copy()
    grouped = frame.groupby("vegetation_type", dropna=False).agg(
        cell_count=("cell_id", "count"),
        average_fuel_load_kg_m2=("fuel_load_kg_m2", "mean"),
        minimum_fuel_load_kg_m2=("fuel_load_kg_m2", "min"),
        maximum_fuel_load_kg_m2=("fuel_load_kg_m2", "max"),
        average_relative_humidity_pct=("relative_humidity_pct", "mean"),
        average_temperature_c=("air_temperature_c", "mean"),
        average_drought_index_0_100=("drought_index_0_100", "mean"),
    ).reset_index()
    grouped["flammability_coefficient"] = np.nan
    grouped["flammability_note"] = "Uncalibrated; no vegetation flammability coefficient assigned."
    return grouped.sort_values("vegetation_type").reset_index(drop=True)


def build_spatial_grid(datasets: DatasetBundle | None = None, data_dir: str | Path = "dataset/THE_FIRELINE_SAMPLE_DATASET") -> dict[str, Any]:
    bundle = datasets or load_datasets(data_dir)
    frame = bundle.environmental
    cells: list[dict[str, Any]] = []
    positions = {(int(row.grid_row), int(row.grid_col)): row for row in frame.itertuples()}
    for (row, col), item in sorted(positions.items()):
        neighbors = []
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if (dr or dc) and (row + dr, col + dc) in positions:
                    neighbors.append(positions[(row + dr, col + dc)].cell_id)
        cells.append({
            "cell_id": item.cell_id,
            "grid_row": row,
            "grid_col": col,
            "latitude": float(item.latitude),
            "longitude": float(item.longitude),
            "neighbors_8": sorted(neighbors),
            "initially_burning": str(item.fire_state).lower() == "burning",
        })
    return {
        "crs": "EPSG:4326",
        "coordinate_note": "Sample points are illustrative geographic coordinates, not surveyed grid cell centers.",
        "rows": int(frame["grid_row"].max() + 1) if not frame.empty else 0,
        "cols": int(frame["grid_col"].max() + 1) if not frame.empty else 0,
        "cell_count": len(cells),
        "initial_burning_cell_count": sum(cell["initially_burning"] for cell in cells),
        "cells": cells,
    }


def analyze_incidents(datasets: DatasetBundle | None = None, data_dir: str | Path = "dataset/THE_FIRELINE_SAMPLE_DATASET") -> dict[str, Any]:
    bundle = datasets or load_datasets(data_dir)
    incidents = bundle.incidents
    return {
        "record_count": int(len(incidents)),
        "provenance_counts": {str(key): int(value) for key, value in incidents.get("data_provenance", pd.Series(dtype=str)).value_counts(dropna=False).items()},
        "severity_distribution": {str(key): int(value) for key, value in incidents.get("severity", pd.Series(dtype=str)).value_counts(dropna=False).items()},
        "status_distribution": {str(key): int(value) for key, value in incidents.get("incident_status", pd.Series(dtype=str)).value_counts(dropna=False).items()},
        "fire_area_demo_ha_total": float(pd.to_numeric(incidents.get("fire_area_demo_ha", 0), errors="coerce").sum()),
        "spread_rate_demo_m_min_average": float(pd.to_numeric(incidents.get("spread_rate_demo_m_min", 0), errors="coerce").mean()),
        "synthetic_records": int((incidents.get("data_provenance", "") == "SYNTHETIC_DEMO").sum()),
        "verified_records": 0,
        "records": _records(incidents),
    }


def process_nasa_firms(datasets: DatasetBundle | None = None, data_dir: str | Path = "dataset/THE_FIRELINE_SAMPLE_DATASET") -> dict[str, Any]:
    bundle = datasets or load_datasets(data_dir)
    frame = bundle.firms.copy()
    missing_columns = sorted(set(FIRMS_COLUMNS) - set(frame.columns))
    if frame.empty:
        return {"status": "empty_template", "record_count": 0, "valid_record_count": 0, "invalid_record_count": 0,
                "schema_valid": not missing_columns, "missing_columns": missing_columns,
                "empty_template_is_failure": False, "records": []}
    invalid: list[dict[str, Any]] = []
    valid: list[dict[str, Any]] = []
    for index, record in frame.iterrows():
        errors: list[str] = []
        try:
            latitude = float(record["latitude"])
            longitude = float(record["longitude"])
            if not -90 <= latitude <= 90 or not -180 <= longitude <= 180:
                errors.append("coordinate_out_of_range")
        except (TypeError, ValueError):
            errors.append("invalid_coordinates")
        try:
            confidence = record["confidence"]
            if str(confidence).lower() not in {"low", "nominal", "high"}:
                float(confidence)
                if not 0 <= float(confidence) <= 100:
                    errors.append("confidence_out_of_range")
        except (TypeError, ValueError):
            errors.append("invalid_confidence")
        try:
            datetime.strptime(f"{record['acq_date']} {int(float(record['acq_time'])):04d}", "%Y-%m-%d %H%M")
        except (TypeError, ValueError, OverflowError):
            errors.append("invalid_acquisition_datetime")
        result = {key: _json_value(value) for key, value in record.to_dict().items()}
        if errors:
            invalid.append({"row": int(index), "errors": errors, "record": result})
        else:
            valid.append(result)
    return {"status": "records_present", "record_count": len(frame), "valid_record_count": len(valid),
            "invalid_record_count": len(invalid), "schema_valid": not missing_columns,
            "missing_columns": missing_columns, "empty_template_is_failure": False,
            "records": valid, "invalid_records": invalid,
            "provenance": "NASA FIRMS values are accepted only when supplied; no detections are fabricated."}


def generate_environmental_risk(datasets: DatasetBundle | None = None, data_dir: str | Path = "dataset/THE_FIRELINE_SAMPLE_DATASET") -> pd.DataFrame:
    """Create a transparent experimental index independent of ``risk_score_demo``."""
    bundle = datasets or load_datasets(data_dir)
    frame = bundle.environmental.copy()
    result = frame[["cell_id", "grid_row", "grid_col", "latitude", "longitude", "vegetation_type"]].copy()
    components = {
        "fuel_load_norm": np.clip(frame["fuel_load_kg_m2"] / 3.0, 0, 1),
        "temperature_norm": np.clip((frame["air_temperature_c"] - 10.0) / 35.0, 0, 1),
        "dryness_norm": np.clip(1.0 - frame["relative_humidity_pct"] / 100.0, 0, 1),
        "wind_norm": np.clip(frame["wind_speed_m_s"] / 25.0, 0, 1),
        "rainfall_dampening_norm": np.clip(1.0 - frame["rainfall_24h_mm"] / 20.0, 0, 1),
        "drought_norm": np.clip(frame["drought_index_0_100"] / 100.0, 0, 1),
        "slope_norm": np.clip(frame["slope_deg"] / 45.0, 0, 1),
    }
    weights = {"fuel_load_norm": 0.20, "temperature_norm": 0.15, "dryness_norm": 0.15,
               "wind_norm": 0.15, "rainfall_dampening_norm": 0.10, "drought_norm": 0.15, "slope_norm": 0.10}
    for name, values in components.items():
        result[name] = values.astype(float)
    result["experimental_risk_index_0_1"] = sum(result[name] * weight for name, weight in weights.items())
    result["risk_label_experimental"] = pd.cut(result["experimental_risk_index_0_1"], [-np.inf, .25, .5, .75, np.inf], labels=["low", "moderate", "high", "very_high"]).astype(str)
    result["formula_note"] = "Weighted normalized environmental index; vegetation is retained categorically and has no invented flammability coefficient."
    result["provenance"] = "EXPERIMENTAL_SYNTHETIC_INPUTS"
    return result


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=_json_value), encoding="utf-8")


def _visualize(bundle: DatasetBundle, risk: pd.DataFrame, output_dir: Path) -> list[str]:
    try:
        import plotly.express as px
    except ImportError as exc:
        LOGGER.warning("Plotly unavailable; visualization generation skipped: %s", exc)
        return []
    visual_dir = output_dir / "data_intelligence_visualizations"
    visual_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[str] = []
    charts = [
        (px.bar(bundle.environmental["vegetation_type"].value_counts().rename_axis("vegetation_type").reset_index(name="cell_count"), x="vegetation_type", y="cell_count", title="Vegetation distribution"), "vegetation_distribution.html"),
        (px.box(bundle.environmental[list(ENVIRONMENTAL_NUMERIC & set(bundle.environmental.columns))], title="Environmental parameter distributions"), "environmental_distributions.html"),
        (px.density_heatmap(bundle.environmental, x="grid_col", y="grid_row", z="fire_intensity_kw_m", title="Fire-state intensity grid"), "fire_state_grid.html"),
        (px.scatter(bundle.environmental, x="longitude", y="latitude", color="vegetation_type", hover_name="cell_id", title="Geographic sample grid"), "geographic_grid.html"),
        (px.scatter(bundle.environmental[bundle.environmental["fire_state"].str.lower() == "burning"], x="longitude", y="latitude", hover_name="cell_id", title="Initial burning cells"), "initial_ignition.html"),
        (px.scatter(risk, x="longitude", y="latitude", color="experimental_risk_index_0_1", hover_name="cell_id", title="Experimental environmental risk index"), "environmental_risk.html"),
    ]
    for figure, filename in charts:
        path = visual_dir / filename
        figure.write_html(path, include_plotlyjs="cdn")
        outputs.append(str(path))
    return outputs


def export_analysis(
    datasets: DatasetBundle | None = None,
    *,
    data_dir: str | Path = "dataset/THE_FIRELINE_SAMPLE_DATASET",
    output_dir: str | Path = "outputs",
) -> dict[str, Any]:
    """Run all analyses and export the seven required artifacts plus HTML charts."""
    bundle = datasets or load_datasets(data_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    validation = validate_datasets(bundle)
    vegetation = analyze_vegetation(bundle)
    spatial = build_spatial_grid(bundle)
    incidents = analyze_incidents(bundle)
    firms = process_nasa_firms(bundle)
    risk = generate_environmental_risk(bundle)
    cleaned = bundle.environmental.copy()
    cleaned["row_validation_status"] = "retained_after_validation"
    cleaned.to_csv(destination / "cleaned_environmental_grid.csv", index=False)
    vegetation.to_csv(destination / "vegetation_analysis.csv", index=False)
    risk.to_csv(destination / "environmental_risk_analysis.csv", index=False)
    _write_json(destination / "data_validation_report.json", validation)
    _write_json(destination / "spatial_grid.json", spatial)
    _write_json(destination / "incident_analysis.json", incidents)
    _write_json(destination / "nasa_firms_import_report.json", firms)
    visualization_outputs = _visualize(bundle, risk, destination)
    return {
        "validation": validation,
        "vegetation": vegetation,
        "spatial": spatial,
        "incidents": incidents,
        "firms": firms,
        "risk": risk,
        "output_dir": str(destination),
        "visualizations": visualization_outputs,
    }
