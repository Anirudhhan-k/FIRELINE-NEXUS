"""Unified Model Registry for THE FIRELINE Modules 1-22."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


MODEL_REGISTRY: list[dict[str, Any]] = [
    {
        "model_id": "m2_cellular_automaton",
        "version": "2.0.0",
        "model_type": "Physics-Based 2D Cellular Automaton",
        "training_dataset": "N/A (Deterministic physical parameterization)",
        "evaluation_dataset": "Mission 01 64x64x100m Nilgiris Benchmark",
        "features": ["elevation_m", "slope_deg", "aspect_deg", "fuel_load", "fuel_moisture", "wind_speed", "wind_direction", "temperature", "humidity"],
        "validation_status": "BENCHMARKED",
        "known_limitations": "Academic CA model; omits spotting, crown-fire vertical coupling, and live suppression hydraulics.",
        "created_at_utc": _utc_now_iso(),
    },
    {
        "model_id": "blackout_reconstruction_forecaster",
        "version": "1.0.0",
        "model_type": "Reliability-Weighted Bayesian/Gaussian State Reconstruction + 30m/60m Spread",
        "training_dataset": "CAL01 (Synthetic Multi-Source FIRMS)",
        "evaluation_dataset": "BLIND01 & BLIND02 (Evaluator-Only Ground Truth)",
        "features": ["available_packets_le_T", "sensor_reliability", "frp", "confidence", "wind_vector"],
        "validation_status": "BLIND_EVALUATED",
        "known_limitations": "Evaluated on synthetic degraded satellite streams; real-world sensor outage patterns may differ.",
        "created_at_utc": _utc_now_iso(),
    },
    {
        "model_id": "m16_risk_random_forest",
        "version": "1.0.0",
        "model_type": "RandomForestClassifier + Multi-Factor Susceptibility Index",
        "training_dataset": "CAL01 + Mission 01 Environmental Grid (Temporal/Spatial Split)",
        "evaluation_dataset": "CAL01 Holdout Split",
        "features": ["fuel_load_index", "weather_danger_index", "terrain_index"],
        "validation_status": "VALIDATED_WITH_BASELINE",
        "known_limitations": "Backtested on CAL01 synthetic ground truth; real multi-year fire perimeter archives not bundled.",
        "created_at_utc": _utc_now_iso(),
    },
    {
        "model_id": "m19_dnbr_spectral_classifier",
        "version": "1.0.0",
        "model_type": "USGS dNBR / dNDVI Spectral Burn Severity Classifier",
        "training_dataset": "N/A (Threshold-based physical spectral indices)",
        "evaluation_dataset": "Synthetic Pre/Post Spectral Demonstration Pair",
        "features": ["NIR", "SWIR2", "SWIR1", "Red", "cloud_mask"],
        "validation_status": "UNIT_VALIDATED",
        "known_limitations": "Requires Sentinel-2/Landsat credentials for live imagery; estimates are not verified ground truth.",
        "created_at_utc": _utc_now_iso(),
    },
    {
        "model_id": "m15_emergency_optimizer",
        "version": "1.0.0",
        "model_type": "Multi-Scenario Constrained Dispatch & Evacuation Planner",
        "training_dataset": "Member 4 Fleet Catalog + Nilgiris Water/Population Catalog",
        "evaluation_dataset": "Multi-Scenario Unit & API Suite",
        "features": ["travel_time_min", "water_capacity", "population_proximity", "spread_bearing"],
        "validation_status": "UNIT_VALIDATED",
        "known_limitations": "Operates in SIMULATED_DISPATCH mode with estimated routes until live CAD/traffic APIs connect.",
        "created_at_utc": _utc_now_iso(),
    },
]


def list_registered_models() -> list[dict[str, Any]]:
    return [dict(m) for m in MODEL_REGISTRY]


def get_registered_model(model_id: str) -> dict[str, Any]:
    for m in MODEL_REGISTRY:
        if m["model_id"] == model_id:
            return dict(m)
    raise KeyError(f"Unknown model_id: {model_id}")
