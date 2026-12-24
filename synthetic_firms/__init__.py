"""Module 14 (Synthetic Multi-Source Satellite & Blind Evaluation) for THE FIRELINE."""

from .blackout_pipeline import (
    BlackoutIntelligencePipeline,
    BlindEvaluationManager,
    SyntheticDatasetLoader,
)
from .config import (
    DATASET_VERSION,
    DEFAULT_SYNTHETIC_SOURCES,
    PROVENANCE_LABEL,
    SCENARIO_SPECS,
    SYNTHETIC_CELL_SIZE_M,
    SYNTHETIC_DT_SECONDS,
    SYNTHETIC_GRID_SIZE,
)
from .exporter import generate_all_synthetic_datasets
from .satellite_degradation import EnvironmentalSensorGenerator, ObservationDegradationEngine
from .validator import SyntheticDatasetValidator
from .wildfire_truth import WildfireGroundTruthGenerator

__all__ = [
    "DATASET_VERSION",
    "DEFAULT_SYNTHETIC_SOURCES",
    "PROVENANCE_LABEL",
    "SCENARIO_SPECS",
    "SYNTHETIC_CELL_SIZE_M",
    "SYNTHETIC_DT_SECONDS",
    "SYNTHETIC_GRID_SIZE",
    "WildfireGroundTruthGenerator",
    "ObservationDegradationEngine",
    "EnvironmentalSensorGenerator",
    "SyntheticDatasetLoader",
    "BlackoutIntelligencePipeline",
    "BlindEvaluationManager",
    "SyntheticDatasetValidator",
    "generate_all_synthetic_datasets",
]
