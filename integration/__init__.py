"""Milestone 1 shared integration contract and adapters for THE FIRELINE.

Connects:
    Member 1 (Data Engineering exports)
      -> integration.data_adapter
    Member 2 (Physics SimulationController in core/)
      -> integration.fire_adapter
    Member 3 (Predictive AI in predictive_ai/)
      -> integration.prediction_adapter

Member 4 (THE_FIRELINE_MEMBER4/) is intentionally untouched in Milestone 1.
"""

from .contracts import (
    DEFAULT_WIND_DIRECTION_NOTE,
    MEMBER1_VEG_TO_MEMBER2_FUEL,
    EnvironmentBundle,
    FireStateSnapshot,
    GridSpec,
    PredictionInput,
    PredictionOutput,
    ProvenanceInfo,
    ResponseCoordination,
    SuppressionIntervention,
    ccw_east_toward_to_met_from,
    kmh_to_ms,
    met_from_to_ccw_east_toward,
    ms_to_compass,
    ms_to_kmh,
    utm43n_to_wgs84,
)
from .data_adapter import DataAdapter, load_member1_environment
from .fire_adapter import FireAdapter, create_member2_controller
from .prediction_adapter import PredictionAdapter
from .coordination_adapter import CoordinationAdapter
from .orchestrator import FirelineOrchestrator

__all__ = [
    "DEFAULT_WIND_DIRECTION_NOTE",
    "MEMBER1_VEG_TO_MEMBER2_FUEL",
    "GridSpec",
    "ProvenanceInfo",
    "EnvironmentBundle",
    "FireStateSnapshot",
    "PredictionInput",
    "PredictionOutput",
    "ResponseCoordination",
    "SuppressionIntervention",
    "kmh_to_ms",
    "ms_to_kmh",
    "ccw_east_toward_to_met_from",
    "met_from_to_ccw_east_toward",
    "ms_to_compass",
    "utm43n_to_wgs84",
    "DataAdapter",
    "load_member1_environment",
    "FireAdapter",
    "create_member2_controller",
    "PredictionAdapter",
    "CoordinationAdapter",
    "FirelineOrchestrator",
]
