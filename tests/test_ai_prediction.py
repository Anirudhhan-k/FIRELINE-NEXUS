import json
from pathlib import Path

import numpy as np
import pytest

from core.input_processor import InputProcessor
from core.feature_extractor import FeatureExtractor
from core.fire_prediction_model import FirePredictionModel
from core.risk_classifier import RiskClassifier
from core.threat_detector import ThreatDetector
from core.evaluation_engine import EvaluationEngine


def synthetic_inputs(shape=(12, 12)):
    fire = np.zeros(shape, dtype=np.uint8)
    center_row = shape[0] // 2
    center_col = shape[1] // 2
    fire[center_row, center_col] = 1
    if shape[0] > center_row + 2 and shape[1] > center_col + 2:
        fire[center_row + 2, center_col + 2] = 2
    vegetation = np.ones(shape, dtype=np.float32)
    moisture = np.full(shape, 0.20, dtype=np.float32)
    elevation = np.arange(shape[1], dtype=np.float32)[None, :]
    elevation = np.repeat(elevation, shape[0], axis=0)
    slope = np.full(shape, 5.0, dtype=np.float32)
    return {
        "current_fire_grid": fire,
        "previous_fire_grid": np.zeros(shape, dtype=np.uint8),
        "burned_area": fire == 2,
        "fire_intensity": (fire == 1).astype(np.float32),
        "fire_propagation_velocity": np.full(shape, 0.01, dtype=np.float32),
        "vegetation_density": vegetation,
        "terrain_elevation": elevation,
        "terrain_slope": slope,
        "fuel_type": np.ones(shape, dtype=np.uint8),
        "remaining_fuel": vegetation.copy(),
        "fuel_moisture": moisture,
        "wind_speed": 8.0,
        "wind_direction": 90.0,
        "temperature": 35.0,
        "humidity": 30.0,
        "rainfall": 0.0,
        "dt": 900.0,
        "settlements": [{"name": "Synthetic Town", "row": 5, "col": 7, "radius": 2}],
        "infrastructure": [{"name": "Synthetic Road", "row": 8, "col": 4, "radius": 1}],
    }


def test_input_processor_accepts_synthetic_input():
    processed = InputProcessor().process(synthetic_inputs())
    assert processed["current_fire_grid"].shape == (12, 12)
    assert processed["humidity"] == 30


def test_missing_required_fire_grid():
    with pytest.raises(ValueError):
        InputProcessor().process({})


@pytest.mark.parametrize(
    "key,value",
    [
        ("fire_intensity", np.zeros((3, 3))),
        ("terrain_slope", np.zeros((3, 3))),
        ("vegetation_density", np.zeros((3, 3))),
        ("wind_speed", -1),
        ("humidity", 101),
        ("rainfall", -1),
    ],
)
def test_input_processor_rejects_invalid_data(key, value):
    inputs = synthetic_inputs((5, 5))
    inputs[key] = value
    with pytest.raises(ValueError):
        InputProcessor().process(inputs)


def test_missing_environment_uses_defaults():
    inputs = {"current_fire_grid": np.zeros((4, 4), dtype=np.uint8)}
    processed = InputProcessor().process(inputs)
    assert processed["temperature"] == 25
    assert processed["humidity"] == 50
    assert processed["wind_speed"] == 0


def test_feature_extractor_shape():
    processed = InputProcessor().process(synthetic_inputs())
    features, eligible = FeatureExtractor().extract(processed)
    assert features.shape[0] == 144
    assert features.shape[1] == 19
    assert eligible.shape == (144,)


def test_feature_extractor_uses_burning_neighbors():
    processed = InputProcessor().process(synthetic_inputs())
    features, eligible = FeatureExtractor().extract(processed)
    burning_feature = features[:, 1]
    assert np.max(burning_feature) > 0


def test_untrained_model_has_probabilities():
    model = FirePredictionModel(random_seed=42)
    features = np.random.default_rng(3).random((50, 19))
    probability = model.predict_spread_probability(features)
    assert np.all((probability >= 0) & (probability <= 1))


def test_untrained_model_rejects_missing_rainfall_feature():
    model = FirePredictionModel(random_seed=42)
    with pytest.raises(ValueError, match="missing required feature columns"):
        model.predict_spread_probability(np.zeros((1, 16)))


def test_fitted_random_forest():
    rng = np.random.default_rng(7)
    features = rng.random((200, 19))
    targets = (
        (features[:, 1] > 0.1)
        | (features[:, 14] > 0.7)
    ).astype(np.uint8)
    if np.unique(targets).size < 2:
        targets[:10] = 1
    model = FirePredictionModel(random_seed=7)
    model.fit(features, targets)
    probability = model.predict_spread_probability(features[:20])
    assert probability.shape == (20,)
    assert np.all((probability >= 0) & (probability <= 1))


@pytest.mark.parametrize("score,classification", [
    (10, "Very Low"),
    (30, "Low"),
    (50, "Moderate"),
    (70, "High"),
    (90, "Critical"),
])
def test_risk_classification(score, classification):
    assert RiskClassifier().classify_score(score) == classification


@pytest.mark.parametrize("score", [-1, 101, np.nan, np.inf])
def test_invalid_risk_score(score):
    with pytest.raises(ValueError):
        RiskClassifier().classify_score(score)


def test_risk_score_normalized():
    fire = np.zeros((5, 5), dtype=np.uint8)
    fire[2, 2] = 1
    probabilities = np.full(25, 0.5)
    high_risk = np.ones((5, 5), dtype=bool)
    score = RiskClassifier().calculate_current_score(
        probabilities,
        fire,
        high_risk,
    )
    assert 0 <= score <= 100


def test_threatened_asset_sets_conservative_high_risk_floor():
    inputs = synthetic_inputs()
    result = EvaluationEngine(random_seed=42).evaluate(inputs)

    assert result["threatened_settlements"]
    assert result["current_risk_score"] >= 60
    assert result["risk_classification"] in ("High", "Critical")


def test_threat_detector_settlement():
    fire = np.zeros((10, 10), dtype=np.uint8)
    fire[5, 5] = 1
    high_risk = np.zeros((10, 10), dtype=bool)
    threats = ThreatDetector().detect(
        high_risk,
        fire,
        [{"name": "Town", "row": 5, "col": 6, "radius": 1}],
        [],
    )
    assert threats["settlements"][0]["name"] == "Town"


def test_threat_detector_infrastructure():
    fire = np.zeros((10, 10), dtype=np.uint8)
    high_risk = np.zeros((10, 10), dtype=bool)
    high_risk[8, 4] = True
    threats = ThreatDetector().detect(
        high_risk,
        fire,
        [],
        [{"name": "Road", "row": 8, "col": 5, "radius": 1}],
    )
    assert threats["infrastructure"][0]["name"] == "Road"


def test_evaluation_engine_output():
    result = EvaluationEngine(random_seed=42).evaluate(synthetic_inputs())
    required = {
        "current_risk_score",
        "risk_classification",
        "predicted_spread_probability",
        "predicted_burned_area",
        "high_risk_coordinates",
        "threatened_settlements",
        "threatened_infrastructure",
        "confidence_level",
        "explanation",
    }
    assert set(required).issubset(result)
    assert 0 <= result["current_risk_score"] <= 100
    assert 0 <= result["confidence_level"] <= 1


def test_evaluation_engine_disclaimer():
    result = EvaluationEngine().evaluate(synthetic_inputs())
    assert "synthetic" in result["prediction_disclaimer"].lower()


def test_evaluation_engine_high_risk_coordinates():
    result = EvaluationEngine(
        random_seed=42,
        high_risk_threshold=0.1,
    ).evaluate(synthetic_inputs())
    assert isinstance(result["high_risk_coordinates"], list)


def test_ground_truth_metrics():
    engine = EvaluationEngine(random_seed=42)
    probability = np.array([0.1, 0.9, 0.8, 0.2])
    truth = np.array([0, 1, 1, 0])
    metrics = engine.evaluate_ground_truth(probability, truth)
    assert set(metrics) == {"precision", "recall", "f1", "roc_auc"}
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1"] == 1.0
    assert np.isfinite(metrics["roc_auc"])


@pytest.mark.parametrize(
    "probability,truth",
    [
        (np.array([0.1]), np.array([0, 1])),
        (np.array([np.nan]), np.array([1])),
        (np.array([0.5]), np.array([2])),
    ],
)
def test_invalid_ground_truth(probability, truth):
    with pytest.raises(ValueError):
        EvaluationEngine().evaluate_ground_truth(probability, truth)


def test_reproducible_trained_model():
    rng = np.random.default_rng(5)
    features = rng.random((100, 19))
    targets = (features[:, 1] > 0.5).astype(np.uint8)
    first = EvaluationEngine(random_seed=5)
    second = EvaluationEngine(random_seed=5)
    first.train(features, targets)
    second.train(features, targets)
    probability = rng.random((20, 19))
    np.testing.assert_array_equal(
        first.prediction_model.predict_spread_probability(probability),
        second.prediction_model.predict_spread_probability(probability),
    )


def test_synthetic_wind_humidity_conditions():
    engine = EvaluationEngine(random_seed=42)
    dry = synthetic_inputs()
    dry["humidity"] = 20
    wet = synthetic_inputs()
    wet["humidity"] = 80
    dry_result = engine.evaluate(dry)
    wet_result = engine.evaluate(wet)
    assert dry_result["predicted_spread_probability"] >= wet_result[
        "predicted_spread_probability"
    ]


def test_synthetic_terrain_condition():
    engine = EvaluationEngine()
    flat = synthetic_inputs()
    steep = synthetic_inputs()
    steep["terrain_slope"][:] = 60
    assert engine.evaluate(flat)["current_risk_score"] >= 0
    assert engine.evaluate(steep)["current_risk_score"] >= 0


def test_feature_matrix_contains_no_nonfinite_values():
    processed = InputProcessor().process(synthetic_inputs())
    features, eligible = FeatureExtractor().extract(processed)
    assert np.isfinite(features).all()


def test_empty_grid_rejected():
    with pytest.raises(ValueError):
        InputProcessor().process(
            {"current_fire_grid": np.zeros((0, 0), dtype=np.uint8)}
        )


def test_fractional_fuel_type_rejected():
    inputs = synthetic_inputs()
    inputs["fuel_type"] = np.full((12, 12), 1.5)
    with pytest.raises(ValueError):
        InputProcessor().process(inputs)


def test_edge_neighbor_fraction_uses_valid_neighbor_count():
    inputs = synthetic_inputs((2, 2))
    features, eligible = FeatureExtractor().extract(
        InputProcessor().process(inputs)
    )
    assert np.isfinite(features).all()


def test_threat_mask_shape_must_match():
    with pytest.raises(ValueError):
        ThreatDetector().detect(
            np.zeros((2, 2), dtype=bool),
            np.zeros((3, 3), dtype=np.uint8),
            [],
            [],
        )


def test_feature_width_mismatch_rejected():
    model = FirePredictionModel(random_seed=3)
    model.fit(
        np.random.default_rng(3).random((20, 19)),
        np.array([0] * 10 + [1] * 10),
    )
    with pytest.raises(ValueError):
        model.predict_spread_probability(
            np.random.default_rng(3).random((5, 18))
        )


def test_single_class_roc_auc_is_none():
    metrics = EvaluationEngine().evaluate_ground_truth(
        np.array([0.2, 0.3]),
        np.array([0, 0]),
    )
    assert metrics["roc_auc"] is None
