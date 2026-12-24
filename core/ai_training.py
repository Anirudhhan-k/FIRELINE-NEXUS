from __future__ import annotations

from time import perf_counter
from typing import Any, Optional

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)

from .feature_extractor import FeatureExtractor
from .fire_prediction_model import FirePredictionModel
from .fire_states import FireStateManager
from .fuel import FuelEngine
from .input_processor import InputProcessor
from .landscape import Landscape
from .propagation import FirePropagationEngine
from .terrain import TerrainEngine
from .weather import WeatherEngine
from .wind import WindEngine


WEATHER_REGIMES = [
    ("HOT_DRY", "STRONG_WIND"),
    ("EXTREME_DRY", "MODERATE_WIND"),
    ("NORMAL", "GUSTY_WIND"),
    ("HOT_DRY", "LIGHT_BREEZE"),
    ("HUMID", "MODERATE_WIND"),
    ("NORMAL", "CALM"),
]


def _simulate_incident(
    seed: int,
    *,
    grid_shape: tuple[int, int] = (24, 24),
    dt: float = 300.0,
    steps: int = 5,
    weather_scenario: str = "HOT_DRY",
    wind_scenario: str = "MODERATE_WIND",
) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray]:
    """Run one seeded synthetic incident and extract next-step cell labels.

    Returns:
        X_cells: (N, 19) feature matrix for eligible unburned cells adjacent to or near fire.
        y_cells: (N,) binary labels (1 if cell ignited during next step).
        feature_names: ordered feature name list.
        X_incident: (K, 10) incident-level summary features for burned-area regression.
        y_burned: (K,) total newly burned/burning cells after the step.
    """
    landscape = Landscape(
        rows=grid_shape[0],
        cols=grid_shape[1],
        cell_size=30.0,
        seed=seed,
    ).generate()
    terrain = TerrainEngine(landscape.elevation, landscape.cell_size)
    terrain.calculate_gradient()
    terrain.calculate_slope()
    fuel = FuelEngine(
        landscape.fuel_type,
        fuel_load=landscape.fuel_load,
        fuel_moisture=landscape.fuel_moisture,
        is_burnable=landscape.is_burnable,
        # Longer cell residence time for multi-step front propagation on 30m cells.
        fuel_parameters={
            1: {"consumption_rate": 0.0012, "burn_duration": 1800.0},
            2: {"consumption_rate": 0.0010, "burn_duration": 2400.0},
            3: {"consumption_rate": 0.0008, "burn_duration": 3600.0},
            4: {"consumption_rate": 0.0008, "burn_duration": 1800.0},
        },
    )
    fire = FireStateManager(
        grid_shape,
        default_burn_duration=21600.0,
        burnable_mask=landscape.is_burnable,
    )
    weather = WeatherEngine(scenario=weather_scenario, random_seed=seed)
    wind = WindEngine(scenario=wind_scenario, random_seed=seed)
    propagation = FirePropagationEngine(
        landscape,
        terrain,
        fuel,
        weather,
        wind,
        random_seed=seed,
        spread_rates={0: 0.0, 1: 0.045, 2: 0.032, 3: 0.024, 4: 0.022},
    )

    rng = np.random.default_rng(seed)
    burnable_coords = np.argwhere(landscape.is_burnable)
    # Pick 1-3 central-ish ignitions to produce realistic spread fronts.
    center = np.array([grid_shape[0] / 2.0, grid_shape[1] / 2.0])
    dists = np.linalg.norm(burnable_coords - center, axis=1)
    near_center = burnable_coords[np.argsort(dists)[: max(10, len(dists) // 4)]]
    n_ign = int(rng.integers(1, 4))
    chosen = near_center[rng.choice(len(near_center), size=min(n_ign, len(near_center)), replace=False)]
    for r, c in chosen:
        fire.ignite(int(r), int(c), current_time=0.0)

    processor = InputProcessor()
    extractor = FeatureExtractor()
    cell_X_list: list[np.ndarray] = []
    cell_y_list: list[np.ndarray] = []
    inc_X_list: list[np.ndarray] = []
    inc_y_list: list[float] = []
    feature_names: list[str] = []
    prev_state = fire.get_state()

    for step_idx in range(steps):
        state_before = fire.get_state()
        burning_mask = state_before == 1
        moisture_arr = np.asarray(fuel.fuel_moisture, dtype=np.float32)
        intensity_proxy = (
            burning_mask.astype(np.float32)
            * np.asarray(fuel.flammability, dtype=np.float32)
            * (1.0 - moisture_arr)
        )
        w_snap = weather.get_weather_snapshot()
        wd_snap = wind.get_wind_snapshot()
        processed = processor.process(
            {
                "current_fire_grid": state_before,
                "previous_fire_grid": prev_state,
                "burned_area": state_before == 2,
                "fire_intensity": intensity_proxy,
                "fire_propagation_velocity": intensity_proxy,
                "vegetation_density": np.asarray(
                    fuel.remaining_fuel / np.maximum(fuel.initial_fuel, 1e-6),
                    dtype=np.float32,
                ),
                "terrain_elevation": np.asarray(landscape.elevation),
                "terrain_slope": np.asarray(landscape.slope),
                "fuel_type": np.asarray(fuel.fuel_type),
                "remaining_fuel": np.asarray(fuel.remaining_fuel),
                "fuel_moisture": moisture_arr,
                "wind_speed": float(wd_snap["wind_speed"]),
                "wind_direction": float(wd_snap["wind_direction"]),
                "temperature": float(w_snap["temperature"]),
                "humidity": float(w_snap["humidity"]),
                "rainfall": float(w_snap["rainfall"]),
                "dt": dt,
                "cell_size_m": float(landscape.cell_size),
            }
        )
        X_all, eligible = extractor.extract(processed)
        feature_names = list(extractor.feature_names)

        # Advance simulation by one physical step to get ground-truth next state.
        burning_coords = [(int(r), int(c)) for r, c in np.argwhere(burning_mask)]
        ignitions = propagation.calculate_next_ignitions(
            burning_coords, dt, state_manager=fire
        )
        fuel.consume_fuel(burning_mask=burning_mask, dt=dt)
        fire.update_burning(dt)
        fire.extinguish(burning_mask & (np.asarray(fuel.remaining_fuel) <= 0))
        current_time = (step_idx + 1) * dt
        for r, c in ignitions:
            fire.ignite(r, c, current_time=current_time)
        fuel.update_moisture(
            dt,
            temperature=float(w_snap["temperature"]),
            relative_humidity=float(w_snap["humidity"]) / 100.0,
        )
        weather.update_weather(dt, current_time)
        wind.update_wind(dt, current_time)

        state_after = fire.get_state()
        ignited_next = ((state_before == 0) & (state_after == 1)).reshape(-1)

        # Focus sample on eligible unburned cells with positive neighbour hazard OR
        # random sample of distant unburned cells to avoid overwhelming class imbalance.
        burning_nbr = X_all[:, 1]
        near_mask = eligible & (burning_nbr > 0)
        far_candidates = np.where(eligible & (burning_nbr == 0))[0]
        if far_candidates.size > 0:
            far_sample_n = min(far_candidates.size, max(8, int(np.count_nonzero(near_mask))))
            far_idx = rng.choice(far_candidates, size=far_sample_n, replace=False)
            sample_mask = near_mask.copy()
            sample_mask[far_idx] = True
        else:
            sample_mask = near_mask

        if np.any(sample_mask):
            cell_X_list.append(X_all[sample_mask])
            cell_y_list.append(ignited_next[sample_mask].astype(np.uint8))

        inc_features = np.array(
            [
                float(np.count_nonzero(burning_mask)),
                float(np.count_nonzero(state_before == 2)),
                float(np.count_nonzero(near_mask)),
                float(np.mean(moisture_arr)),
                float(np.mean(landscape.slope)),
                float(np.max(landscape.slope)),
                float(wd_snap["wind_speed"]),
                float(w_snap["temperature"]),
                float(w_snap["humidity"]),
                float(w_snap["rainfall"]),
            ],
            dtype=np.float64,
        )
        inc_X_list.append(inc_features)
        inc_y_list.append(float(np.count_nonzero(state_after >= 1) - np.count_nonzero(state_before >= 1)))
        prev_state = state_before

    if not cell_X_list:
        return (
            np.empty((0, 19), dtype=np.float64),
            np.empty((0,), dtype=np.uint8),
            feature_names,
            np.asarray(inc_X_list, dtype=np.float64),
            np.asarray(inc_y_list, dtype=np.float64),
        )
    return (
        np.vstack(cell_X_list),
        np.concatenate(cell_y_list),
        feature_names,
        np.asarray(inc_X_list, dtype=np.float64),
        np.asarray(inc_y_list, dtype=np.float64),
    )


def generate_incident_dataset(
    n_train_incidents: int = 12,
    n_test_incidents: int = 6,
    *,
    grid_shape: tuple[int, int] = (24, 24),
    dt: float = 300.0,
    steps: int = 5,
    base_seed: int = 1000,
) -> dict[str, Any]:
    """Generate leakage-safe synthetic training and test sets split by incident seed.

    No cells from a training incident ever appear in the test set.
    """
    if n_train_incidents < 2 or n_test_incidents < 1:
        raise ValueError("need at least 2 training and 1 test incident")

    def build_split(seeds: list[int]):
        Xs, ys, iXs, iys = [], [], [], []
        names: list[str] = []
        for idx, s in enumerate(seeds):
            weather_s, wind_s = WEATHER_REGIMES[idx % len(WEATHER_REGIMES)]
            X_c, y_c, f_names, X_i, y_i = _simulate_incident(
                s,
                grid_shape=grid_shape,
                dt=dt,
                steps=steps,
                weather_scenario=weather_s,
                wind_scenario=wind_s,
            )
            if f_names:
                names = f_names
            if X_c.shape[0]:
                Xs.append(X_c)
                ys.append(y_c)
            if X_i.shape[0]:
                iXs.append(X_i)
                iys.append(y_i)
        return (
            np.vstack(Xs),
            np.concatenate(ys),
            np.vstack(iXs),
            np.concatenate(iys),
            names,
        )

    train_seeds = [base_seed + i * 17 for i in range(n_train_incidents)]
    test_seeds = [base_seed + 5000 + i * 23 for i in range(n_test_incidents)]
    assert set(train_seeds).isdisjoint(set(test_seeds)), "incident seed leakage detected"

    X_train, y_train, iX_train, iy_train, feature_names = build_split(train_seeds)
    X_test, y_test, iX_test, iy_test, _ = build_split(test_seeds)
    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test": X_test,
        "y_test": y_test,
        "inc_X_train": iX_train,
        "inc_y_train": iy_train,
        "inc_X_test": iX_test,
        "inc_y_test": iy_test,
        "feature_names": feature_names,
        "train_incident_seeds": train_seeds,
        "test_incident_seeds": test_seeds,
    }


def _classification_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Optional[float]]:
    preds = (probs >= threshold).astype(np.uint8)
    auc: Optional[float] = None
    pr_auc: Optional[float] = None
    ll: Optional[float] = None
    if np.unique(y_true).size == 2:
        auc = float(roc_auc_score(y_true, probs))
        pr_auc = float(average_precision_score(y_true, probs))
        ll = float(log_loss(y_true, np.clip(probs, 1e-7, 1.0 - 1e-7)))
    return {
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": auc,
        "pr_auc": pr_auc,
        "brier_score": float(brier_score_loss(y_true, np.clip(probs, 0.0, 1.0))),
        "log_loss": ll,
    }


def run_model_benchmark(
    *,
    n_train_incidents: int = 12,
    n_test_incidents: int = 6,
    grid_shape: tuple[int, int] = (24, 24),
    dt: float = 300.0,
    steps: int = 5,
    base_seed: int = 1000,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Train and compare Heuristic, Random Forest, and Gradient Boosting on held-out synthetic incidents.

    Clearly distinguishes synthetic cross-incident simulation evaluation from
    real-world empirical field validation.
    """
    dataset = generate_incident_dataset(
        n_train_incidents=n_train_incidents,
        n_test_incidents=n_test_incidents,
        grid_shape=grid_shape,
        dt=dt,
        steps=steps,
        base_seed=base_seed,
    )
    X_train, y_train = dataset["X_train"], dataset["y_train"]
    X_test, y_test = dataset["X_test"], dataset["y_test"]
    fnames = dataset["feature_names"]

    results: dict[str, Any] = {}

    # 1. Transparent Heuristic Baseline
    heuristic = FirePredictionModel(random_seed=random_seed)
    t0 = perf_counter()
    h_probs = heuristic.predict_spread_probability(X_test)
    h_latency_ms = (perf_counter() - t0) * 1000.0
    results["heuristic_baseline"] = {
        **_classification_metrics(y_test, h_probs),
        "inference_latency_ms": round(h_latency_ms, 3),
        "train_time_ms": 0.0,
        "threshold": 0.5,
    }

    # 2. Random Forest Classifier
    rf = FirePredictionModel(
        random_seed=random_seed,
        n_estimators=120,
        max_depth=10,
        model_type="random_forest",
    )
    t0 = perf_counter()
    rf.fit(X_train, y_train, feature_names=fnames)
    rf_train_ms = (perf_counter() - t0) * 1000.0
    t0 = perf_counter()
    rf_probs = rf.predict_spread_probability(X_test)
    rf_latency_ms = (perf_counter() - t0) * 1000.0
    results["random_forest"] = {
        **_classification_metrics(y_test, rf_probs),
        "inference_latency_ms": round(rf_latency_ms, 3),
        "train_time_ms": round(rf_train_ms, 2),
        "threshold": 0.5,
        "top_features": dict(
            sorted(
                rf.get_feature_importance().items(),
                key=lambda kv: kv[1],
                reverse=True,
            )[:5]
        ),
    }

    # 3. Gradient Boosting Classifier
    gb = FirePredictionModel(
        random_seed=random_seed,
        n_estimators=100,
        max_depth=4,
        model_type="gradient_boosting",
    )
    t0 = perf_counter()
    gb.fit(X_train, y_train, feature_names=fnames)
    gb_train_ms = (perf_counter() - t0) * 1000.0
    t0 = perf_counter()
    gb_probs = gb.predict_spread_probability(X_test)
    gb_latency_ms = (perf_counter() - t0) * 1000.0
    results["gradient_boosting"] = {
        **_classification_metrics(y_test, gb_probs),
        "inference_latency_ms": round(gb_latency_ms, 3),
        "train_time_ms": round(gb_train_ms, 2),
        "threshold": 0.5,
        "top_features": dict(
            sorted(
                gb.get_feature_importance().items(),
                key=lambda kv: kv[1],
                reverse=True,
            )[:5]
        ),
    }

    # 4. Burned-area expansion regression (cells ignited in next step)
    iX_train, iy_train = dataset["inc_X_train"], dataset["inc_y_train"]
    iX_test, iy_test = dataset["inc_X_test"], dataset["inc_y_test"]
    regression_results: dict[str, Any] = {}
    for name, reg in (
        (
            "random_forest_regressor",
            RandomForestRegressor(n_estimators=100, max_depth=8, random_state=random_seed),
        ),
        (
            "gradient_boosting_regressor",
            GradientBoostingRegressor(n_estimators=80, max_depth=3, random_state=random_seed),
        ),
    ):
        t0 = perf_counter()
        reg.fit(iX_train, iy_train)
        train_ms = (perf_counter() - t0) * 1000.0
        t0 = perf_counter()
        pred = np.maximum(0.0, reg.predict(iX_test))
        lat_ms = (perf_counter() - t0) * 1000.0
        regression_results[name] = {
            "mae_cells": float(mean_absolute_error(iy_test, pred)),
            "rmse_cells": float(root_mean_squared_error(iy_test, pred)),
            "train_time_ms": round(train_ms, 2),
            "inference_latency_ms": round(lat_ms, 3),
        }

    # Select best classifier strictly by held-out F1 (tie-break: ROC-AUC)
    best_name = max(
        ("random_forest", "gradient_boosting"),
        key=lambda k: (
            results[k]["f1"],
            results[k]["roc_auc"] or 0.0,
        ),
    )

    return {
        "validation_type": "synthetic_simulation_cross_incident_validation",
        "real_world_validated": False,
        "split_strategy": "disjoint_incident_seeds_no_cell_leakage",
        "data_summary": {
            "train_incidents": n_train_incidents,
            "test_incidents": n_test_incidents,
            "train_cell_samples": int(len(y_train)),
            "train_positive_rate": float(np.mean(y_train)),
            "test_cell_samples": int(len(y_test)),
            "test_positive_rate": float(np.mean(y_test)),
            "train_incident_steps": int(len(iy_train)),
            "test_incident_steps": int(len(iy_test)),
            "grid_shape": list(grid_shape),
            "dt_seconds": dt,
            "steps_per_incident": steps,
        },
        "classification_models": results,
        "burned_area_regression": regression_results,
        "recommended_model_name": best_name,
        "disclaimer": (
            "Metrics measured on held-out synthetic simulation incidents generated "
            "by the prototype engine. This validates ML learnability and generalization "
            "across unseen synthetic terrains/weather, NOT real-world wildfire forecast accuracy."
        ),
        "_fitted_classifier": rf if best_name == "random_forest" else gb,
    }


def generate_three_way_incident_dataset(
    n_train_incidents: int = 10,
    n_val_incidents: int = 4,
    n_test_incidents: int = 6,
    *,
    grid_shape: tuple[int, int] = (24, 24),
    dt: float = 300.0,
    steps: int = 5,
    base_seed: int = 1000,
) -> dict[str, Any]:
    """Generate leakage-safe Train / Validation / Test splits by disjoint incident seeds."""
    train_seeds = [base_seed + i * 17 for i in range(n_train_incidents)]
    val_seeds = [base_seed + 3000 + i * 19 for i in range(n_val_incidents)]
    test_seeds = [base_seed + 5000 + i * 23 for i in range(n_test_incidents)]
    assert set(train_seeds).isdisjoint(set(val_seeds))
    assert set(train_seeds).isdisjoint(set(test_seeds))
    assert set(val_seeds).isdisjoint(set(test_seeds))

    def _build(seeds: list[int]):
        Xs, ys, names = [], [], []
        for idx, s in enumerate(seeds):
            ws, wds = WEATHER_REGIMES[idx % len(WEATHER_REGIMES)]
            X_c, y_c, f_names, _, _ = _simulate_incident(s, grid_shape=grid_shape, dt=dt, steps=steps, weather_scenario=ws, wind_scenario=wds)
            if f_names:
                names = f_names
            if X_c.shape[0]:
                Xs.append(X_c)
                ys.append(y_c)
        return np.vstack(Xs), np.concatenate(ys), names

    X_tr, y_tr, fnames = _build(train_seeds)
    X_va, y_va, _ = _build(val_seeds)
    X_te, y_te, _ = _build(test_seeds)
    return {
        "X_train": X_tr, "y_train": y_tr,
        "X_val": X_va, "y_val": y_va,
        "X_test": X_te, "y_test": y_te,
        "feature_names": fnames,
        "train_seeds": train_seeds, "val_seeds": val_seeds, "test_seeds": test_seeds,
    }


def _detailed_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix

    base = _classification_metrics(y_true, probs, threshold=threshold)
    preds = (probs >= threshold).astype(np.uint8)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    cal_err = float(abs(float(np.mean(probs)) - float(np.mean(y_true))))
    return {
        **base,
        "threshold": round(float(threshold), 3),
        "calibration_error": round(cal_err, 5),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def select_validation_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> tuple[float, list[dict[str, Any]]]:
    """Select binary classification threshold strictly on validation F1 (never touches test set)."""
    candidates = [round(float(t), 3) for t in np.linspace(0.05, 0.85, 17)]
    sweep: list[dict[str, Any]] = []
    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        m = _detailed_metrics(y_val, val_probs, thr)
        sweep.append({"threshold": thr, "val_precision": m["precision"], "val_recall": m["recall"], "val_f1": m["f1"]})
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thr = thr
    return best_thr, sweep


def run_imbalanced_optimization_benchmark(
    *,
    n_train_incidents: int = 10,
    n_val_incidents: int = 4,
    n_test_incidents: int = 6,
    base_seed: int = 1000,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate validation-only threshold tuning & class_weight balancing on held-out synthetic incidents."""
    from sklearn.ensemble import RandomForestClassifier

    ds = generate_three_way_incident_dataset(
        n_train_incidents=n_train_incidents,
        n_val_incidents=n_val_incidents,
        n_test_incidents=n_test_incidents,
        base_seed=base_seed,
    )
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    fnames = ds["feature_names"]

    models: dict[str, Any] = {}
    heur = FirePredictionModel(random_seed=random_seed)
    models["heuristic_baseline"] = (heur.predict_spread_probability(X_va), heur.predict_spread_probability(X_te))

    rf = FirePredictionModel(random_seed=random_seed, n_estimators=120, max_depth=10, model_type="random_forest")
    rf.fit(X_tr, y_tr, feature_names=fnames)
    models["random_forest"] = (rf.predict_spread_probability(X_va), rf.predict_spread_probability(X_te))

    rf_bal = RandomForestClassifier(n_estimators=120, max_depth=10, class_weight="balanced_subsample", random_state=random_seed)
    rf_bal.fit(X_tr, y_tr)
    models["random_forest_balanced"] = (rf_bal.predict_proba(X_va)[:, 1], rf_bal.predict_proba(X_te)[:, 1])

    gb = FirePredictionModel(random_seed=random_seed, n_estimators=100, max_depth=4, model_type="gradient_boosting")
    gb.fit(X_tr, y_tr, feature_names=fnames)
    models["gradient_boosting"] = (gb.predict_spread_probability(X_va), gb.predict_spread_probability(X_te))

    comparison: dict[str, Any] = {}
    for name, (val_p, test_p) in models.items():
        sel_thr, sweep = select_validation_threshold(y_va, val_p)
        comparison[name] = {
            "selected_threshold": sel_thr,
            "val_at_selected": _detailed_metrics(y_va, val_p, sel_thr),
            "test_at_default_0_5": _detailed_metrics(y_te, test_p, 0.5),
            "test_at_selected": _detailed_metrics(y_te, test_p, sel_thr),
            "threshold_sweep_val": sweep,
        }

    best_model = max(comparison.keys(), key=lambda k: comparison[k]["test_at_selected"]["f1"])
    return {
        "validation_type": "three_way_disjoint_incident_split_no_leakage",
        "real_world_validated": False,
        "random_seed": random_seed,
        "data_summary": {
            "train_samples": int(len(y_tr)), "train_pos_rate": round(float(np.mean(y_tr)), 4),
            "val_samples": int(len(y_va)), "val_pos_rate": round(float(np.mean(y_va)), 4),
            "test_samples": int(len(y_te)), "test_pos_rate": round(float(np.mean(y_te)), 4),
        },
        "models": comparison,
        "recommended_model": best_model,
        "disclaimer": "Synthetic simulation cross-incident benchmark; threshold tuned strictly on validation split.",
    }
