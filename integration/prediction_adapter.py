"""Member 1 + Member 2 -> Member 3 (predictive_ai) adapter.

Bridges Member 1's ``EnvironmentBundle`` and Member 2's ``FireStateSnapshot``
into the exact dictionary schema expected by ``predictive_ai/``.

Notes on real Member 3 implementation constraints discovered during audit:
  1. ``predictive_ai/prediction.py`` imports ``data.data_loader.validate_environment``
     and ``predictive_ai/spread_prediction.py`` imports ``data.synthetic_data``
     constants, neither of which exists in this workspace. This adapter registers
     minimal in-memory compatibility modules ONLY when absent so Member 3 files
     remain completely unmodified and strictly validated.
  2. ``predictive_ai/spread_prediction.py`` and ``uncertainty.py`` hardcode
     ``64 x 64`` bounds. ``calculate_risk()`` executes on the FULL native grid,
     while CA spread forecast & Monte Carlo execute on an exact real ``64 x 64``
     window centered on the active fire (preserving real cell data, CRS origin,
     and resolution — ZERO fabricated or interpolated data).
  3. Wind direction is converted from Member 2 (TOWARD, CCW from East) to
     Member 3's meteorological convention (FROM, CW from North).
"""

from __future__ import annotations

import sys
import types
from typing import Any, Optional

import numpy as np

from .contracts import (
    M3_FIRE_BURNED,
    M3_FIRE_BURNING,
    M3_FIRE_EXTINGUISHED,
    M3_FIRE_NON_BURNABLE,
    M3_FIRE_UNBURNED,
    EnvironmentBundle,
    FireStateSnapshot,
    GridSpec,
    PredictionInput,
    PredictionOutput,
    ccw_east_toward_to_met_from,
)

M3_CA_WINDOW_SIZE = 64


def _ensure_member3_data_shims() -> None:
    """Install minimal validating shims ONLY if Member 3's ``data.*`` package is absent."""
    if "data.synthetic_data" in sys.modules and "data.data_loader" in sys.modules:
        return

    try:
        import data.synthetic_data  # type: ignore[import-not-found]  # noqa: F401
        import data.data_loader  # type: ignore[import-not-found]  # noqa: F401
        return
    except ImportError:
        pass

    data_pkg = sys.modules.get("data")
    if data_pkg is None:
        data_pkg = types.ModuleType("data")
        sys.modules["data"] = data_pkg

    if "data.synthetic_data" not in sys.modules:
        syn_mod = types.ModuleType("data.synthetic_data")
        syn_mod.FIRE_UNBURNED = M3_FIRE_UNBURNED  # type: ignore[attr-defined]
        syn_mod.FIRE_BURNING = M3_FIRE_BURNING  # type: ignore[attr-defined]
        syn_mod.FIRE_BURNED = M3_FIRE_BURNED  # type: ignore[attr-defined]
        syn_mod.FIRE_EXTINGUISHED = M3_FIRE_EXTINGUISHED  # type: ignore[attr-defined]
        syn_mod.FIRE_NON_BURNABLE = M3_FIRE_NON_BURNABLE  # type: ignore[attr-defined]
        sys.modules["data.synthetic_data"] = syn_mod
        setattr(data_pkg, "synthetic_data", syn_mod)

    if "data.data_loader" not in sys.modules:
        loader_mod = types.ModuleType("data.data_loader")

        def validate_environment(environment: dict[str, Any]) -> bool:
            required = ("fuel", "moisture", "slope", "wind_speed", "wind_direction", "temperature", "fire_state")
            missing = [k for k in required if k not in environment]
            if missing:
                raise ValueError(f"predictive_ai environment missing key(s): {missing}")
            ref_shape = np.asarray(environment["fire_state"]).shape
            if len(ref_shape) != 2:
                raise ValueError(f"fire_state must be 2D, got {ref_shape}")
            for k in required:
                arr = np.asarray(environment[k])
                if arr.shape != ref_shape:
                    raise ValueError(f"{k} shape {arr.shape} != fire_state shape {ref_shape}")
                if not np.isfinite(arr).all():
                    raise ValueError(f"{k} contains NaN or infinite values")
            return True

        loader_mod.validate_environment = validate_environment  # type: ignore[attr-defined]
        sys.modules["data.data_loader"] = loader_mod
        setattr(data_pkg, "data_loader", loader_mod)


class PredictionAdapter:
    """Adapt Member 1 + Member 2 outputs to Member 3 (``predictive_ai``)."""

    @staticmethod
    def _compute_window_origin(
        grid: GridSpec,
        fire_state_m3: np.ndarray,
        window_size: int = M3_CA_WINDOW_SIZE,
    ) -> tuple[int, int]:
        rows, cols = grid.shape
        if rows < window_size or cols < window_size:
            raise ValueError(
                f"Member 3 CA forecast/Monte Carlo requires at least {window_size}x{window_size} "
                f"grid (hardcoded in predictive_ai/spread_prediction.py); got {rows}x{cols}."
            )
        burning = np.argwhere(fire_state_m3 == M3_FIRE_BURNING)
        if burning.size:
            cr = int(round(float(np.mean(burning[:, 0]))))
            cc = int(round(float(np.mean(burning[:, 1]))))
        else:
            cr, cc = rows // 2, cols // 2
        r0 = max(0, min(rows - window_size, cr - window_size // 2))
        c0 = max(0, min(cols - window_size, cc - window_size // 2))
        return (r0, c0)

    def build_input(
        self,
        env: EnvironmentBundle,
        fire: FireStateSnapshot,
        *,
        crop_to_64: bool = False,
    ) -> PredictionInput:
        """Build a strictly validated Member 3 ``PredictionInput`` payload."""
        env.validate()
        fire.validate()

        if env.provenance.scenario_id != fire.scenario_id:
            raise ValueError(
                f"Scenario mismatch: env='{env.provenance.scenario_id}' vs fire='{fire.scenario_id}'"
            )
        if env.grid.shape != fire.grid.shape:
            raise ValueError(
                f"Grid shape mismatch: env={env.grid.shape} vs fire={fire.grid.shape}"
            )
        if env.grid.crs != fire.grid.crs:
            raise ValueError(
                f"CRS mismatch: env='{env.grid.crs}' vs fire='{fire.grid.crs}'"
            )
        if not np.isclose(env.grid.resolution_m, fire.grid.resolution_m):
            raise ValueError(
                f"Resolution mismatch: env={env.grid.resolution_m}m vs fire={fire.grid.resolution_m}m"
            )

        # Dynamic fuel fraction from Member 2 remaining fuel relative to max class load.
        max_load = max(float(np.max(env.fuel_load_kg_m2)), 1e-6)
        fuel_norm = np.clip(fire.remaining_fuel_kg_m2 / max_load, 0.0, 1.0).astype(np.float32)
        fuel_norm[~fire.is_burnable] = 0.0

        # Spatial weather fields: preserve Member 1 spatial variation anchored to
        # Member 2's live time-stepped scalar delta.
        temp_delta = fire.temperature_c - float(np.mean(env.temperature_c[env.validity_mask]))
        temperature = np.clip(env.temperature_c + temp_delta, -100.0, 100.0).astype(np.float32)

        wspd_delta = fire.wind_speed_m_s - float(np.mean(env.wind_speed_m_s[env.validity_mask]))
        wind_speed = np.maximum(0.0, env.wind_speed_m_s + wspd_delta).astype(np.float32)

        # Convert Member 2 wind direction (TOWARD, CCW from East)
        # -> Member 3 meteorological bearing (FROM, CW from North).
        met_from_dir = float(ccw_east_toward_to_met_from(fire.wind_direction_ccw_east_toward))
        wind_direction = np.full(env.grid.shape, met_from_dir, dtype=np.float32)

        environment: dict[str, np.ndarray] = {
            "fuel": fuel_norm,
            "moisture": fire.fuel_moisture.astype(np.float32).copy(),
            "slope": env.slope_deg.astype(np.float32).copy(),
            "wind_speed": wind_speed,
            "wind_direction": wind_direction,
            "temperature": temperature,
            "fire_state": fire.fire_state_m3.astype(np.uint8).copy(),
            "burnable_mask": fire.is_burnable.astype(bool).copy(),
        }

        warnings = list(env.provenance.warnings)
        target_grid = env.grid
        origin = (0, 0)
        is_cropped = False

        if crop_to_64 and env.grid.shape != (M3_CA_WINDOW_SIZE, M3_CA_WINDOW_SIZE):
            r0, c0 = self._compute_window_origin(env.grid, fire.fire_state_m3, M3_CA_WINDOW_SIZE)
            r1, c1 = r0 + M3_CA_WINDOW_SIZE, c0 + M3_CA_WINDOW_SIZE
            environment = {k: v[r0:r1, c0:c1].copy() for k, v in environment.items()}
            target_grid = env.grid.crop(r0, c0, M3_CA_WINDOW_SIZE, M3_CA_WINDOW_SIZE)
            origin = (r0, c0)
            is_cropped = True
            warnings.append(
                f"Extracted exact {M3_CA_WINDOW_SIZE}x{M3_CA_WINDOW_SIZE} window at origin ({r0}, {c0}) "
                f"because predictive_ai hardcodes 64x64 CA bounds."
            )

        payload = PredictionInput(
            scenario_id=env.provenance.scenario_id,
            grid=target_grid,
            environment=environment,
            window_origin=origin,
            is_cropped_window=is_cropped,
            warnings=warnings,
        )
        payload.validate()
        return payload

    def run(
        self,
        env: EnvironmentBundle,
        fire: FireStateSnapshot,
        *,
        monte_carlo_runs: int = 10,
        forecast_minutes: tuple[int, ...] = (10, 20, 30, 60),
        seed: int = 42,
        ground_truth_64: Optional[np.ndarray] = None,
    ) -> PredictionOutput:
        """Execute real Member 3 risk, spread forecast, and Monte Carlo models.

        Risk map runs on the FULL native grid. Spread forecast and Monte Carlo
        run on the exact active-fire 64x64 window (no fake padding or resizing).
        """
        _ensure_member3_data_shims()
        from predictive_ai.evaluation import evaluate_prediction
        from predictive_ai.random_forest import random_forest_status
        from predictive_ai.risk_model import calculate_risk
        from predictive_ai.spread_prediction import forecast_fire_spread
        from predictive_ai.uncertainty import monte_carlo

        # 1. Full native-grid risk map from Member 3.
        # risk_model.py compares wind_toward (FROM + 180) against reference_direction (TOWARD CW from N).
        full_input = self.build_input(env, fire, crop_to_64=False)
        met_from_dir = float(np.mean(full_input.environment["wind_direction"]))
        met_toward_dir = (met_from_dir + 180.0) % 360.0
        risk_res = calculate_risk(
            full_input.environment,
            reference_direction=met_toward_dir,
        )

        # 2. Exact 64x64 window for Member 3 CA & Monte Carlo (hardcoded 64x64 in Member 3).
        win_input = self.build_input(env, fire, crop_to_64=True)
        cfg = {
            "seed": int(seed),
            "cell_resolution_m": float(win_input.grid.resolution_m),
            "time_step_seconds": 600,
            "forecast_minutes": tuple(int(m) for m in forecast_minutes),
        }
        forecast = forecast_fire_spread(win_input.environment, cfg)
        mc = monte_carlo(
            win_input.environment,
            cfg,
            runs=int(monte_carlo_runs),
            forecast_minutes=int(max(forecast_minutes)),
        )
        final_min = int(max(forecast_minutes))
        eval_metrics = evaluate_prediction(forecast[final_min], ground_truth_64)
        rf_status = random_forest_status()

        return PredictionOutput(
            scenario_id=env.provenance.scenario_id,
            grid=env.grid,
            window_grid=win_input.grid,
            window_origin=win_input.window_origin,
            risk_map=np.asarray(risk_res["risk_score"], dtype=np.float64),
            risk_class=np.asarray(risk_res["risk_class"]),
            predicted_fire={int(k): np.asarray(v, dtype=np.uint8) for k, v in forecast.items()},
            burn_probability=np.asarray(mc["burn_probability"], dtype=np.float64),
            uncertainty_map=np.asarray(mc["uncertainty_map"], dtype=np.float64),
            monte_carlo_statistics=dict(mc["statistics"]),
            random_forest_status=dict(rf_status),
            evaluation_metrics=dict(eval_metrics),
            warnings=win_input.warnings,
            data_status=(
                "synthetic_prototype_not_calibrated"
                if env.provenance.synthetic
                else "entered_or_verified_not_calibrated"
            ),
        )
