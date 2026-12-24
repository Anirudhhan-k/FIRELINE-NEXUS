from __future__ import annotations

from time import perf_counter
from typing import Mapping

import numpy as np

from .decision_engine import DecisionEngine


SCENARIOS: dict[str, dict[str, object]] = {
    "HIGH_WIND_DRY": {
        "weather": "HOT_DRY",
        "wind": "STRONG_WIND",
        "temperature": 38.0,
        "humidity": 18.0,
        "ignition_pattern": "SINGLE_POINT",
    },
    "LOW_HUMIDITY_HOT": {
        "weather": "EXTREME_DRY",
        "wind": "MODERATE_WIND",
        "temperature": 42.0,
        "humidity": 10.0,
        "ignition_pattern": "SINGLE_POINT",
    },
    "STEEP_CHANGING_WIND": {
        "weather": "NORMAL",
        "wind": "GUSTY_WIND",
        "temperature": 30.0,
        "humidity": 35.0,
        "ignition_pattern": "SINGLE_POINT",
    },
    "MULTIPLE_IGNITIONS": {
        "weather": "NORMAL",
        "wind": "LIGHT_BREEZE",
        "temperature": 28.0,
        "humidity": 45.0,
        "ignition_pattern": "MULTIPLE_POINTS",
    },
    "SETTLEMENT_APPROACH": {
        "weather": "HOT_DRY",
        "wind": "MODERATE_WIND",
        "temperature": 36.0,
        "humidity": 22.0,
        "ignition_pattern": "SINGLE_POINT",
    },
}


class ScenarioRunner:
    """Build and execute documented synthetic scenario configurations."""

    def __init__(self, controller) -> None:
        self.controller = controller

    def run(
        self,
        name: str,
        *,
        duration_seconds: float = 3600.0,
        dt: float = 900.0,
        ignition_points: list[tuple[int, int]] | None = None,
    ) -> dict[str, object]:
        if name not in SCENARIOS:
            raise ValueError(f"unknown scenario: {name}")
        if (
            isinstance(duration_seconds, bool)
            or isinstance(dt, bool)
            or not np.isscalar(duration_seconds)
            or not np.isscalar(dt)
            or not np.isfinite(duration_seconds)
            or not np.isfinite(dt)
            or duration_seconds <= 0
            or dt <= 0
        ):
            raise ValueError("duration and dt must be positive")
        duration_seconds = float(duration_seconds)
        dt = float(dt)
        configuration = dict(SCENARIOS[name])
        self._configure_environment(configuration, duration_seconds)

        if name == "SETTLEMENT_APPROACH" and not self.controller._settlements:
            row = self.controller.fire.shape[0] // 2 - 1
            col = self.controller.fire.shape[1] // 2
            self.controller.set_threat_assets(
                settlements=[
                    {
                        "name": "Synthetic settlement",
                        "row": max(0, row),
                        "col": col,
                        "radius": 1,
                    }
                ],
                infrastructure=self.controller._infrastructure,
            )

        if name == "MULTIPLE_IGNITIONS":
            points = ignition_points or [
                (
                    int(self.controller.fire.shape[0] * 0.35),
                    int(self.controller.fire.shape[1] * 0.35),
                ),
                (
                    int(self.controller.fire.shape[0] * 0.65),
                    int(self.controller.fire.shape[1] * 0.65),
                ),
            ]
        else:
            points = ignition_points or [
                (
                    int(self.controller.fire.shape[0] * 0.5),
                    int(self.controller.fire.shape[1] * 0.5),
                )
            ]

        initial_weather = self.controller.weather.get_weather_snapshot()
        initial_wind = self.controller.wind.get_wind_snapshot()
        accepted = []
        for row, col in points:
            if self.controller.fire.ignite(
                row,
                col,
                current_time=0.0,
            ):
                accepted.append((row, col))

        initial_prediction_started = perf_counter()
        initial_prediction = self.controller.get_ai_prediction()
        prediction_latency = perf_counter() - initial_prediction_started

        elapsed = 0.0
        snapshots = []
        risk_timeline = []
        step_durations = []
        run_started = perf_counter()
        while elapsed < duration_seconds:
            interval = min(dt, duration_seconds - elapsed)
            step_started = perf_counter()
            snapshot = self.controller.step(interval)
            step_durations.append(perf_counter() - step_started)
            snapshots.append(snapshot)
            elapsed += interval
            prediction_started = perf_counter()
            prediction = self.controller.get_ai_prediction()
            prediction_latency += perf_counter() - prediction_started
            risk_timeline.append(
                {
                    "simulation_time": float(snapshot["simulation_time"]),
                    "risk_score": float(prediction["current_risk_score"]),
                    "risk_classification": str(
                        prediction["risk_classification"]
                    ),
                    "threatened_settlement_count": len(
                        prediction["threatened_settlements"]
                    ),
                    "threatened_infrastructure_count": len(
                        prediction["threatened_infrastructure"]
                    ),
                }
            )

        simulation_wall_seconds = perf_counter() - run_started
        final = self.controller.get_snapshot()
        prediction = (
            prediction
            if snapshots
            else initial_prediction
        )

        decision_engine = self.controller.decision or DecisionEngine(
            cell_size_m=self.controller.landscape.cell_size
        )
        decision_started = perf_counter()
        decision = decision_engine.generate_decision(
            prediction,
            fire_grid=self.controller.fire.get_state(),
            intensity_grid=self.controller.intensity,
            settlements=self.controller._settlements,
        )
        decision_latency = perf_counter() - decision_started

        return {
            "scenario": name,
            "data_status": "synthetic",
            "configuration": configuration,
            "data_provenance": {
                "terrain": "synthetic_landscape",
                "fuel": "synthetic_landscape",
                "weather": "synthetic_scenario_profile",
                "wind": "synthetic_scenario_profile",
            },
            "accepted_ignitions": [
                {"row": row, "col": col}
                for row, col in accepted
            ],
            "initial_conditions": {
                "weather": initial_weather,
                "wind": initial_wind,
            },
            "duration_seconds": float(duration_seconds),
            "dt_seconds": float(dt),
            "snapshots": snapshots,
            "initial_ai_assessment": initial_prediction,
            "risk_timeline": risk_timeline,
            "final_snapshot": final,
            "final_ai_assessment": prediction,
            "final_decision_support": decision,
            "validation_status": "synthetic_simulation_not_independent_validation",
            "performance": {
                "simulation_wall_seconds": float(simulation_wall_seconds),
                "average_step_wall_seconds": float(
                    np.mean(step_durations) if step_durations else 0.0
                ),
                "prediction_latency_seconds": float(prediction_latency),
                "decision_latency_seconds": float(decision_latency),
                "step_count": len(snapshots),
            },
        }

    def _configure_environment(
        self,
        configuration: Mapping[str, object],
        duration_seconds: float,
    ) -> None:
        weather = self.controller.weather
        weather.set_weather_scenario(str(configuration["weather"]))
        weather.apply_weather_profile(
            [
                {
                    "time": 0.0,
                    "temperature": float(configuration["temperature"]),
                    "humidity": float(configuration["humidity"]),
                    "rainfall": 0.0,
                },
                {
                    "time": duration_seconds,
                    "temperature": float(configuration["temperature"]),
                    "humidity": float(configuration["humidity"]),
                    "rainfall": 0.0,
                },
            ]
        )

        wind = self.controller.wind
        wind.set_wind_scenario(str(configuration["wind"]))
        wind.initialize_wind()
        if configuration["wind"] == "GUSTY_WIND":
            initial_direction = float(wind.get_wind_direction())
            wind.apply_wind_profile(
                [
                    {
                        "time": 0.0,
                        "speed": wind.get_wind_speed(),
                        "direction": initial_direction,
                    },
                    {
                        "time": duration_seconds / 2.0,
                        "speed": wind.get_wind_speed(),
                        "direction": (initial_direction + 90.0) % 360.0,
                    },
                    {
                        "time": duration_seconds,
                        "speed": wind.get_wind_speed(),
                        "direction": (initial_direction + 180.0) % 360.0,
                    },
                ]
            )
