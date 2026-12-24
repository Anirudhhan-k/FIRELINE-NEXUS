from __future__ import annotations

import logging
import os
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from core.ai_training import run_model_benchmark
from core.decision_engine import DecisionEngine
from core.evaluation_engine import EvaluationEngine
from core.fire_states import FireStateManager
from core.fuel import FuelEngine
from core.geospatial import GeospatialAdapter
from core.landscape import Landscape
from core.propagation import FirePropagationEngine
from core.resource_manager import ResourceManager
from core.scenario_runner import SCENARIOS, ScenarioRunner
from core.simulation import SimulationController
from core.terrain import TerrainEngine
from core.weather import WeatherEngine
from core.wind import WindEngine
from integration import FirelineOrchestrator, SuppressionIntervention
from firms import FIRMSClient, FIRMSConfig, FIRMSIngestionPipeline, NILGIRIS_BOUNDS, ObservationStore, FIRMSServiceError  # noqa: E402
from firms.multi_source import MultiSatelliteFIRMSService, OBSERVATION_WINDOWS_DAYS, SUPPORTED_LIVE_SOURCES, compare_satellite_sources  # noqa: E402
from risk_intelligence import RiskIntelligenceEngine
from module13 import UnifiedSimulationConfig, UnifiedSimulationEngine
from module14 import Module14Config, Module14Engine, Module14Result

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("wildfire.api")

app = FastAPI(
    title="Wildfire Simulation Decision Support API",
    version="2.0",
    description=(
        "Controller-backed prototype wildfire simulation, AI spread prediction, "
        "explainable risk analysis, and MILP resource optimization API. "
        "All recommendations require authorized human approval."
    ),
)

_cors_origins = [
    o.strip()
    for o in os.getenv("FIRELINE_CORS_ORIGINS", "http://localhost:8501,http://localhost:8502").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["Authorization", "Content-Type", "X-Correlation-ID"],
)


@app.middleware("http")
async def fireline_security_observability_middleware(request: Request, call_next):
    from module23 import get_api_metrics, get_rate_limiter

    corr_id = request.headers.get("X-Correlation-ID") or secrets.token_hex(8)
    client_ip = request.client.host if request.client else "unknown"
    if not get_rate_limiter().check(client_ip):
        return JSONResponse(status_code=429, content={"detail": "Rate limit exceeded", "correlation_id": corr_id})
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        latency_ms = (time.perf_counter() - t0) * 1000.0
        get_api_metrics().record(500, latency_ms)
        logger.exception("Unhandled error correlation_id=%s", corr_id)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "correlation_id": corr_id},
        )
    latency_ms = (time.perf_counter() - t0) * 1000.0
    get_api_metrics().record(response.status_code, latency_ms)
    response.headers["X-Correlation-ID"] = corr_id
    return response

_SESSION_LOCK = threading.Lock()
_SESSION: dict[str, Any] = {
    "controller": None,
    "scenario": None,
    "provenance": {},
    "approval_log": [],
    "orchestrator": None,
    "firms_store": None,
}
_MODULE14_RESULT: Module14Result | None = None


class FIRMSIngestRequest(BaseModel):
    source: Optional[str] = Field(None, pattern="^(MODIS_NRT|MODIS_SP|VIIRS_SNPP_NRT|VIIRS_SNPP_SP|VIIRS_NOAA20_NRT|VIIRS_NOAA20_SP|VIIRS_NOAA21_NRT|VIIRS_NOAA21_SP)$")
    day_range: int = Field(1, ge=1, le=5)
    query_date: Optional[str] = None


class PredictionRequest(BaseModel):
    current_risk_score: float = Field(..., ge=0.0, le=100.0)
    predicted_spread_probability: float = Field(..., ge=0.0, le=1.0)
    high_risk_coordinates: list[dict[str, Any]] = []
    threatened_settlements: list[dict[str, Any]] = []
    threatened_infrastructure: list[dict[str, Any]] = []


class StartSimulationRequest(BaseModel):
    scenario: str = "HIGH_WIND_DRY"
    region: str = "SYNTHETIC_GRID"  # "SYNTHETIC_GRID" or "NILGIRIS_REFERENCE"
    rows: int = Field(40, ge=15, le=150)
    cols: int = Field(50, ge=15, le=150)
    cell_size_m: float = Field(30.0, gt=0.0, le=500.0)
    seed: int = Field(42, ge=0, le=100000)
    temperature_c: Optional[float] = Field(None, ge=-50.0, le=70.0)
    humidity_pct: Optional[float] = Field(None, ge=0.0, le=100.0)
    wind_speed_m_s: Optional[float] = Field(None, ge=0.0, le=50.0)
    wind_direction_deg: Optional[float] = Field(None, ge=0.0, lt=360.0)
    ignition_points: Optional[list[tuple[int, int]]] = None


class StepSimulationRequest(BaseModel):
    dt: float = Field(300.0, gt=0.0, le=3600.0)
    n_steps: int = Field(1, ge=1, le=20)


class RunScenarioRequest(BaseModel):
    scenario: str = "HIGH_WIND_DRY"
    rows: int = Field(30, ge=15, le=100)
    cols: int = Field(30, ge=15, le=100)
    duration_seconds: float = Field(1800.0, gt=0.0, le=14400.0)
    dt: float = Field(300.0, gt=0.0, le=1800.0)
    seed: int = Field(42, ge=0, le=100000)


class ApprovalRequest(BaseModel):
    approved_by: str = Field(..., min_length=1, max_length=100)
    status: str = Field(..., pattern="^(approved|modified|rejected)$")
    notes: str = Field("", max_length=500)


class BenchmarkRequest(BaseModel):
    n_train_incidents: int = Field(8, ge=2, le=30)
    n_test_incidents: int = Field(4, ge=1, le=15)
    grid_size: int = Field(20, ge=12, le=40)
    steps: int = Field(4, ge=2, le=10)


class Module14AnalyzeRequest(BaseModel):
    output_dir: Optional[str] = None


class IntegratedStartRequest(BaseModel):
    ignition_points: list[tuple[int, int]] = [(50, 50)]
    scenario_id: str = Field("api-scenario", min_length=1, max_length=100)
    seed: int = Field(42, ge=0, le=100000)


class IntegratedAdvanceRequest(BaseModel):
    steps: int = Field(1, ge=1, le=20)
    dt: float = Field(300.0, gt=0.0, le=3600.0)


class MissionActionRequest(BaseModel):
    operator_note: str = Field("", max_length=500)


class IntegratedInterventionRequest(BaseModel):
    scenario_id: str = Field(..., min_length=1, max_length=100)
    cells: list[tuple[int, int]] = Field(..., min_length=1)
    approved: bool
    intervention_id: str = Field(..., min_length=1, max_length=100)
    approved_by: str = Field("incident_commander", min_length=1, max_length=100)
    efficacy: float = Field(1.0, ge=0.0, le=1.0)
    rationale: str = Field("", max_length=500)


def _build_controller(
    *,
    scenario: str = "HIGH_WIND_DRY",
    region: str = "SYNTHETIC_GRID",
    rows: int = 40,
    cols: int = 50,
    cell_size_m: float = 30.0,
    seed: int = 42,
    temperature_c: Optional[float] = None,
    humidity_pct: Optional[float] = None,
    wind_speed_m_s: Optional[float] = None,
    wind_direction_deg: Optional[float] = None,
) -> tuple[SimulationController, dict[str, str]]:
    if scenario not in SCENARIOS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown scenario '{scenario}'. Valid: {sorted(SCENARIOS)}",
        )
    if region == "NILGIRIS_REFERENCE":
        ref = GeospatialAdapter.build_nilgiris_reference_landscape(
            rows=rows, cols=cols, cell_size_m=max(cell_size_m, 60.0), seed=seed
        )
        landscape = ref["landscape"]
        settlements = ref["settlements"]
        infrastructure = ref["infrastructure"]
        resources = ref["resources"]
        provenance = dict(ref["provenance"])
    else:
        landscape = Landscape(
            rows=rows, cols=cols, cell_size=cell_size_m, seed=seed
        ).generate()
        settlements = [
            {
                "name": "Synthetic Town",
                "row": max(0, rows // 2 - 4),
                "col": min(cols - 1, cols // 2 + 5),
                "radius": 3,
                "population": 1200,
            }
        ]
        infrastructure = [
            {
                "name": "Synthetic Highway",
                "row": min(rows - 1, rows // 2 + 5),
                "col": max(0, cols // 2 - 4),
                "radius": 2,
                "criticality": "critical",
            }
        ]
        resources = [
            {"id": "team_1", "type": "fire_team", "capacity": 12, "available": True, "location": {"row": 2, "col": 2}},
            {"id": "team_2", "type": "fire_team", "capacity": 12, "available": True, "location": {"row": rows - 3, "col": 2}},
            {"id": "engine_1", "type": "fire_engine", "capacity": 10, "available": True, "location": {"row": 2, "col": 5}},
            {"id": "tanker_1", "type": "water_tanker", "capacity": 10000, "available": True, "location": {"row": 3, "col": 6}},
            {"id": "drone_1", "type": "drone", "capacity": 1, "available": True, "location": {"row": rows // 2, "col": 3}},
            {"id": "medical_1", "type": "medical", "capacity": 6, "available": True, "location": {"row": 4, "col": cols - 4}},
        ]
        provenance = {
            "terrain": "synthetic",
            "fuel": "synthetic",
            "weather": "synthetic",
            "wind": "synthetic",
        }

    cfg = SCENARIOS[scenario]
    terrain = TerrainEngine(landscape.elevation, landscape.cell_size)
    terrain.calculate_gradient()
    terrain.calculate_slope()
    fuel = FuelEngine(
        landscape.fuel_type,
        fuel_load=landscape.fuel_load,
        fuel_moisture=landscape.fuel_moisture,
        is_burnable=landscape.is_burnable,
    )
    fire = FireStateManager(
        (rows, cols),
        default_burn_duration=21600.0,
        burnable_mask=landscape.is_burnable,
    )
    temp = float(temperature_c) if temperature_c is not None else float(cfg["temperature"])
    rh = float(humidity_pct) if humidity_pct is not None else float(cfg["humidity"])
    weather = WeatherEngine(
        initial_temperature=temp,
        initial_humidity=rh,
        scenario=str(cfg["weather"]),
        random_seed=seed,
    )
    wind = WindEngine(scenario=str(cfg["wind"]), random_seed=seed)
    if wind_speed_m_s is not None:
        wind.initial_speed = float(wind_speed_m_s)
        wind.speed = float(wind_speed_m_s)
    if wind_direction_deg is not None:
        wind.initial_direction = float(wind_direction_deg) % 360.0
        wind.direction = wind.initial_direction
    propagation = FirePropagationEngine(
        landscape, terrain, fuel, weather, wind, random_seed=seed
    )
    controller = SimulationController(
        landscape,
        fire,
        terrain,
        fuel,
        weather,
        wind,
        propagation,
        evaluation_engine=EvaluationEngine(random_seed=seed),
        decision_engine=DecisionEngine(
            resource_manager=ResourceManager(resources),
            cell_size_m=landscape.cell_size,
        ),
        random_seed=seed,
    )
    controller.set_threat_assets(settlements=settlements, infrastructure=infrastructure)
    return controller, provenance


def _serialize_session_state(controller: SimulationController) -> dict[str, Any]:
    snapshot = controller.get_snapshot()
    prediction = controller.get_ai_prediction()
    decision = controller.get_decision()
    return {
        "scenario": _SESSION["scenario"],
        "provenance": _SESSION["provenance"],
        "snapshot": snapshot,
        "weather": controller.weather.get_weather_snapshot(),
        "wind": controller.wind.get_wind_snapshot(),
        "ai_prediction": prediction,
        "decision_support": decision,
        "approval_log": list(_SESSION["approval_log"]),
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "mode": "prototype_decision_support",
        "version": "2.0",
    }


def _module14_engine(output_dir: str | None = None) -> Module14Engine:
    root = Path(__file__).resolve().parents[1]
    config = Module14Config(project_root=root, output_dir=Path(output_dir) if output_dir else None)
    return Module14Engine(config)


def _module14_result() -> Module14Result:
    global _MODULE14_RESULT
    if _MODULE14_RESULT is None:
        _MODULE14_RESULT = _module14_engine().analyze()
    return _MODULE14_RESULT


@app.get("/api/v14/health")
def module14_health() -> dict[str, Any]:
    return _module14_engine().health()


@app.post("/api/v14/analyze")
def module14_analyze(request: Module14AnalyzeRequest | None = None) -> dict[str, Any]:
    global _MODULE14_RESULT
    try:
        _MODULE14_RESULT = _module14_engine(request.output_dir if request else None).analyze()
        return {"status": "completed", "overview": _MODULE14_RESULT.overview}
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v14/overview")
def module14_overview() -> dict[str, Any]:
    return _module14_result().overview


@app.get("/api/v14/infrastructure")
def module14_infrastructure() -> dict[str, Any]:
    return {"records": _module14_result().infrastructure}


@app.get("/api/v14/impact-forecast")
def module14_impact_forecast() -> dict[str, Any]:
    return {"records": _module14_result().impact_forecast}


@app.get("/api/v14/settlement-risk")
def module14_settlement_risk() -> dict[str, Any]:
    return {"records": _module14_result().settlement_risk}


@app.get("/api/v14/evacuation")
def module14_evacuation() -> dict[str, Any]:
    return {"records": _module14_result().evacuation}


@app.get("/api/v14/resources")
def module14_resources() -> dict[str, Any]:
    return {"records": _module14_result().resources}


@app.get("/api/v14/alerts")
def module14_alerts() -> dict[str, Any]:
    return {"alerts": _module14_result().alerts}


@app.get("/api/v14/decisions")
def module14_decisions() -> dict[str, Any]:
    return _module14_result().decisions


@app.get("/api/v14/exports")
def module14_exports() -> dict[str, Any]:
    root = _module14_engine().config.resolved_output_dir
    return {"directory": str(root), "files": sorted(path.name for path in root.iterdir()) if root.is_dir() else []}


def _firms_pipeline() -> FIRMSIngestionPipeline:
    store = _SESSION.get("firms_store")
    if store is None:
        store = ObservationStore()
        _SESSION["firms_store"] = store
    return FIRMSIngestionPipeline(FIRMSClient(FIRMSConfig.from_env()), store)


@app.get("/api/firms/health")
def firms_health() -> dict[str, Any]:
    config = FIRMSConfig.from_env()
    return {
        "configured": config.configured,
        "enabled": config.enabled,
        "service": "NASA FIRMS Area API",
        "status": "configured_not_checked" if config.configured else ("disabled" if not config.enabled else "not_configured"),
        "default_source": config.default_source,
        "supported_sources": list(FIRMSClient.SOURCES),
        "nilgiris_bounds": NILGIRIS_BOUNDS,
    }


@app.post("/api/firms/ingest")
def firms_ingest(request: FIRMSIngestRequest) -> dict[str, Any]:
    from datetime import date
    import pandas as pd

    try:
        query_date = date.fromisoformat(request.query_date) if request.query_date else None
        source = request.source or FIRMSConfig.from_env().default_source
        result = _firms_pipeline().ingest(
            source, NILGIRIS_BOUNDS, day_range=request.day_range, query_date=query_date
        )
        grid_path = Path(__file__).resolve().parents[1] / "data" / "nilgiris_sample" / "nilgiris_environmental_grid_sample.csv"
        RiskIntelligenceEngine(output_dir=Path(__file__).resolve().parents[1] / "outputs").assess(
            pd.read_csv(grid_path), satellite_observations=_firms_pipeline().store.list_recent()
        )
        result["risk_recalculated"] = True
        return result
    except (ValueError, FIRMSServiceError) as exc:
        status = 503 if isinstance(exc, FIRMSServiceError) else 400
        raise HTTPException(status_code=status, detail=str(exc)) from exc


@app.get("/api/firms/observations")
def firms_observations(limit: int = 500, source: str | None = None, min_frp: float | None = None,
                       since_hours: float | None = None) -> dict[str, Any]:
    try:
        pipeline = _firms_pipeline()
        observations = pipeline.store.list_recent(limit)
        if source:
            observations = [row for row in observations if row.get("source") == source]
        if min_frp is not None:
            observations = [row for row in observations if row.get("frp_mw") is not None and float(row["frp_mw"]) >= min_frp]
        if since_hours is not None:
            if since_hours <= 0:
                raise ValueError("since_hours must be positive")
            cutoff = datetime.now(timezone.utc).timestamp() - since_hours * 3600
            observations = [row for row in observations if _timestamp_value(row.get("observed_at_utc")) >= cutoff]
        return {
            "observations": observations,
            "count": len(observations),
            "classification": "satellite_detection_unconfirmed",
            "disclaimer": "NASA FIRMS hotspots are not confirmed ground-level fire incidents.",
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
def _timestamp_value(value: Any) -> float:
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError, OverflowError):
        return float("-inf")


@app.get("/api/firms/latest")
def firms_latest(limit: int = 100) -> dict[str, Any]:
    if limit < 1 or limit > 1000:
        raise HTTPException(status_code=400, detail="limit must be 1..1000")
    observations = _firms_pipeline().store.list_recent(limit)
    return {"observations": observations, "count": len(observations),
            "classification": "satellite_detection_unconfirmed"}


@app.get("/api/firms/statistics")
def firms_statistics() -> dict[str, Any]:
    observations = _firms_pipeline().store.list_recent(10000)
    frp = [float(row["frp_mw"]) for row in observations if row.get("frp_mw") is not None]
    by_source: dict[str, int] = {}
    for row in observations:
        by_source[str(row.get("source", "unknown"))] = by_source.get(str(row.get("source", "unknown")), 0) + 1
    latest = max((row.get("observed_at_utc") for row in observations if row.get("observed_at_utc")), default=None)
    age = None if latest is None else max(0.0, datetime.now(timezone.utc).timestamp() - _timestamp_value(latest))
    return {"count": len(observations), "by_source": by_source, "mean_frp_mw": sum(frp) / len(frp) if frp else None,
            "max_frp_mw": max(frp) if frp else None, "latest_observation_utc": latest,
            "freshness": {"status": "unknown" if age is None else ("stale" if age > 86400 else "fresh"), "age_seconds": age},
            "classification": "satellite_detection_unconfirmed"}


@app.get("/api/firms/physics-inputs")
def firms_physics_inputs(limit: int = 500) -> dict[str, Any]:
    return {"detections": _firms_pipeline().physics_inputs(limit),
            "interface": "Module 13 satellite inputs; no automatic ignition/confirmation"}


@app.get("/api/firms/sources")
def firms_sources() -> dict[str, Any]:
    return {
        "sources": SUPPORTED_LIVE_SOURCES,
        "windows": list(OBSERVATION_WINDOWS_DAYS.keys()),
    }


@app.get("/api/firms/live")
def firms_live(
    region: str = "Nilgiris",
    window: str = "24h",
    source: str | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    store = _firms_pipeline().store
    service = MultiSatelliteFIRMSService(FIRMSClient(FIRMSConfig.from_env()), store)
    selected = [source] if (source and source in SUPPORTED_LIVE_SOURCES) else None
    return service.fetch_live(
        region_name=region,
        window_label=window,
        sources=selected,
        force_refresh=force_refresh,
    )


@app.post("/api/risk/assess-sample")
def assess_dynamic_risk_sample() -> dict[str, Any]:
    """Assess the validated sample grid; its provenance remains synthetic."""
    import pandas as pd

    grid_path = Path(__file__).resolve().parents[1] / "data" / "nilgiris_sample" / "nilgiris_environmental_grid_sample.csv"
    grid = pd.read_csv(grid_path)
    satellite = _firms_pipeline().store.list_recent()
    assessment = RiskIntelligenceEngine(output_dir=Path(__file__).resolve().parents[1] / "outputs").assess(
        grid, satellite_observations=satellite
    )
    return {"analysis": assessment.analysis, "cells": assessment.cells.to_dict(orient="records"),
            "outputs_directory": "outputs", "relative_risk_status": "experimental"}


@app.get("/api/risk/analysis")
def dynamic_risk_analysis() -> dict[str, Any]:
    path = Path(__file__).resolve().parents[1] / "outputs" / "risk_analysis.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="No Module 12 assessment exists; call POST /api/risk/assess-sample first")
    import json
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/module13/simulate-sample")
def simulate_module13_sample(
    scenario: str = "baseline", duration_seconds: float = 300.0,
    dt_seconds: float = 60.0, random_seed: int = 42,
) -> dict[str, Any]:
    """Run an explicit controlled sample-grid ignition through Module 13."""
    grid_path = Path(__file__).resolve().parents[1] / "data" / "nilgiris_sample" / "nilgiris_environmental_grid_sample.csv"
    try:
        engine = UnifiedSimulationEngine.from_csv(
            grid_path,
            scenario=scenario,
            config=UnifiedSimulationConfig(duration_seconds=duration_seconds, dt_seconds=dt_seconds,
                                           random_seed=random_seed, output_dir=str(Path(__file__).resolve().parents[1] / "outputs" / "module13")),
        )
        summary = engine.run(ignition_requests=[{"cell_id": "NG_05_05"}], output_dir=Path(__file__).resolve().parents[1] / "outputs" / "module13")
        return {"summary": summary, "final_state": engine.state_array_with_nonfuel().tolist(),
                "status": "completed", "disclaimer": "Experimental simulation; not a validated forecast."}
    except (KeyError, ValueError, IndexError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/scenarios")
def list_scenarios() -> dict[str, Any]:
    return {
        "scenarios": SCENARIOS,
        "regions": ["SYNTHETIC_GRID", "NILGIRIS_REFERENCE"],
        "provenance_note": (
            "All bundled scenarios and the Nilgiris reference layout use synthetic terrain/weather "
            "unless external real_verified datasets are explicitly loaded."
        ),
    }


@app.post("/prediction/evaluate")
def evaluate_prediction(request: PredictionRequest) -> dict[str, Any]:
    payload = request.model_dump()
    payload["disclaimer"] = (
        "Synthetic/prototype recommendation; human approval required."
    )
    return payload


@app.post("/simulation/start")
def start_simulation(request: StartSimulationRequest) -> dict[str, Any]:
    controller, provenance = _build_controller(
        scenario=request.scenario,
        region=request.region,
        rows=request.rows,
        cols=request.cols,
        cell_size_m=request.cell_size_m,
        seed=request.seed,
        temperature_c=request.temperature_c,
        humidity_pct=request.humidity_pct,
        wind_speed_m_s=request.wind_speed_m_s,
        wind_direction_deg=request.wind_direction_deg,
    )
    points = request.ignition_points
    if not points:
        if request.scenario == "MULTIPLE_IGNITIONS":
            points = [
                (int(request.rows * 0.35), int(request.cols * 0.35)),
                (int(request.rows * 0.65), int(request.cols * 0.65)),
            ]
        else:
            points = [(request.rows // 2, request.cols // 2)]
    accepted = []
    for r, c in points:
        if 0 <= r < request.rows and 0 <= c < request.cols:
            if controller.fire.ignite(int(r), int(c), current_time=0.0):
                accepted.append({"row": int(r), "col": int(c)})
    if not accepted:
        # Fallback to first burnable cell if center happens to be road/water barrier.
        import numpy as np

        burnable = np.argwhere(controller.landscape.is_burnable)
        if burnable.size:
            r0, c0 = int(burnable[0][0]), int(burnable[0][1])
            controller.fire.ignite(r0, c0, current_time=0.0)
            accepted.append({"row": r0, "col": c0})

    controller._update_intensity_and_perimeter()
    with _SESSION_LOCK:
        _SESSION["controller"] = controller
        _SESSION["scenario"] = request.scenario
        _SESSION["provenance"] = provenance
        _SESSION["approval_log"] = []
        state = _serialize_session_state(controller)
    state["accepted_ignitions"] = accepted
    logger.info("Started simulation scenario=%s region=%s seed=%d", request.scenario, request.region, request.seed)
    return state


@app.post("/simulation/step")
def step_simulation(request: StepSimulationRequest) -> dict[str, Any]:
    with _SESSION_LOCK:
        controller = _SESSION["controller"]
        if controller is None:
            raise HTTPException(
                status_code=409,
                detail="No active simulation session. Call POST /simulation/start first.",
            )
        for _ in range(request.n_steps):
            controller.step(request.dt)
        return _serialize_session_state(controller)


@app.get("/simulation/state")
def get_simulation_state() -> dict[str, Any]:
    with _SESSION_LOCK:
        controller = _SESSION["controller"]
        if controller is None:
            raise HTTPException(
                status_code=409,
                detail="No active simulation session. Call POST /simulation/start first.",
            )
        return _serialize_session_state(controller)


@app.post("/simulation/reset")
def reset_simulation() -> dict[str, Any]:
    with _SESSION_LOCK:
        controller = _SESSION["controller"]
        if controller is None:
            raise HTTPException(
                status_code=409,
                detail="No active simulation session. Call POST /simulation/start first.",
            )
        controller.reset()
        _SESSION["approval_log"] = []
        return _serialize_session_state(controller)


@app.post("/simulation/run-scenario")
def run_scenario(request: RunScenarioRequest) -> dict[str, Any]:
    controller, provenance = _build_controller(
        scenario=request.scenario,
        rows=request.rows,
        cols=request.cols,
        seed=request.seed,
    )
    runner = ScenarioRunner(controller)
    result = runner.run(
        request.scenario,
        duration_seconds=request.duration_seconds,
        dt=request.dt,
    )
    # Strip raw numpy arrays from snapshots for clean JSON response.
    return {
        "scenario": result["scenario"],
        "data_status": result["data_status"],
        "provenance": provenance,
        "accepted_ignitions": result["accepted_ignitions"],
        "initial_conditions": result["initial_conditions"],
        "final_snapshot": result["final_snapshot"],
        "risk_timeline": result["risk_timeline"],
        "final_ai_assessment": result["final_ai_assessment"],
        "final_decision_support": result["final_decision_support"],
        "performance": result["performance"],
        "validation_status": result["validation_status"],
    }


@app.post("/decision/approve")
def approve_decision(request: ApprovalRequest) -> dict[str, Any]:
    with _SESSION_LOCK:
        entry = {
            "approved_by": request.approved_by,
            "status": request.status,
            "notes": request.notes,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "scenario": _SESSION.get("scenario"),
        }
        _SESSION["approval_log"].append(entry)
    logger.info("Decision %s by %s", request.status, request.approved_by)
    return {
        "recorded": True,
        "entry": entry,
        "disclaimer": "Audit log is in-memory prototype storage only.",
    }


@app.post("/ai/benchmark")
def benchmark_ai_models(request: BenchmarkRequest) -> dict[str, Any]:
    result = run_model_benchmark(
        n_train_incidents=request.n_train_incidents,
        n_test_incidents=request.n_test_incidents,
        grid_shape=(request.grid_size, request.grid_size),
        steps=request.steps,
    )
    result.pop("_fitted_classifier", None)
    return result


@app.post("/api/mission01/evaluate")
def evaluate_mission01(steps: int = 8, seeds: str = "42,101") -> dict[str, Any]:
    from mission01 import evaluate_strategies

    parsed_seeds = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    if not parsed_seeds:
        raise HTTPException(status_code=422, detail="At least one integer seed is required")
    return evaluate_strategies(
        data_dir=str(Path(__file__).resolve().parents[1] / "output"),
        seeds=parsed_seeds,
        steps=max(2, min(24, int(steps))),
    )


def _integrated_orchestrator() -> FirelineOrchestrator:
    orchestrator = _SESSION.get("orchestrator")
    if orchestrator is None:
        raise HTTPException(
            status_code=409,
            detail="No integrated scenario. Call POST /api/integrated/start first.",
        )
    return orchestrator


@app.post("/api/integrated/start")
def start_integrated(request: IntegratedStartRequest) -> dict[str, Any]:
    orchestrator = FirelineOrchestrator(
        "output",
        scenario_id=request.scenario_id,
        random_seed=request.seed,
    )
    try:
        orchestrator.initialize_simulation(request.ignition_points)
        orchestrator.run_cycle()
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    with _SESSION_LOCK:
        _SESSION["orchestrator"] = orchestrator
    return orchestrator.get_integrated_state()


@app.get("/api/integrated/state")
def integrated_state() -> dict[str, Any]:
    with _SESSION_LOCK:
        return _integrated_orchestrator().get_integrated_state()


@app.get("/api/integrated/map")
def integrated_map() -> dict[str, Any]:
    state = integrated_state()
    return {
        "crs": state["environment"]["grid"]["crs"],
        "bounds": state["environment"]["grid"]["bounds"],
        "environment": state["environment"],
        "fire_state": state["fire_state"],
        "prediction": state["prediction"],
        "coordination": state["coordination"],
    }


@app.get("/api/integrated/prediction")
def integrated_prediction() -> dict[str, Any]:
    state = integrated_state()
    return state["prediction"] or {"status": "not_generated"}


@app.get("/api/integrated/coordination")
def integrated_coordination() -> dict[str, Any]:
    return integrated_state()["coordination"]


@app.get("/api/integrated/resources")
def integrated_resources() -> dict[str, Any]:
    return integrated_state()["resources"]


@app.post("/api/simulation/advance")
def advance_integrated(request: IntegratedAdvanceRequest) -> dict[str, Any]:
    orchestrator = _integrated_orchestrator()
    orchestrator.advance_simulation(request.steps, request.dt)
    orchestrator.run_cycle()
    return orchestrator.get_integrated_state()


@app.post("/api/commander/missions/{mission_id}/approve")
def approve_integrated_mission(mission_id: str, request: MissionActionRequest) -> dict[str, Any]:
    orchestrator = _integrated_orchestrator()
    try:
        result = orchestrator.approve_mission(mission_id, request.operator_note)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"action": result, "state": orchestrator.get_integrated_state()}


@app.post("/api/commander/missions/{mission_id}/reject")
def reject_integrated_mission(mission_id: str, request: MissionActionRequest) -> dict[str, Any]:
    orchestrator = _integrated_orchestrator()
    try:
        result = orchestrator.reject_mission(mission_id, request.operator_note or "Rejected by commander")
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"action": result, "state": orchestrator.get_integrated_state()}


@app.post("/api/simulation/intervention")
def apply_integrated_intervention(request: IntegratedInterventionRequest) -> dict[str, Any]:
    orchestrator = _integrated_orchestrator()
    try:
        intervention = SuppressionIntervention(**request.model_dump())
        result = orchestrator.apply_suppression_intervention(intervention)
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return {"intervention": result, "state": orchestrator.get_integrated_state()}


@app.post("/api/commander/manual-override")
def integrated_manual_override(request: MissionActionRequest) -> dict[str, Any]:
    orchestrator = _integrated_orchestrator()
    if orchestrator.coordination_simulator is None:
        raise HTTPException(status_code=409, detail="No coordination recommendations available")
    # Manual overrides still use Member 4's public safety-checked method.
    pending = orchestrator.coordination_simulator.get_snapshot().get("pending_decisions", [])
    if not pending:
        raise HTTPException(status_code=409, detail="No pending mission exists to override")
    decision = pending[0]
    agent_id = decision.get("selected_agent_id")
    fire_id = decision.get("fire_id")
    if not agent_id or not fire_id:
        raise HTTPException(status_code=409, detail="Pending mission has no assignable agent or fire")
    ok, message = orchestrator.coordination_simulator.manual_assign(
        agent_id=agent_id,
        fire_id=fire_id,
        operator_note=request.operator_note,
    )
    orchestrator.commander_history.append({
        "mission_id": decision.get("decision_id"),
        "status": "manual_override" if ok else "manual_override_failed",
        "message": message,
    })
    return {"recorded": ok, "message": message, "state": orchestrator.get_integrated_state()}


@app.get("/api/synthetic-firms/stats")
def synthetic_firms_stats() -> dict[str, Any]:
    from synthetic_firms import PROVENANCE_LABEL, SyntheticDatasetValidator

    report = SyntheticDatasetValidator().validate_all()
    return {
        "data_provenance": PROVENANCE_LABEL,
        "valid": report["valid"],
        "errors": report["errors"],
        "scenario_stats": report["scenario_stats"],
    }


@app.post("/api/synthetic-firms/checkpoint")
def synthetic_firms_checkpoint(
    scenario_id: str = "CAL01",
    checkpoint_step: int = 6,
    evaluate: bool = True,
) -> dict[str, Any]:
    from synthetic_firms import (
        PROVENANCE_LABEL,
        BlackoutIntelligencePipeline,
        BlindEvaluationManager,
        SCENARIO_SPECS,
    )

    if scenario_id not in SCENARIO_SPECS:
        raise HTTPException(status_code=400, detail=f"Unknown synthetic scenario: {scenario_id}")
    pipeline = BlackoutIntelligencePipeline()
    out = pipeline.run_checkpoint(scenario_id, checkpoint_step)
    eval_report = BlindEvaluationManager().evaluate_checkpoint(out) if evaluate else None
    return {
        "data_provenance": PROVENANCE_LABEL,
        "scenario_id": out["scenario_id"],
        "checkpoint_step": out["checkpoint_step"],
        "available_packet_count": out["available_packet_count"],
        "reliability_by_source": out["reliability_by_source"],
        "mean_uncertainty": float(out["uncertainty_grid"].mean()),
        "max_reconstructed_prob": float(out["reconstructed_prob_grid"].max()),
        "max_forecast_30m_prob": float(out["forecast_30m_prob"].max()),
        "max_forecast_60m_prob": float(out["forecast_60m_prob"].max()),
        "containment_recommendations": out["containment_recommendations"],
        "evaluation": eval_report,
    }


@app.get("/api/incidents")
def list_emergency_incidents() -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    mgr = get_emergency_response_manager()
    return {"incidents": mgr.list_incidents(), "audit_count": len(mgr.get_audit_log())}


@app.get("/api/incidents/{incident_id}")
def get_emergency_incident(incident_id: str) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().get_incident(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/incidents/detect")
def detect_emergency_incident(
    latitude: float,
    longitude: float,
    detection_source: str = "RECONSTRUCTED_FIRE_STATE",
    observation_confidence: float = 0.78,
    fire_probability: float = 0.75,
    estimated_affected_area_ha: float = 6.0,
    estimated_perimeter_m: float = 1100.0,
    fire_intensity: float = 65.0,
    is_synthetic: bool = True,
    human_confirmed: bool = False,
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().register_detection(
            latitude=latitude,
            longitude=longitude,
            detection_source=detection_source,
            observation_confidence=observation_confidence,
            fire_probability=fire_probability,
            estimated_affected_area_ha=estimated_affected_area_ha,
            estimated_perimeter_m=estimated_perimeter_m,
            fire_intensity=fire_intensity,
            is_synthetic=is_synthetic,
            human_confirmed=human_confirmed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
@app.post("/api/incidents/{incident_id}/verify")
def verify_emergency_incident(
    incident_id: str,
    operator_id: str = "commander_01",
    verified: bool = True,
    notes: str = "",
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().verify_incident(
            incident_id, operator_id=operator_id, verified=verified, notes=notes
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
@app.post("/api/incidents/{incident_id}/response-plan")
def generate_emergency_response_plan(
    incident_id: str,
    terrain_accessibility: str = "moderate",
    preferred_vehicle_id: str | None = None,
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().build_response_plan(
            incident_id,
            terrain_accessibility=terrain_accessibility,
            preferred_vehicle_id=preferred_vehicle_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
@app.get("/api/vehicles")
def list_emergency_vehicles() -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    return {"vehicles": get_emergency_response_manager().list_vehicles()}


@app.get("/api/vehicles/{vehicle_id}")
def get_emergency_vehicle(vehicle_id: str) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().get_vehicle(vehicle_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/dispatch/recommend")
def recommend_emergency_dispatch(
    incident_id: str,
    terrain_accessibility: str = "moderate",
    preferred_vehicle_id: str | None = None,
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().recommend_dispatch(
            incident_id,
            terrain_accessibility=terrain_accessibility,
            preferred_vehicle_id=preferred_vehicle_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/dispatch/{dispatch_id}/approve")
def approve_emergency_dispatch(
    dispatch_id: str,
    operator_id: str = "commander_01",
    notes: str = "",
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().approve_dispatch(
            dispatch_id, operator_id=operator_id, notes=notes
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/dispatch/{dispatch_id}/reject")
def reject_emergency_dispatch(
    dispatch_id: str,
    operator_id: str = "commander_01",
    reason: str = "",
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().reject_dispatch(
            dispatch_id, operator_id=operator_id, reason=reason
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/dispatch/{dispatch_id}/cancel")
def cancel_emergency_dispatch(
    dispatch_id: str,
    operator_id: str = "commander_01",
    reason: str = "",
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().cancel_dispatch(
            dispatch_id, operator_id=operator_id, reason=reason
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/dispatch/{dispatch_id}/execute")
def execute_emergency_dispatch(
    dispatch_id: str,
    operator_id: str = "commander_01",
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().execute_dispatch(dispatch_id, operator_id=operator_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/dispatch/{dispatch_id}/advance")
def advance_emergency_dispatch(dispatch_id: str, step_fraction: float = 0.5) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().advance_dispatch(dispatch_id, step_fraction=step_fraction)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/dispatch/{dispatch_id}/status")
def get_emergency_dispatch_status(dispatch_id: str) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        return get_emergency_response_manager().get_dispatch(dispatch_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/resources/availability")
def get_emergency_resources_availability() -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    return get_emergency_response_manager().get_resources_availability()


@app.get("/api/resources/water-sources")
def get_emergency_water_sources() -> dict[str, Any]:
    from emergency_response import NILGIRIS_WATER_SOURCES

    return {"water_sources": NILGIRIS_WATER_SOURCES}


@app.get("/api/routes/{dispatch_id}")
def get_emergency_dispatch_route(dispatch_id: str) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager

    try:
        dsp = get_emergency_response_manager().get_dispatch(dispatch_id)
        return {"dispatch_id": dispatch_id, "routes": dsp.get("routes"), "destination": dsp.get("destination")}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/global/viewport")
def get_global_viewport(
    west: float = -180.0,
    south: float = -90.0,
    east: float = 180.0,
    north: float = 90.0,
    center_lat: float | None = None,
    center_lon: float | None = None,
    radius_km: float | None = None,
    limit: int = 2000,
) -> dict[str, Any]:
    from firms.client import FIRMSClient
    from firms.config import FIRMSConfig
    from firms.global_monitoring import GlobalMonitoringService
    from firms.storage import ObservationStore

    store = ObservationStore(Path(__file__).resolve().parents[1] / "data" / "firms_observations.sqlite3")
    try:
        svc = GlobalMonitoringService(FIRMSClient(FIRMSConfig.from_env()), store)
        return svc.query_viewport(
            bounds={"west": west, "south": south, "east": east, "north": north},
            center_lat=center_lat,
            center_lon=center_lon,
            radius_km=radius_km,
            limit=limit,
        )
    finally:
        store.close()


@app.post("/api/global/ingest")
def ingest_global_firms(day_range: int = 1, continents: str | None = None) -> dict[str, Any]:
    from firms.client import FIRMSClient
    from firms.config import FIRMSConfig
    from firms.global_monitoring import GlobalMonitoringService
    from firms.storage import ObservationStore

    store = ObservationStore(Path(__file__).resolve().parents[1] / "data" / "firms_observations.sqlite3")
    try:
        svc = GlobalMonitoringService(FIRMSClient(FIRMSConfig.from_env()), store)
        cont_list = [c.strip() for c in continents.split(",") if c.strip()] if continents else None
        return svc.fetch_global(continents=cont_list, day_range=day_range)
    finally:
        store.close()


@app.get("/api/monitoring-areas")
def list_monitoring_areas() -> dict[str, Any]:
    from firms.global_monitoring import MonitoringAreaStore

    ma = MonitoringAreaStore(Path(__file__).resolve().parents[1] / "data" / "firms_observations.sqlite3")
    try:
        return {"areas": ma.list_areas()}
    finally:
        ma.close()


@app.post("/api/monitoring-areas")
def create_monitoring_area(
    name: str,
    west: float,
    south: float,
    east: float,
    north: float,
    radius_km: float | None = None,
    min_confidence: float = 0.0,
    min_frp: float = 0.0,
    alert_threshold_count: int = 1,
) -> dict[str, Any]:
    from firms.geography import validate_bounds
    from firms.global_monitoring import MonitoringAreaStore

    try:
        validate_bounds({"west": west, "south": south, "east": east, "north": north})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ma = MonitoringAreaStore(Path(__file__).resolve().parents[1] / "data" / "firms_observations.sqlite3")
    try:
        area = ma.create_area(
            name=name,
            bounds={"west": west, "south": south, "east": east, "north": north},
            radius_km=radius_km,
            min_confidence=min_confidence,
            min_frp=min_frp,
            alert_threshold_count=alert_threshold_count,
        )
        return {"area": area}
    finally:
        ma.close()


@app.delete("/api/monitoring-areas/{area_id}")
def delete_monitoring_area(area_id: str) -> dict[str, Any]:
    from firms.global_monitoring import MonitoringAreaStore

    ma = MonitoringAreaStore(Path(__file__).resolve().parents[1] / "data" / "firms_observations.sqlite3")
    try:
        deleted = ma.delete_area(area_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Unknown monitoring area: {area_id}")
        return {"deleted": True, "area_id": area_id}
    finally:
        ma.close()


@app.get("/api/alerts")
def list_monitoring_alerts(unacknowledged_only: bool = False) -> dict[str, Any]:
    from firms.global_monitoring import MonitoringAreaStore

    ma = MonitoringAreaStore(Path(__file__).resolve().parents[1] / "data" / "firms_observations.sqlite3")
    try:
        return {"alerts": ma.list_alerts(unacknowledged_only=unacknowledged_only)}
    finally:
        ma.close()


@app.post("/api/alerts/{alert_id}/acknowledge")
def acknowledge_monitoring_alert(alert_id: str, operator_id: str = "commander_01") -> dict[str, Any]:
    from firms.global_monitoring import MonitoringAreaStore

    ma = MonitoringAreaStore(Path(__file__).resolve().parents[1] / "data" / "firms_observations.sqlite3")
    try:
        return {"alert": ma.acknowledge_alert(alert_id, operator_id=operator_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        ma.close()


@app.get("/api/resources/discover")
def discover_global_resources(latitude: float, longitude: float, radius_km: float = 150.0) -> dict[str, Any]:
    from emergency_response import discover_nearby_resources, get_emergency_response_manager

    vehicles = get_emergency_response_manager().list_vehicles()
    return discover_nearby_resources(latitude, longitude, radius_km=radius_km, vehicles=vehicles)


@app.get("/api/v15/status")
def module15_status() -> dict[str, Any]:
    from module15 import DataProvenance, get_module15_engine

    eng = get_module15_engine()
    return {
        "module": "Module 15 — Emergency Response Optimization",
        "registered_incidents": len(eng.manager.list_incidents()),
        "available_provenance_tags": [p.value for p in DataProvenance],
        "dispatch_requires_human_approval": True,
    }


@app.post("/api/v15/assess")
def module15_assess(incident_id: str) -> dict[str, Any]:
    from module15 import get_module15_engine

    try:
        return get_module15_engine().assess_emergency_intelligence(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v15/evacuation")
def module15_evacuation(incident_id: str) -> dict[str, Any]:
    from module15 import get_module15_engine

    try:
        return get_module15_engine().plan_evacuation_corridors(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v15/optimize-scenarios")
def module15_optimize_scenarios(incident_ids: str | None = None, limited_water_factor: float = 0.45) -> dict[str, Any]:
    from module15 import get_module15_engine

    ids = [i.strip() for i in incident_ids.split(",") if i.strip()] if incident_ids else None
    try:
        return get_module15_engine().optimize_multi_scenario(ids, limited_water_factor=limited_water_factor)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v16/status")
def module16_status() -> dict[str, Any]:
    from module16 import DataProvenance, RiskClass

    return {
        "module": "Module 16 — Predictive Risk Intelligence",
        "risk_classes": [rc.value for rc in RiskClass],
        "provenance_tags": [p.value for p in DataProvenance],
        "horizons_supported": ["24h", "48h", "72h"],
    }


@app.post("/api/v16/risk-assessment")
def module16_risk_assessment(
    temp_offset_c: float = 0.0,
    humidity_offset_pct: float = 0.0,
    wind_multiplier: float = 1.0,
) -> dict[str, Any]:
    from module16 import get_module16_engine

    res = get_module16_engine().assess_risk(
        temp_offset_c=temp_offset_c,
        humidity_offset_pct=humidity_offset_pct,
        wind_multiplier=wind_multiplier,
    )
    return {k: v for k, v in res.items() if k not in {"susceptibility_grid", "uncertainty_grid", "risk_class_grid"}}


@app.post("/api/v16/forecast")
def module16_forecast(
    temp_offset_c: float = 0.0,
    humidity_offset_pct: float = 0.0,
    wind_multiplier: float = 1.0,
) -> dict[str, Any]:
    from module16 import get_module16_engine

    fc = get_module16_engine().forecast_horizons(
        temp_offset_c=temp_offset_c,
        humidity_offset_pct=humidity_offset_pct,
        wind_multiplier=wind_multiplier,
    )
    horizons_summary = {
        h: {k: v for k, v in info.items() if k not in {"risk_grid", "uncertainty_grid"}}
        for h, info in fc["horizons"].items()
    }
    return {
        "horizons": horizons_summary,
        "data_provenance": fc["data_provenance"],
        "limitations": fc["limitations"],
    }


@app.post("/api/v16/validate")
def module16_validate(seed: int = 42) -> dict[str, Any]:
    from module16 import get_module16_engine

    return get_module16_engine().run_backtest_validation(seed=seed)


@app.get("/api/v17/status")
def module17_status() -> dict[str, Any]:
    from module17 import get_module17_coordinator

    coord = get_module17_coordinator()
    return {
        "module": "Module 17 — Multi-Agent Disaster Intelligence",
        "agents": [
            {"agent_id": a.agent_id, "agent_name": a.agent_name, "dependencies": a.dependencies}
            for a in coord.agents
        ],
        "requires_human_approval": True,
    }


@app.post("/api/v17/run")
async def module17_run(
    scenario_id: str = "CAL01",
    checkpoint_step: int = 6,
    temp_offset_c: float = 0.0,
    wind_multiplier: float = 1.0,
) -> dict[str, Any]:
    from emergency_response import get_emergency_response_manager
    from module17 import get_module17_coordinator

    coord = get_module17_coordinator()
    state = await coord.run_async(
        {
            "scenario_id": scenario_id,
            "checkpoint_step": checkpoint_step,
            "temp_offset_c": temp_offset_c,
            "wind_multiplier": wind_multiplier,
            "emergency_manager": get_emergency_response_manager(),
        }
    )
    return {
        "run_id": state.run_id,
        "scenario_id": state.scenario_id,
        "checkpoint_step": state.checkpoint_step,
        "requires_human_approval": state.requires_human_approval,
        "real_dispatch_authorized": state.real_dispatch_authorized,
        "total_duration_ms": state.total_duration_ms,
        "consensus": state.consensus,
        "contradictions": [c.__dict__ for c in state.contradictions],
        "communications": state.communications,
        "audit_trail": state.audit_trail,
        "agent_outputs": {
            k: {
                "agent_name": v.agent_name,
                "status": v.status.value,
                "wave": v.wave,
                "confidence": v.confidence,
                "uncertainty": v.uncertainty,
                "provenance": v.provenance,
                "duration_ms": v.duration_ms,
                "findings": v.findings,
                "warnings": v.warnings,
            }
            for k, v in state.agent_outputs.items()
        },
    }


@app.get("/api/v18/metadata")
def module18_metadata() -> dict[str, Any]:
    from module18 import get_module18_twin

    t = get_module18_twin().get_terrain(stride=2, exaggeration=2.0)
    return {
        "module": "Module 18 — 3D Digital Twin & Advanced Terrain Simulation",
        "crs": t["crs"],
        "min_elevation_m": t["min_elevation_m"],
        "max_elevation_m": t["max_elevation_m"],
        "mean_slope_deg": t["mean_slope_deg"],
        "provenance": t["provenance"],
    }


@app.get("/api/v18/terrain")
def module18_terrain(stride: int = 2, exaggeration: float = 2.0) -> dict[str, Any]:
    from module18 import get_module18_twin

    t = get_module18_twin().get_terrain(stride=stride, exaggeration=exaggeration)
    return {
        "crs": t["crs"],
        "stride": t["stride"],
        "exaggeration": t["exaggeration"],
        "shape": t["shape"],
        "min_elevation_m": t["min_elevation_m"],
        "max_elevation_m": t["max_elevation_m"],
        "elevation_m": t["elevation_m"].tolist(),
        "hillshade": t["hillshade"].tolist(),
        "provenance": t["provenance"],
    }


@app.get("/api/v18/elevation")
def module18_elevation(row: int, col: int) -> dict[str, Any]:
    from module18 import query_elevation_cell

    try:
        return query_elevation_cell(row, col)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
@app.get("/api/v18/layers/vegetation")
def module18_vegetation(stride: int = 2) -> dict[str, Any]:
    from module18 import get_module18_twin

    v = get_module18_twin().get_vegetation_layer(stride=stride)
    return {
        "shape": list(v["veg_code"].shape),
        "mean_fuel_load_kg_m2": float(v["fuel_load_kg_m2"].mean()),
        "mean_fuel_moisture": float(v["fuel_moisture"].mean()),
        "provenance": v["provenance"],
    }


@app.get("/api/v18/layers/weather")
def module18_weather(stride: int = 2) -> dict[str, Any]:
    from module18 import get_module18_twin

    w = get_module18_twin().get_weather_layer(stride=stride)
    return {
        "mean_temperature_c": w["mean_temperature_c"],
        "mean_humidity_pct": w["mean_humidity_pct"],
        "mean_wind_speed_m_s": w["mean_wind_speed_m_s"],
        "provenance": w["provenance"],
    }


@app.get("/api/v18/layers/infrastructure")
def module18_infrastructure() -> dict[str, Any]:
    from module18 import get_module18_twin

    return get_module18_twin().get_infrastructure_layer()


@app.post("/api/v18/simulate-timeline")
def module18_simulate_timeline(steps: int = 6, exaggeration: float = 2.0) -> dict[str, Any]:
    from module18 import get_module18_twin

    return get_module18_twin().simulate_fire_timeline(steps=steps, exaggeration=exaggeration)


@app.get("/api/v19/sources")
def module19_sources() -> dict[str, Any]:
    from module19 import get_satellite_provider_statuses

    return {"providers": get_satellite_provider_statuses()}


@app.get("/api/v19/history")
def module19_history(
    format: str = "json",
    start_utc: str | None = None,
    end_utc: str | None = None,
    limit: int = 1000,
) -> dict[str, Any]:
    from module19 import get_module19_engine

    eng = get_module19_engine()
    res = eng.query_history(start_utc=start_utc, end_utc=end_utc, limit=limit)
    if format == "geojson":
        return {"format": "geojson", "geojson": eng.export_geojson(res["observations"]), "count": res["count"]}
    if format == "csv":
        return {"format": "csv", "csv": eng.export_csv(res["observations"]), "count": res["count"]}
    return res


@app.post("/api/v19/burned-area/analyze")
def module19_burned_area_analyze(pixel_resolution_m: float = 100.0) -> dict[str, Any]:
    from module19 import analyze_burned_area_and_vegetation_change, make_demo_spectral_pair

    pair = make_demo_spectral_pair()
    out = analyze_burned_area_and_vegetation_change(**pair, pixel_resolution_m=pixel_resolution_m)
    return {k: v for k, v in out.items() if k not in {"dnbr_grid", "dndvi_grid"}}


@app.post("/api/v19/fusion")
def module19_fusion() -> dict[str, Any]:
    from module19 import get_module19_engine

    eng = get_module19_engine()
    hist = eng.query_history(limit=1000)
    return eng.fuse_observations(hist["observations"])


@app.get("/api/v20/population")
def module20_population() -> dict[str, Any]:
    from module20 import get_module20_engine

    pop = get_module20_engine().get_population_grid()
    return {k: v for k, v in pop.items() if k != "population_density_proxy_grid"}


@app.get("/api/v20/infrastructure")
def module20_infrastructure() -> dict[str, Any]:
    from module20 import CRITICAL_INFRASTRUCTURE_CATALOG

    return {"facilities": CRITICAL_INFRASTRUCTURE_CATALOG, "count": len(CRITICAL_INFRASTRUCTURE_CATALOG)}


@app.post("/api/v20/exposure")
def module20_exposure(
    incident_id: str | None = None,
    exposure_radius_km: float = 12.0,
    time_horizon_min: int = 60,
) -> dict[str, Any]:
    from module20 import get_module20_engine

    try:
        return get_module20_engine().analyze_fire_exposure(
            incident_id, exposure_radius_km=exposure_radius_km, time_horizon_min=time_horizon_min
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
@app.post("/api/v20/vulnerability")
def module20_vulnerability(incident_id: str | None = None) -> dict[str, Any]:
    from module20 import get_module20_engine

    try:
        return get_module20_engine().assess_vulnerability(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
@app.post("/api/v20/protection-summary")
def module20_protection_summary(incident_id: str | None = None) -> dict[str, Any]:
    from module20 import get_module20_engine

    try:
        return get_module20_engine().get_protection_summary(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.get("/api/v21/status")
def module21_status() -> dict[str, Any]:
    from module21 import get_module21_lab

    lab = get_module21_lab()
    return {
        "module": "Module 21 — Autonomous Scenario Laboratory & Strategic Simulation",
        "max_workers": lab.max_workers,
        "history_count": len(lab.list_history()),
    }


@app.post("/api/v21/scenarios/run")
def module21_run_scenario(
    name: str = "API Scenario",
    row: int = 30,
    col: int = 30,
    wind_speed_m_s: float = 5.5,
    temperature_c: float = 31.0,
    humidity_pct: float = 35.0,
    steps: int = 4,
    seed: int = 42,
    strategy: str = "baseline",
) -> dict[str, Any]:
    from module21 import ScenarioConfig, get_module21_lab

    cfg = ScenarioConfig(
        name=name,
        ignition_points=[(row, col)],
        wind_speed_m_s=wind_speed_m_s,
        temperature_c=temperature_c,
        humidity_pct=humidity_pct,
        steps=steps,
        seed=seed,
        strategy=strategy,
    )
    return get_module21_lab().run_single_scenario(cfg)


@app.post("/api/v21/monte-carlo")
def module21_monte_carlo(n_runs: int = 8, base_seed: int = 100, steps: int = 4) -> dict[str, Any]:
    from module21 import get_module21_lab

    return get_module21_lab().run_monte_carlo(n_runs=n_runs, base_seed=base_seed, steps=steps)


@app.post("/api/v21/sensitivity")
def module21_sensitivity(steps: int = 4, seed: int = 42) -> dict[str, Any]:
    from module21 import get_module21_lab

    return get_module21_lab().run_sensitivity_analysis(steps=steps, seed=seed)


@app.post("/api/v21/pareto")
def module21_pareto(steps: int = 5, seed: int = 42) -> dict[str, Any]:
    from module21 import get_module21_lab

    return get_module21_lab().compare_strategies_pareto(steps=steps, seed=seed)


@app.get("/api/v21/history")
def module21_history(limit: int = 50) -> dict[str, Any]:
    from module21 import get_module21_lab

    return {"history": get_module21_lab().list_history(limit=limit)}


@app.get("/api/v21/experiments/{exp_id}")
def module21_get_experiment(exp_id: str) -> dict[str, Any]:
    from module21 import get_module21_lab

    try:
        return get_module21_lab().get_experiment(exp_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v21/experiments/{exp_id}/cancel")
def module21_cancel_experiment(exp_id: str) -> dict[str, Any]:
    from module21 import get_module21_lab

    try:
        return get_module21_lab().cancel_experiment(exp_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v21/experiments/{exp_id}/report")
def module21_export_report(exp_id: str) -> dict[str, Any]:
    from module21 import get_module21_lab

    try:
        return {"experiment_id": exp_id, "markdown": get_module21_lab().export_report_markdown(exp_id)}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v22/registry")
def module22_registry() -> dict[str, Any]:
    from module22 import list_registered_models

    models = list_registered_models()
    return {"models": models, "count": len(models)}


@app.get("/api/v22/registry/{model_id}")
def module22_registry_detail(model_id: str) -> dict[str, Any]:
    from module22 import get_registered_model

    try:
        return get_registered_model(model_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v22/evaluate")
def module22_evaluate(seed: int = 42) -> dict[str, Any]:
    from module22 import get_module22_engine

    return get_module22_engine().evaluate_probabilistic_model(seed=seed)


@app.post("/api/v22/explain")
def module22_explain(seed: int = 42, row: int = 30, col: int = 30) -> dict[str, Any]:
    from module22 import get_module22_engine

    return get_module22_engine().explain_model(seed=seed, row=row, col=col)


@app.post("/api/v22/drift")
def module22_drift(
    temp_offset_c: float = 0.0,
    humidity_offset_pct: float = 0.0,
    wind_multiplier: float = 1.0,
) -> dict[str, Any]:
    from module22 import get_module22_engine

    return get_module22_engine().detect_feature_drift(
        temp_offset_c=temp_offset_c,
        humidity_offset_pct=humidity_offset_pct,
        wind_multiplier=wind_multiplier,
    )


@app.get("/api/v22/report")
def module22_report(seed: int = 42) -> dict[str, Any]:
    from module22 import get_module22_engine

    return get_module22_engine().generate_scientific_report(seed=seed)


@app.get("/api/v22/history")
def module22_history() -> dict[str, Any]:
    from module22 import get_module22_engine

    return {"history": get_module22_engine().list_history()}


def _extract_bearer(authorization: Optional[str]) -> str | None:
    if not authorization:
        return None
    parts = authorization.split(" ", 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=8, max_length=128)
    role: str


@app.get("/api/v23/health")
def module23_health() -> dict[str, Any]:
    from module23 import get_api_metrics, get_system_health

    return get_system_health(metrics=get_api_metrics())


@app.get("/api/v23/ready")
def module23_ready() -> dict[str, Any]:
    from module23 import get_api_metrics, get_system_health

    h = get_system_health(metrics=get_api_metrics())
    return {"ready": h["application_status"] == "HEALTHY", "health": h}


@app.post("/api/v23/auth/login")
def module23_login(req: LoginRequest, x_correlation_id: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from module23 import get_security_manager

    try:
        return get_security_manager().authenticate(req.username, req.password, correlation_id=x_correlation_id or "")
    except PermissionError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.post("/api/v23/auth/logout")
def module23_logout(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from module23 import get_security_manager

    tok = _extract_bearer(authorization)
    ok = get_security_manager().logout(tok or "")
    return {"logged_out": ok}


@app.get("/api/v23/users")
def module23_list_users(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from module23 import get_security_manager

    sec = get_security_manager()
    try:
        sec.authorize(_extract_bearer(authorization), "user_manage", resource="users")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"users": sec.list_users()}


@app.post("/api/v23/users")
def module23_create_user(req: CreateUserRequest, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from module23 import get_security_manager

    sec = get_security_manager()
    try:
        sess = sec.authorize(_extract_bearer(authorization), "user_manage", resource="users")
        return {"user": sec.create_user(req.username, req.password, req.role, actor=sess["username"])}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

@app.post("/api/v23/users/{username}/role")
def module23_assign_role(username: str, role: str, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from module23 import get_security_manager

    sec = get_security_manager()
    try:
        sess = sec.authorize(_extract_bearer(authorization), "user_manage", resource=username)
        return {"user": sec.assign_role(username, role, actor=sess["username"])}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v23/audit")
def module23_audit(
    action_filter: Optional[str] = None,
    result_filter: Optional[str] = None,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from module23 import get_security_manager

    sec = get_security_manager()
    try:
        sec.authorize(_extract_bearer(authorization), "audit_read", resource="audit_log")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {
        "events": sec.query_audit_logs(action_filter=action_filter, result_filter=result_filter),
        "stats": sec.summary_stats(),
    }


@app.get("/api/v23/backups")
def module23_list_backups(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from module23 import get_backup_manager, get_security_manager

    try:
        get_security_manager().authorize(_extract_bearer(authorization), "backup_manage", resource="backups")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"backups": get_backup_manager().list_backups()}


@app.post("/api/v23/backups/create")
def module23_create_backup(authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from module23 import get_backup_manager, get_security_manager

    try:
        sess = get_security_manager().authorize(_extract_bearer(authorization), "backup_manage", resource="backups")
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    return {"backup": get_backup_manager().create_backup(actor=sess["username"])}


@app.post("/api/v23/backups/{backup_id}/verify")
def module23_verify_backup(backup_id: str, authorization: Optional[str] = Header(default=None)) -> dict[str, Any]:
    from module23 import get_backup_manager, get_security_manager

    try:
        get_security_manager().authorize(_extract_bearer(authorization), "backup_manage", resource=backup_id)
        return get_backup_manager().verify_backup(backup_id)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v23/backups/{backup_id}/restore")
def module23_restore_backup(
    backup_id: str,
    confirm: bool = False,
    authorization: Optional[str] = Header(default=None),
) -> dict[str, Any]:
    from module23 import get_backup_manager, get_security_manager

    try:
        get_security_manager().authorize(_extract_bearer(authorization), "backup_manage", resource=backup_id)
        return get_backup_manager().restore_backup(backup_id, confirm=confirm)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v24/overview")
def module24_overview() -> dict[str, Any]:
    from module24 import get_module24_command_center

    return get_module24_command_center().get_operational_overview()


@app.get("/api/v24/modules")
def module24_modules() -> dict[str, Any]:
    from module24 import get_module24_command_center

    mods = get_module24_command_center().get_module_inventory()
    return {"modules": mods, "count": len(mods)}


@app.get("/api/v24/grid-cell")
def module24_grid_cell(row: int = 30, col: int = 30) -> dict[str, Any]:
    from module24 import get_module24_command_center

    try:
        return get_module24_command_center().inspect_grid_cell(row, col)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v24/demo/nilgiris")
def module24_nilgiris_demo(steps: int = 4, seed: int = 42) -> dict[str, Any]:
    from module24 import get_module24_command_center

    return get_module24_command_center().run_nilgiris_e2e_demo(steps=steps, seed=seed)


@app.get("/api/v25/navigation")
def module25_navigation() -> dict[str, Any]:
    from module25 import get_nexus_navigation

    return get_nexus_navigation()


@app.get("/api/v25/search")
def module25_search(q: str = "", limit: int = 20) -> dict[str, Any]:
    from module25 import global_nexus_search

    return global_nexus_search(q, limit=limit)


@app.get("/api/v25/dependencies")
def module25_dependencies() -> dict[str, Any]:
    from module25 import MODULE_DEPENDENCY_EDGES

    return {"dependencies": MODULE_DEPENDENCY_EDGES, "count": len(MODULE_DEPENDENCY_EDGES)}


@app.get("/api/v26/regions")
def module26_regions(scale: str | None = None) -> dict[str, Any]:
    from module26 import get_module26_global

    regs = get_module26_global().list_regions(scale=scale)
    return {"regions": regs, "count": len(regs)}


@app.post("/api/v26/compare")
def module26_compare(regions: str = "Nilgiris,California") -> dict[str, Any]:
    from module26 import get_module26_global

    names = [r.strip() for r in regions.split(",") if r.strip()]
    try:
        return get_module26_global().compare_regions(names)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v26/globe")
def module26_globe() -> dict[str, Any]:
    from module26 import get_module26_global

    return get_module26_global().get_earth_globe_data()


@app.post("/api/v26/demo/global")
def module26_demo(region_a: str = "Nilgiris", region_b: str = "California") -> dict[str, Any]:
    from module26 import get_module26_global

    try:
        return get_module26_global().run_global_e2e_demo(region_a=region_a, region_b=region_b)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v27/inventory")
def module27_inventory() -> dict[str, Any]:
    from module27 import get_module27_engine

    models = get_module27_engine().get_model_inventory()
    return {"models": models, "count": len(models)}


@app.post("/api/v27/predict")
def module27_predict(
    horizon: str = "24h",
    scenario_preset: str = "baseline",
    checkpoint_step: int = 6,
) -> dict[str, Any]:
    from module27 import get_module27_engine

    try:
        res = get_module27_engine().run_unified_prediction(
            horizon=horizon, scenario_preset=scenario_preset, checkpoint_step=checkpoint_step
        )
        return {k: v for k, v in res.items() if k not in {"probability_grid", "uncertainty_grid"}}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v27/scenarios/compare")
def module27_compare_scenarios(horizon: str = "24h") -> dict[str, Any]:
    from module27 import get_module27_engine

    try:
        return get_module27_engine().compare_prediction_scenarios(horizon=horizon)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v27/history")
def module27_history(limit: int = 50) -> dict[str, Any]:
    from module27 import get_module27_engine

    return {"history": get_module27_engine().list_history(limit=limit)}


@app.post("/api/v27/demo/nilgiris")
def module27_nilgiris_demo() -> dict[str, Any]:
    from module27 import get_module27_engine

    return get_module27_engine().run_nilgiris_predictive_demo()


@app.get("/api/v28/alerts")
def module28_list_alerts(status_filter: str | None = None, level_filter: str | None = None) -> dict[str, Any]:
    from module28 import get_module28_engine

    alerts = get_module28_engine().list_alerts(status_filter=status_filter, level_filter=level_filter)
    return {"alerts": alerts, "count": len(alerts)}


@app.post("/api/v28/evaluate")
def module28_evaluate(
    latitude: float = 11.412,
    longitude: float = 76.698,
    zone_name: str = "Nilgiris Forest Monitoring",
    risk_score: float = 0.72,
    detection_confidence: float = 0.80,
    corroborated_sources: int = 1,
    is_synthetic: bool = True,
    event_step: int = 6,
    available_step: int = 6,
    checkpoint_step: int = 6,
) -> dict[str, Any]:
    from module28 import get_module28_engine

    try:
        return get_module28_engine().evaluate_and_generate_alert(
            latitude=latitude,
            longitude=longitude,
            zone_name=zone_name,
            risk_score=risk_score,
            detection_confidence=detection_confidence,
            corroborated_sources=corroborated_sources,
            is_synthetic=is_synthetic,
            event_step=event_step,
            available_step=available_step,
            checkpoint_step=checkpoint_step,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v28/alerts/{alert_id}/transition")
def module28_transition(alert_id: str, action: str, operator_id: str = "officer_01", reason: str = "") -> dict[str, Any]:
    from module28 import get_module28_engine

    try:
        return get_module28_engine().transition_alert(alert_id, action=action, operator_id=operator_id, reason=reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/v28/alerts/{alert_id}/notify")
def module28_notify(alert_id: str, channel: str = "in_app", operator_id: str = "officer_01") -> dict[str, Any]:
    from module28 import get_module28_engine

    try:
        return get_module28_engine().dispatch_notification(alert_id, channel=channel, operator_id=operator_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v28/analytics")
def module28_analytics() -> dict[str, Any]:
    from module28 import get_module28_engine

    return get_module28_engine().get_alert_analytics()


@app.post("/api/v28/demo/nilgiris")
def module28_nilgiris_demo() -> dict[str, Any]:
    from module28 import get_module28_engine

    return get_module28_engine().run_nilgiris_warning_demo()


class EvacuationZoneRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    polygon: list[list[float]]
    incident_id: Optional[str] = None
    status: str = "MONITORING"
    operator_id: str = "officer_01"
    rationale: str = "API zone creation"


@app.get("/api/evacuation/overview")
def evacuation_overview() -> dict[str, Any]:
    from module29 import get_module29_engine

    return get_module29_engine().get_overview_and_analytics()


@app.get("/api/evacuation/analytics")
def evacuation_analytics() -> dict[str, Any]:
    from module29 import get_module29_engine

    return get_module29_engine().get_overview_and_analytics()


@app.get("/api/evacuation/zones")
def evacuation_list_zones() -> dict[str, Any]:
    from module29 import get_module29_engine

    zones = get_module29_engine().list_zones()
    return {"zones": zones, "count": len(zones)}


@app.post("/api/evacuation/zones")
def evacuation_create_zone(req: EvacuationZoneRequest) -> dict[str, Any]:
    from module29 import get_module29_engine

    try:
        return get_module29_engine().create_zone(
            name=req.name,
            polygon=req.polygon,
            incident_id=req.incident_id,
            status=req.status,
            operator_id=req.operator_id,
            rationale=req.rationale,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.put("/api/evacuation/zones/{zone_id}/status")
def evacuation_update_zone(zone_id: str, status: str, operator_id: str = "officer_01", rationale: str = "Updated") -> dict[str, Any]:
    from module29 import get_module29_engine

    try:
        return get_module29_engine().update_zone_status(zone_id, status=status, operator_id=operator_id, rationale=rationale)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/evacuation/zones/{zone_id}")
def evacuation_delete_zone(zone_id: str) -> dict[str, Any]:
    from module29 import get_module29_engine

    if not get_module29_engine().delete_zone(zone_id):
        raise HTTPException(status_code=404, detail=f"Unknown zone: {zone_id}")
    return {"deleted": True, "zone_id": zone_id}


@app.get("/api/evacuation/shelters")
def evacuation_shelters() -> dict[str, Any]:
    from module29 import get_module29_engine

    sh = get_module29_engine().list_shelters()
    return {"shelters": sh, "count": len(sh)}


@app.post("/api/evacuation/shelters/{shelter_id}/verify")
def evacuation_verify_shelter(
    shelter_id: str,
    operating_status: str = "VERIFIED_OPEN",
    operator_id: str = "officer_01",
    verified_capacity: Optional[int] = None,
) -> dict[str, Any]:
    from module29 import get_module29_engine

    try:
        return get_module29_engine().verify_shelter(
            shelter_id,
            operating_status=operating_status,
            operator_id=operator_id,
            verified_capacity=verified_capacity,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/evacuation/routes")
def evacuation_routes(
    origin_lat: float = 11.410,
    origin_lon: float = 76.696,
    shelter_id: str = "SHL-OOTY-RACE",
    incident_id: Optional[str] = None,
) -> dict[str, Any]:
    from module29 import get_module29_engine

    try:
        return get_module29_engine().assess_routes(
            origin_lat=origin_lat, origin_lon=origin_lon, shelter_id=shelter_id, incident_id=incident_id
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/evacuation/scenarios")
def evacuation_scenario(zone_id: str, estimated_demand_people: int = 1000, departure_rate_per_hr: int = 400) -> dict[str, Any]:
    from module29 import get_module29_engine

    try:
        return get_module29_engine().simulate_evacuation_scenario(
            zone_id=zone_id,
            estimated_demand_people=estimated_demand_people,
            departure_rate_per_hr=departure_rate_per_hr,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/evacuation/plans")
def evacuation_list_plans() -> dict[str, Any]:
    from module29 import get_module29_engine

    return {"plans": get_module29_engine().list_plans()}


@app.post("/api/evacuation/plans")
def evacuation_create_plan(zone_id: str, incident_id: Optional[str] = None, created_by: str = "officer_01") -> dict[str, Any]:
    from module29 import get_module29_engine

    try:
        return get_module29_engine().create_plan(zone_id=zone_id, incident_id=incident_id, created_by=created_by)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/evacuation/plans/{plan_id}/review")
def evacuation_review_plan(plan_id: str, action: str, operator_id: str = "commander_01", rationale: str = "") -> dict[str, Any]:
    from module29 import get_module29_engine

    try:
        return get_module29_engine().review_plan(plan_id, action=action, operator_id=operator_id, rationale=rationale)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/evacuation/messages")
def evacuation_list_messages() -> dict[str, Any]:
    from module29 import get_module29_engine

    return {"messages": get_module29_engine().list_messages()}


@app.post("/api/evacuation/messages")
def evacuation_create_message(
    plan_id: str,
    language: str = "en",
    channel: str = "in_app",
    operator_id: str = "officer_01",
    approved: bool = False,
) -> dict[str, Any]:
    from module29 import get_module29_engine

    try:
        return get_module29_engine().draft_and_send_message(
            plan_id=plan_id, language=language, channel=channel, operator_id=operator_id, approved=approved
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/evacuation/demo/nilgiris")
def evacuation_nilgiris_demo() -> dict[str, Any]:
    from module29 import get_module29_engine

    return get_module29_engine().run_nilgiris_evacuation_demo()


@app.get("/api/v30/resources")
def module30_list_resources(category: Optional[str] = None, status: Optional[str] = None, q: Optional[str] = None) -> dict[str, Any]:
    from module30 import get_module30_engine

    rows = get_module30_engine().search_resources(category=category, status=status, query=q)
    return {"resources": rows, "count": len(rows)}


@app.post("/api/v30/resources")
def module30_register_resource(
    resource_id: str,
    name: str,
    category: str = "equipment",
    resource_type: str = "pump",
    quantity: int = 1,
    capacity: Optional[float] = None,
) -> dict[str, Any]:
    from module30 import get_module30_engine

    try:
        return get_module30_engine().register_resource(
            resource_id=resource_id, name=name, category=category, resource_type=resource_type, quantity=quantity, capacity=capacity
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v30/resources/{resource_id}")
def module30_get_resource(resource_id: str) -> dict[str, Any]:
    from module30 import get_module30_engine

    try:
        return get_module30_engine().get_resource(resource_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v30/deployments")
def module30_list_deployments() -> dict[str, Any]:
    from module30 import get_module30_engine

    return {"assignments": get_module30_engine().list_assignments()}


@app.post("/api/v30/deployments/recommend")
def module30_recommend(incident_id: str, category: str = "fire_vehicle") -> dict[str, Any]:
    from module30 import get_module30_engine

    try:
        return get_module30_engine().recommend_for_incident(incident_id, category=category)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v30/deployments")
def module30_create_deployment(incident_id: str, resource_id: str, task_desc: str = "Containment", operator_id: str = "officer_01") -> dict[str, Any]:
    from module30 import get_module30_engine

    try:
        return get_module30_engine().create_assignment(
            incident_id=incident_id, resource_id=resource_id, task_desc=task_desc, operator_id=operator_id
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/v30/deployments/{assignment_id}/approve")
def module30_approve_deployment(assignment_id: str, operator_id: str = "commander_01") -> dict[str, Any]:
    from module30 import get_module30_engine

    try:
        return get_module30_engine().approve_assignment(assignment_id, operator_id=operator_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/v30/tasks")
def module30_list_tasks() -> dict[str, Any]:
    from module30 import get_module30_engine

    return {"tasks": get_module30_engine().list_tasks()}


@app.post("/api/v30/tasks")
def module30_create_task(incident_id: str, description: str, priority: str = "HIGH", operator_id: str = "officer_01") -> dict[str, Any]:
    from module30 import get_module30_engine

    try:
        return get_module30_engine().create_task(
            incident_id=incident_id, description=description, priority=priority, operator_id=operator_id
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/v30/tasks/{task_id}/transition")
def module30_transition_task(task_id: str, status: str, operator_id: str = "officer_01", evidence: str = "") -> dict[str, Any]:
    from module30 import get_module30_engine

    try:
        return get_module30_engine().transition_task(task_id, status=status, operator_id=operator_id, evidence=evidence)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/v30/analytics")
def module30_analytics() -> dict[str, Any]:
    from module30 import get_module30_engine

    return get_module30_engine().get_analytics()


@app.post("/api/v30/scenarios")
def module30_scenarios(competing_incidents: int = 2) -> dict[str, Any]:
    from module30 import get_module30_engine

    return get_module30_engine().simulate_deployment_scenario(competing_incidents=competing_incidents)


@app.post("/api/v30/demo/nilgiris")
def module30_demo() -> dict[str, Any]:
    from module30 import get_module30_engine

    return get_module30_engine().run_nilgiris_resource_demo()


@app.get("/api/command/overview")
def command_overview() -> dict[str, Any]:
    from module31 import get_module31_engine

    return get_module31_engine().get_command_overview()


@app.get("/api/command/incidents")
def command_list_incidents() -> dict[str, Any]:
    from module31 import get_module31_engine

    return {"incidents": get_module31_engine().list_incidents()}


@app.post("/api/command/incidents")
def command_create_incident(
    latitude: float = 11.412,
    longitude: float = 76.698,
    title: str = "C2 Incident",
    is_synthetic: bool = True,
    operator_id: str = "analyst_01",
) -> dict[str, Any]:
    from module31 import get_module31_engine

    return get_module31_engine().create_command_incident(
        latitude=latitude, longitude=longitude, title=title, is_synthetic=is_synthetic, operator_id=operator_id
    )


@app.post("/api/command/incidents/{incident_id}/transition")
def command_transition_incident(
    incident_id: str,
    new_status: str,
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
    rationale: str = "",
) -> dict[str, Any]:
    from module31 import get_module31_engine

    try:
        return get_module31_engine().transition_incident_status(
            incident_id, new_status=new_status, operator_id=operator_id, role=role, rationale=rationale
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/command/decisions")
def command_list_decisions() -> dict[str, Any]:
    from module31 import get_module31_engine

    return {"decisions": get_module31_engine().list_decisions()}


@app.post("/api/command/decisions")
def command_create_decision(
    incident_id: str,
    category: str = "CONTAINMENT",
    description: str = "Proposed C2 action",
    rationale: str = "Operational protection",
    author: str = "ops_01",
) -> dict[str, Any]:
    from module31 import get_module31_engine

    try:
        return get_module31_engine().create_decision(
            incident_id=incident_id, category=category, description=description, rationale=rationale, author=author
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/command/decisions/{decision_id}/review")
def command_review_decision(
    decision_id: str,
    action: str = "approve",
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
    notes: str = "",
) -> dict[str, Any]:
    from module31 import get_module31_engine

    try:
        return get_module31_engine().review_decision(
            decision_id, action=action, operator_id=operator_id, role=role, notes=notes
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/command/timeline")
def command_timeline(incident_id: Optional[str] = None, limit: int = 100) -> dict[str, Any]:
    from module31 import get_module31_engine

    return {"events": get_module31_engine().get_timeline(incident_id=incident_id, limit=limit)}


@app.get("/api/command/field-reports")
def command_list_field_reports() -> dict[str, Any]:
    from module31 import get_module31_engine

    return {"field_reports": get_module31_engine().list_field_reports()}


@app.post("/api/command/field-reports")
def command_submit_field_report(
    incident_id: str,
    team_id: str = "GC01",
    report_text: str = "Field observation",
    operator_id: str = "leader_01",
    role: str = "Field Team Leader",
) -> dict[str, Any]:
    from module31 import get_module31_engine

    try:
        return get_module31_engine().submit_field_report(
            incident_id=incident_id, team_id=team_id, report_text=report_text, operator_id=operator_id, role=role
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/command/communications")
def command_list_communications() -> dict[str, Any]:
    from module31 import get_module31_engine

    return {"communications": get_module31_engine().list_communications()}


@app.post("/api/command/communications")
def command_post_communication(
    incident_id: str,
    message: str,
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
) -> dict[str, Any]:
    from module31 import get_module31_engine

    try:
        return get_module31_engine().post_communication(
            incident_id=incident_id, message=message, operator_id=operator_id, role=role
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/command/analytics")
def command_analytics() -> dict[str, Any]:
    from module31 import get_module31_engine

    return get_module31_engine().get_command_analytics()


@app.get("/api/command/audit")
def command_audit(limit: int = 100) -> dict[str, Any]:
    from module31 import get_module31_engine

    return {"audit": get_module31_engine().list_audit_log(limit=limit)}


@app.post("/api/command/demo/nilgiris")
def command_nilgiris_demo() -> dict[str, Any]:
    from module31 import get_module31_engine

    return get_module31_engine().run_nilgiris_command_demo()


@app.get("/api/field/situational-awareness")
def field_situational_awareness() -> dict[str, Any]:
    from module32 import get_module32_engine

    return get_module32_engine().get_situational_awareness()


@app.get("/api/field/observations")
def field_list_observations(
    category: Optional[str] = None,
    status: Optional[str] = None,
    incident_id: Optional[str] = None,
    role: str = "Analyst",
    limit: int = 200,
) -> dict[str, Any]:
    from module32 import get_module32_engine

    try:
        return {
            "observations": get_module32_engine().list_observations(
                category=category, status=status, incident_id=incident_id, role=role, limit=limit
            )
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/field/observations/geojson")
def field_observations_geojson() -> dict[str, Any]:
    from module32 import get_module32_engine

    return get_module32_engine().export_geojson()


@app.post("/api/field/observations")
def field_create_observation(
    category: str = "smoke_report",
    description: str = "",
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    observed_at_utc: Optional[str] = None,
    reporting_source: str = "field_team",
    reporter_id: str = "field_op_01",
    role: str = "Field Team Leader",
    team_id: Optional[str] = None,
    incident_id: Optional[str] = None,
    as_draft: bool = False,
    is_synthetic: bool = False,
    idempotency_key: Optional[str] = None,
) -> dict[str, Any]:
    from module32 import get_module32_engine

    try:
        return get_module32_engine().create_observation(
            category=category,
            description=description,
            latitude=latitude,
            longitude=longitude,
            observed_at_utc=observed_at_utc,
            reporting_source=reporting_source,
            reporter_id=reporter_id,
            role=role,
            team_id=team_id,
            incident_id=incident_id,
            as_draft=as_draft,
            is_synthetic=is_synthetic,
            idempotency_key=idempotency_key,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/field/observations/{observation_id}")
def field_edit_draft(
    observation_id: str,
    description: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    submit: bool = False,
    operator_id: str = "field_op_01",
    role: str = "Field Team Leader",
) -> dict[str, Any]:
    from module32 import get_module32_engine

    try:
        return get_module32_engine().edit_draft_observation(
            observation_id,
            description=description,
            latitude=latitude,
            longitude=longitude,
            submit=submit,
            operator_id=operator_id,
            role=role,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/field/observations/{observation_id}/verify")
def field_verify_observation(
    observation_id: str,
    action: str = "verify",
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
    notes: str = "",
    incident_id: Optional[str] = None,
    duplicate_of: Optional[str] = None,
) -> dict[str, Any]:
    from module32 import get_module32_engine

    try:
        return get_module32_engine().review_observation(
            observation_id,
            action=action,
            operator_id=operator_id,
            role=role,
            notes=notes,
            incident_id=incident_id,
            duplicate_of=duplicate_of,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/field/observations/{observation_id}/evidence")
async def field_upload_evidence(
    observation_id: str,
    file: UploadFile = File(...),
    uploaded_by: str = Form("field_op_01"),
    role: str = Form("Field Team Leader"),
    is_synthetic: bool = Form(False),
) -> dict[str, Any]:
    from module32 import get_module32_engine

    raw_bytes = await file.read()
    try:
        return get_module32_engine().attach_evidence(
            filename=file.filename or "upload.png",
            raw_bytes=raw_bytes,
            uploaded_by=uploaded_by,
            role=role,
            observation_id=observation_id,
            is_synthetic=is_synthetic,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/field/evidence")
def field_list_evidence(role: str = "Analyst") -> dict[str, Any]:
    from module32 import get_module32_engine

    return {"evidence": get_module32_engine().list_evidence(role=role)}


@app.post("/api/field/evidence/{evidence_id}/review")
def field_review_evidence(
    evidence_id: str,
    decision: str = "REVIEWED",
    operator_id: str = "analyst_01",
    role: str = "Analyst",
    notes: str = "",
) -> dict[str, Any]:
    from module32 import get_module32_engine

    try:
        return get_module32_engine().review_evidence(
            evidence_id, decision=decision, operator_id=operator_id, role=role, notes=notes
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/field/correlation")
def field_correlate(observation_id: str, radius_km: float = 15.0, window_hours: float = 24.0) -> dict[str, Any]:
    from module32 import get_module32_engine

    try:
        return get_module32_engine().correlate_with_satellite(
            observation_id, radius_km=radius_km, window_hours=window_hours
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/field/teams")
def field_list_teams(role: str = "Analyst") -> dict[str, Any]:
    from module32 import get_module32_engine

    return {"teams": get_module32_engine().list_field_teams(role=role)}


@app.post("/api/field/teams/{team_id}/status")
def field_update_team_status(
    team_id: str,
    operational_status: Optional[str] = None,
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
    location_status: str = "LAST_KNOWN",
    latest_update: Optional[str] = None,
    assigned_incident_id: Optional[str] = None,
    assigned_task: Optional[str] = None,
    operator_id: str = "leader_01",
    role: str = "Field Team Leader",
) -> dict[str, Any]:
    from module32 import get_module32_engine

    try:
        return get_module32_engine().update_team_status(
            team_id,
            operational_status=operational_status,
            latitude=latitude,
            longitude=longitude,
            location_status=location_status,
            latest_update=latest_update,
            assigned_incident_id=assigned_incident_id,
            assigned_task=assigned_task,
            operator_id=operator_id,
            role=role,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/field/events")
def field_list_events(since_seq: int = 0, limit: int = 100) -> dict[str, Any]:
    from module32 import get_module32_engine

    return get_module32_engine().list_events(since_seq=since_seq, limit=limit)


@app.get("/api/field/events/stream")
async def field_events_stream(since_seq: int = 0, max_events: int = 10) -> StreamingResponse:
    from module32 import get_module32_engine

    return StreamingResponse(
        get_module32_engine().event_stream(since_seq=since_seq, max_events=max_events),
        media_type="text/event-stream",
    )


@app.get("/api/field/analytics")
def field_analytics() -> dict[str, Any]:
    from module32 import get_module32_engine

    return get_module32_engine().get_analytics()


@app.get("/api/field/audit")
def field_audit(limit: int = 100) -> dict[str, Any]:
    from module32 import get_module32_engine

    return {"audit": get_module32_engine().list_audit_log(limit=limit)}


@app.post("/api/field/demo/nilgiris")
def field_nilgiris_demo() -> dict[str, Any]:
    from module32 import get_module32_engine

    return get_module32_engine().run_nilgiris_field_demo()


@app.get("/api/twin/terrain")
def twin_terrain(stride: int = 2, exaggeration: float = 2.0) -> dict[str, Any]:
    from module33 import get_module33_engine

    return get_module33_engine().get_terrain_overview(stride=stride, exaggeration=exaggeration)


@app.get("/api/twin/terrain/profile")
def twin_terrain_profile(
    start_row: int = 10,
    start_col: int = 10,
    end_row: int = 54,
    end_col: int = 54,
    samples: int = 25,
) -> dict[str, Any]:
    from module33 import get_module33_engine

    try:
        return get_module33_engine().generate_elevation_profile(
            start_row=start_row, start_col=start_col, end_row=end_row, end_col=end_col, samples=samples
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/twin/terrain/analyze")
def twin_terrain_analyze(row: int = 30, col: int = 30, wind_dir_deg: float = 225.0) -> dict[str, Any]:
    from module33 import get_module33_engine

    try:
        return get_module33_engine().analyze_terrain_fire_influence(row=row, col=col, wind_dir_deg=wind_dir_deg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/twin/vegetation")
def twin_vegetation(stride: int = 2) -> dict[str, Any]:
    from module33 import get_module33_engine

    return get_module33_engine().get_vegetation_and_fuel(stride=stride)


@app.get("/api/twin/infrastructure")
def twin_infrastructure(fire_lat: float = 11.410, fire_lon: float = 76.696, radius_km: float = 5.0) -> dict[str, Any]:
    from module33 import get_module33_engine

    return get_module33_engine().get_infrastructure_exposure(fire_lat=fire_lat, fire_lon=fire_lon, radius_km=radius_km)


@app.get("/api/twin/state")
def twin_state(steps: int = 6, stride: int = 2, exaggeration: float = 2.0) -> dict[str, Any]:
    from module33 import get_module33_engine

    return get_module33_engine().get_digital_twin_state(steps=steps, stride=stride, exaggeration=exaggeration)


@app.get("/api/twin/perimeters")
def twin_perimeters(steps: int = 6) -> dict[str, Any]:
    from module33 import get_module33_engine

    state = get_module33_engine().get_digital_twin_state(steps=steps, stride=2, exaggeration=1.0)
    return state["simulated_fire"]


@app.get("/api/twin/risk")
def twin_risk(stride: int = 2) -> dict[str, Any]:
    from module33 import get_module33_engine

    return get_module33_engine().compute_spatial_risk_grid(stride=stride)


@app.get("/api/twin/export/geojson")
def twin_export_geojson(steps: int = 4) -> dict[str, Any]:
    from module33 import get_module33_engine

    return get_module33_engine().export_geojson(steps=steps)


@app.get("/api/aerial/providers/health")
def aerial_provider_health() -> dict[str, Any]:
    from module34 import get_module34_engine

    return {"providers": get_module34_engine().get_provider_health()}


@app.get("/api/aerial/satellite/observations")
def aerial_satellite_observations(
    source: Optional[str] = None,
    limit: int = 500,
) -> dict[str, Any]:
    from module34 import get_module34_engine

    return get_module34_engine().query_satellite_observations(source=source, limit=limit)


@app.get("/api/aerial/thermal/anomalies")
def aerial_thermal_anomalies(
    source: Optional[str] = None,
    min_frp: float = 0.0,
    limit: int = 500,
) -> dict[str, Any]:
    from module34 import get_module34_engine

    return get_module34_engine().list_thermal_anomalies(source=source, min_frp=min_frp, limit=limit)


@app.post("/api/aerial/drone/ingest")
async def aerial_drone_ingest(
    file: UploadFile = File(...),
    flight_id: str = Form("UAV-FLIGHT-01"),
    drone_id: str = Form("UAV-01"),
    sensor_type: str = Form("RGB"),
    latitude: Optional[float] = Form(None),
    longitude: Optional[float] = Form(None),
    altitude_m: Optional[float] = Form(None),
    is_synthetic: bool = Form(False),
    operator_id: str = Form("drone_op_01"),
) -> dict[str, Any]:
    from module34 import get_module34_engine

    raw_bytes = await file.read()
    try:
        return get_module34_engine().ingest_drone_imagery(
            filename=file.filename or "uav.png",
            raw_bytes=raw_bytes,
            flight_id=flight_id,
            drone_id=drone_id,
            sensor_type=sensor_type,
            latitude=latitude,
            longitude=longitude,
            altitude_m=altitude_m,
            is_synthetic=is_synthetic,
            operator_id=operator_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/aerial/drone/demo")
def aerial_drone_demo() -> dict[str, Any]:
    from module34 import get_module34_engine

    return get_module34_engine().load_demo_drone_dataset()


@app.post("/api/aerial/detections/run")
def aerial_run_detection(drone_image_id: str) -> dict[str, Any]:
    from module34 import get_module34_engine

    try:
        return get_module34_engine().run_ai_detection(drone_image_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/aerial/detections/{detection_id}/verify")
def aerial_verify_detection(
    detection_id: str,
    decision: str = "VERIFIED",
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
    notes: str = "",
) -> dict[str, Any]:
    from module34 import get_module34_engine

    try:
        return get_module34_engine().verify_detection(
            detection_id, decision=decision, operator_id=operator_id, role=role, notes=notes
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/aerial/change-detection")
def aerial_change_detection() -> dict[str, Any]:
    from module34 import get_module34_engine

    return get_module34_engine().run_change_detection()


@app.post("/api/aerial/perimeters/extract")
def aerial_extract_perimeter(
    perimeter_type: str = "AI_ESTIMATED",
    center_lat: float = 11.410,
    center_lon: float = 76.696,
    radius_km: float = 1.2,
    vertices: int = 12,
) -> dict[str, Any]:
    from module34 import get_module34_engine

    try:
        return get_module34_engine().extract_fire_perimeter(
            perimeter_type=perimeter_type,
            center_lat=center_lat,
            center_lon=center_lon,
            radius_km=radius_km,
            vertices=vertices,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/aerial/fusion")
def aerial_sensor_fusion(radius_km: float = 15.0) -> dict[str, Any]:
    from module34 import get_module34_engine

    return get_module34_engine().run_multi_source_fusion(radius_km=radius_km)


@app.post("/api/uq/ensemble")
def uq_run_ensemble(
    n_runs: int = 6,
    base_seed: int = 42,
    wind_std_m_s: float = 1.5,
    temp_std_c: float = 2.0,
    humidity_std_pct: float = 5.0,
    steps: int = 6,
) -> dict[str, Any]:
    from module35 import get_module35_engine

    return get_module35_engine().run_ensemble_simulation(
        n_runs=n_runs,
        base_seed=base_seed,
        wind_std_m_s=wind_std_m_s,
        temp_std_c=temp_std_c,
        humidity_std_pct=humidity_std_pct,
        steps=steps,
    )


@app.get("/api/uq/ensemble/{experiment_id}/manifest")
def uq_reproducibility_manifest(experiment_id: str) -> dict[str, Any]:
    from module35 import get_module35_engine

    try:
        return get_module35_engine().get_reproducibility_manifest(experiment_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/uq/sensitivity")
def uq_sensitivity_analysis(
    base_wind_m_s: float = 5.5,
    base_temp_c: float = 31.0,
    base_humidity_pct: float = 45.0,
    steps: int = 6,
    seed: int = 42,
) -> dict[str, Any]:
    from module35 import get_module35_engine

    return get_module35_engine().run_sensitivity_analysis(
        base_wind_m_s=base_wind_m_s,
        base_temp_c=base_temp_c,
        base_humidity_pct=base_humidity_pct,
        steps=steps,
        seed=seed,
    )


@app.get("/api/uq/benchmark")
def uq_benchmark_explainability(seed: int = 42) -> dict[str, Any]:
    from module35 import get_module35_engine

    return get_module35_engine().run_benchmark_and_explainability(seed=seed)


@app.get("/api/infra/assets")
def infra_list_assets(category: Optional[str] = None, query: Optional[str] = None) -> dict[str, Any]:
    from module36 import get_module36_engine

    return {"assets": get_module36_engine().search_assets(category=category, query=query)}


@app.post("/api/infra/assets")
def infra_register_asset(
    name: str,
    category: str = "BUILDING",
    latitude: float = 11.410,
    longitude: float = 76.696,
    importance_weight: float = 0.75,
    road_accessibility: str = "unknown",
    operator_id: str = "gis_analyst",
    role: str = "Analyst",
) -> dict[str, Any]:
    from module36 import get_module36_engine

    try:
        return get_module36_engine().register_asset(
            name=name,
            category=category,
            latitude=latitude,
            longitude=longitude,
            importance_weight=importance_weight,
            road_accessibility=road_accessibility,
            operator_id=operator_id,
            role=role,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/infra/assets/geojson")
def infra_export_geojson() -> dict[str, Any]:
    from module36 import get_module36_engine

    return get_module36_engine().export_geojson()


@app.get("/api/infra/exposure")
def infra_exposure(
    fire_lat: float = 11.410,
    fire_lon: float = 76.696,
    radius_km: float = 5.0,
    exposure_source: str = "SIMULATED_PERIMETER",
    include_uncertainty: bool = False,
) -> dict[str, Any]:
    from module36 import get_module36_engine

    return get_module36_engine().analyze_exposure(
        fire_lat=fire_lat,
        fire_lon=fire_lon,
        radius_km=radius_km,
        exposure_source=exposure_source,
        include_uncertainty=include_uncertainty,
    )


@app.get("/api/infra/prioritization")
def infra_prioritization(fire_lat: float = 11.410, fire_lon: float = 76.696, radius_km: float = 5.0) -> dict[str, Any]:
    from module36 import get_module36_engine

    return get_module36_engine().prioritize_assets(fire_lat=fire_lat, fire_lon=fire_lon, radius_km=radius_km)


@app.get("/api/infra/services")
def infra_critical_services(fire_lat: float = 11.410, fire_lon: float = 76.696, radius_km: float = 5.0) -> dict[str, Any]:
    from module36 import get_module36_engine

    return get_module36_engine().analyze_critical_services(fire_lat=fire_lat, fire_lon=fire_lon, radius_km=radius_km)


@app.post("/api/infra/plans")
def infra_create_plan(
    asset_id: str,
    rationale: str = "Protect critical facility",
    operator_id: str = "ops_01",
    role: str = "Operations Coordinator",
) -> dict[str, Any]:
    from module36 import get_module36_engine

    try:
        return get_module36_engine().create_protection_plan(
            asset_id=asset_id,
            recommended_measures=["Inspect perimeter clearance", "Verify water supply access"],
            rationale=rationale,
            operator_id=operator_id,
            role=role,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/agencies")
def agency_list(role: str = "Analyst") -> dict[str, Any]:
    from module37 import get_module37_engine

    return {"agencies": get_module37_engine().list_agencies(role=role)}


@app.post("/api/agencies")
def agency_register(
    name: str,
    agency_type: str = "FOREST_DEPARTMENT",
    representative: str = "Officer",
    contact_info: str = "internal-board",
    is_demo: bool = False,
    operator_id: str = "admin_01",
    role: str = "System Administrator",
) -> dict[str, Any]:
    from module37 import get_module37_engine

    try:
        return get_module37_engine().register_agency(
            name=name,
            agency_type=agency_type,
            representative=representative,
            contact_info=contact_info,
            is_demo=is_demo,
            operator_id=operator_id,
            role=role,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agencies/demo")
def agency_load_demo() -> dict[str, Any]:
    from module37 import get_module37_engine

    return {"agencies": get_module37_engine().load_demo_agencies()}


@app.post("/api/agencies/incidents/{incident_id}/assign")
def agency_assign_incident(
    incident_id: str,
    agency_id: str,
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
) -> dict[str, Any]:
    from module37 import get_module37_engine

    try:
        return get_module37_engine().assign_agency_to_incident(
            incident_id=incident_id, agency_id=agency_id, operator_id=operator_id, role=role
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/agencies/messages")
def agency_list_messages(incident_id: Optional[str] = None) -> dict[str, Any]:
    from module37 import get_module37_engine

    return {"messages": get_module37_engine().list_messages(incident_id=incident_id)}


@app.post("/api/agencies/messages")
def agency_send_message(
    incident_id: str,
    sender_agency_id: str,
    message: str,
    priority: str = "NORMAL",
    channel: str = "IN_APP_BOARD",
    operator_id: str = "ops_01",
    role: str = "Operations Coordinator",
) -> dict[str, Any]:
    from module37 import get_module37_engine

    try:
        return get_module37_engine().send_message(
            incident_id=incident_id,
            sender_agency_id=sender_agency_id,
            message=message,
            priority=priority,
            channel=channel,
            operator_id=operator_id,
            role=role,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/agencies/messages/{message_id}/acknowledge")
def agency_ack_message(
    message_id: str,
    agency_id: str,
    operator_id: str = "rep_01",
    role: str = "Field Team Leader",
) -> dict[str, Any]:
    from module37 import get_module37_engine

    try:
        return get_module37_engine().acknowledge_message(
            message_id, agency_id=agency_id, operator_id=operator_id, role=role
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/agencies/tasks")
def agency_list_tasks(incident_id: Optional[str] = None) -> dict[str, Any]:
    from module37 import get_module37_engine

    return {"tasks": get_module37_engine().list_tasks(incident_id=incident_id)}


@app.post("/api/agencies/tasks")
def agency_create_task(
    incident_id: str,
    agency_id: str,
    title: str,
    priority: str = "HIGH",
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
) -> dict[str, Any]:
    from module37 import get_module37_engine

    try:
        return get_module37_engine().create_task(
            incident_id=incident_id,
            agency_id=agency_id,
            title=title,
            priority=priority,
            operator_id=operator_id,
            role=role,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.post("/api/agencies/tasks/{task_id}/status")
def agency_update_task(
    task_id: str,
    status: str,
    note: str = "",
    operator_id: str = "rep_01",
    role: str = "Field Team Leader",
) -> dict[str, Any]:
    from module37 import get_module37_engine

    try:
        return get_module37_engine().update_task_status(
            task_id, status=status, note=note, operator_id=operator_id, role=role
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/agencies/sitrep/{incident_id}")
def agency_generate_sitrep(incident_id: str) -> dict[str, Any]:
    from module37 import get_module37_engine

    try:
        return get_module37_engine().generate_sitrep(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/agencies/audit")
def agency_audit(limit: int = 100) -> dict[str, Any]:
    from module37 import get_module37_engine

    return {"audit": get_module37_engine().list_audit_log(limit=limit)}


@app.get("/api/recovery/burn-scar")
def recovery_burn_scar(center_lat: float = 11.410, center_lon: float = 76.696) -> dict[str, Any]:
    from module38 import get_module38_engine

    return get_module38_engine().run_burn_scar_ecological_soil_watershed(center_lat=center_lat, center_lon=center_lon)


@app.get("/api/recovery/damage-reports")
def recovery_list_damage() -> dict[str, Any]:
    from module38 import get_module38_engine

    return {"reports": get_module38_engine().list_damage_reports()}


@app.post("/api/recovery/damage-reports")
def recovery_submit_damage(
    asset_id: str,
    evidence_class: str = "UNVERIFIED_REPORT",
    severity_note: str = "Observed scorched perimeter",
    operator_id: str = "field_01",
    role: str = "Field Team Leader",
) -> dict[str, Any]:
    from module38 import get_module38_engine

    try:
        return get_module38_engine().submit_damage_report(
            asset_id=asset_id,
            evidence_class=evidence_class,
            severity_note=severity_note,
            operator_id=operator_id,
            role=role,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/recovery/damage-reports/{report_id}/verify")
def recovery_verify_damage(
    report_id: str,
    decision: str = "VERIFIED",
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
    notes: str = "",
) -> dict[str, Any]:
    from module38 import get_module38_engine

    try:
        return get_module38_engine().verify_damage_report(
            report_id, decision=decision, operator_id=operator_id, role=role, notes=notes
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc


@app.get("/api/recovery/timeseries")
def recovery_timeseries(months: int = 6) -> dict[str, Any]:
    from module38 import get_module38_engine

    return get_module38_engine().analyze_recovery_timeseries(months=months)


@app.get("/api/recovery/prioritization")
def recovery_prioritization(fire_lat: float = 11.410, fire_lon: float = 76.696) -> dict[str, Any]:
    from module38 import get_module38_engine

    return get_module38_engine().prioritize_restoration(fire_lat=fire_lat, fire_lon=fire_lon)


@app.get("/api/security/scan")
def security_repository_scan() -> dict[str, Any]:
    from module39 import get_module39_engine

    return get_module39_engine().scan_repository_security()


@app.post("/api/security/backup-restore-test")
def security_backup_restore_test(actor: str = "sec_admin") -> dict[str, Any]:
    from module39 import get_module39_engine

    return get_module39_engine().run_backup_and_restore_test(actor=actor)


@app.get("/api/security/readiness")
def security_readiness() -> dict[str, Any]:
    from module39 import get_module39_engine

    return get_module39_engine().get_readiness_and_reliability()


@app.get("/api/ecosystem/overview")
def ecosystem_overview() -> dict[str, Any]:
    from module40 import get_module40_engine

    return get_module40_engine().get_ecosystem_overview()


@app.get("/api/ecosystem/inventory")
def ecosystem_inventory() -> dict[str, Any]:
    from module40 import build_module_inventory

    return {"modules": build_module_inventory()}


@app.post("/api/ecosystem/workflow/e2e")
def ecosystem_run_e2e(
    latitude: float = 11.410,
    longitude: float = 76.696,
    is_synthetic: bool = True,
    operator_id: str = "cmd_01",
    role: str = "Incident Commander",
) -> dict[str, Any]:
    from module40 import get_module40_engine

    try:
        return get_module40_engine().run_end_to_end_workflow(
            latitude=latitude,
            longitude=longitude,
            is_synthetic=is_synthetic,
            operator_id=operator_id,
            role=role,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/ecosystem/report/export")
def ecosystem_export_report(fmt: str = "json") -> dict[str, Any]:
    from module40 import get_module40_engine

    return get_module40_engine().export_unified_report(fmt=fmt)


@app.get("/api/evaluation/report")
def evaluation_report() -> dict[str, Any]:
    import json as _json

    sum_path = Path("reports/evaluation_summary.json")
    reg_path = Path("reports/regression_test_results.json")
    if not sum_path.is_file():
        raise HTTPException(status_code=404, detail="Evaluation summary not generated yet.")
    payload = _json.loads(sum_path.read_text(encoding="utf-8"))
    if reg_path.is_file():
        payload["regression_tests"] = _json.loads(reg_path.read_text(encoding="utf-8"))
    return payload


@app.get("/api/ai/threshold-optimization")
def ai_threshold_optimization(random_seed: int = 42) -> dict[str, Any]:
    from core.ai_training import run_imbalanced_optimization_benchmark

    return run_imbalanced_optimization_benchmark(random_seed=random_seed)


@app.get("/api/mission01/delayed-stress")
def mission01_delayed_stress(
    response_delay_steps: int = 2,
    wind_shift_step: int = 2,
    wind_shift_direction: float = 135.0,
) -> dict[str, Any]:
    from mission01.scenario_evaluator import evaluate_delayed_ignition_stress_scenario

    return evaluate_delayed_ignition_stress_scenario(
        response_delay_steps=response_delay_steps,
        wind_shift_step=wind_shift_step,
        wind_shift_direction=wind_shift_direction,
    )


@app.post("/api/adaptive/stress-suite")
def adaptive_run_stress_suite(steps: int = 12) -> dict[str, Any]:
    from mission01.scenario_evaluator import evaluate_adaptive_stress_suite

    return evaluate_adaptive_stress_suite(steps=steps)


@app.get("/api/adaptive/decisions")
def adaptive_decision_audit() -> dict[str, Any]:
    import json as _json

    p = Path("reports/adaptive_decision_audit.json")
    if not p.is_file():
        return {"decisions": [], "note": "No adaptive stress audit generated yet."}
    return {"decisions": _json.loads(p.read_text(encoding="utf-8"))}


@app.post("/api/operational/realism-suite")
def operational_realism_suite(
    dispatch_scale: float = 1.0,
    setup_scale: float = 1.0,
    max_units: int = 5,
    wind_shift_step: int = 4,
) -> dict[str, Any]:
    from mission01.scenario_evaluator import evaluate_operational_realism_suite

    return evaluate_operational_realism_suite(
        dispatch_scale=dispatch_scale,
        setup_scale=setup_scale,
        max_units=max_units,
        wind_shift_step=wind_shift_step,
    )


@app.get("/api/operational/sensitivity")
def operational_sensitivity() -> dict[str, Any]:
    from mission01.scenario_evaluator import evaluate_operational_sensitivity

    return evaluate_operational_sensitivity()


@app.get("/api/operational/credibility")
def operational_credibility(road_tortuosity_factor: float = 1.35) -> dict[str, Any]:
    from mission01.scenario_evaluator import evaluate_operational_credibility_suite

    return evaluate_operational_credibility_suite(road_tortuosity_factor=road_tortuosity_factor)


@app.get("/api/benchmark/real-world")
def real_world_benchmark(spread_scale: float = 1.0) -> dict[str, Any]:
    from core.real_world_benchmark import run_real_world_benchmark

    return run_real_world_benchmark(spread_scale=spread_scale)
