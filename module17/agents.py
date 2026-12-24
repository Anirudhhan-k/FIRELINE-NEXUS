"""Specialized disaster intelligence agents with timeout, retry, and failure isolation."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import Any

import numpy as np

from emergency_response import DetectionSourceType, EmergencyResponseManager
from firms.geography import NILGIRIS_BOUNDS, haversine_km
from firms.global_monitoring import cluster_hotspots_to_incidents
from firms.storage import ObservationStore
from mission01.data_pipeline import build_mission01_environment
from module15 import Module15Engine
from module16 import DataProvenance, Module16RiskEngine
from synthetic_firms import BlackoutIntelligencePipeline

from .models import AgentOutput, AgentStatus, utc_now_iso


class BaseDisasterAgent:
    agent_id: str = "base"
    agent_name: str = "Base Agent"
    role: str = "base"
    dependencies: list[str] = []

    def __init__(self, *, timeout_s: float = 15.0, max_retries: int = 1) -> None:
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        raise NotImplementedError

    def run_with_recovery(self, context: dict[str, Any], upstream: dict[str, AgentOutput], *, wave: int) -> AgentOutput:
        started = utc_now_iso()
        t0 = time.perf_counter()
        last_err: str | None = None

        for attempt in range(1, self.max_retries + 2):
            try:
                with ThreadPoolExecutor(max_workers=1) as pool:
                    fut = pool.submit(self.execute, context, upstream)
                    out = fut.result(timeout=self.timeout_s)
                out.started_at_utc = started
                out.finished_at_utc = utc_now_iso()
                out.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                out.wave = wave
                out.attempts = attempt
                return out
            except FuturesTimeoutError:
                last_err = f"Timed out after {self.timeout_s}s"
                status = AgentStatus.TIMED_OUT
            except Exception as exc:
                last_err = str(exc)
                status = AgentStatus.FAILED

        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=status,
            confidence=0.0,
            uncertainty=1.0,
            provenance=DataProvenance.UNAVAILABLE.value,
            findings={},
            evidence=[],
            warnings=[f"Agent isolated after failure: {last_err}"],
            started_at_utc=started,
            finished_at_utc=utc_now_iso(),
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            wave=wave,
            attempts=self.max_retries + 1,
            error=last_err,
        )


class FireIntelligenceAgent(BaseDisasterAgent):
    agent_id = "fire_agent"
    agent_name = "Fire Reconstruction & Spread Agent"
    role = "Reconstructs active fire state and 30m/60m spread from BLACKOUT packets"
    dependencies = []

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        scen = str(context.get("scenario_id", "CAL01"))
        step = int(context.get("checkpoint_step", 6))
        root_dir = context.get("synthetic_root", "data/blackout_synthetic")
        pipe = BlackoutIntelligencePipeline()
        res = pipe.run_checkpoint(scen, step, root_dir=root_dir)
        max_p = float(np.max(res["reconstructed_prob_grid"]))
        mean_u = float(np.mean(res["uncertainty_grid"]))
        active_cells = int(np.count_nonzero(res["reconstructed_prob_grid"] >= 0.25))
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=AgentStatus.SUCCESS,
            confidence=round(max(0.15, 1.0 - mean_u), 3),
            uncertainty=round(mean_u, 3),
            provenance=DataProvenance.SIMULATED.value,
            findings={
                "scenario_id": scen,
                "checkpoint_step": step,
                "available_packets": res["available_packet_count"],
                "max_reconstructed_prob": round(max_p, 4),
                "max_forecast_30m_prob": round(float(np.max(res["forecast_30m_prob"])), 4),
                "max_forecast_60m_prob": round(float(np.max(res["forecast_60m_prob"])), 4),
                "active_reconstructed_cells": active_cells,
            },
            evidence=[f"Ingested {res['available_packet_count']} temporally-valid packets at T={step}."],
        )


class WeatherIntelligenceAgent(BaseDisasterAgent):
    agent_id = "weather_agent"
    agent_name = "Weather & Atmospheric Agent"
    role = "Evaluates temperature, humidity, wind speed, and drying conditions"
    dependencies = []

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        env = build_mission01_environment(context.get("data_dir", "output"))
        b = env.bundle
        temp = float(np.mean(b.temperature_c)) + float(context.get("temp_offset_c", 0.0))
        hum = float(np.clip(np.mean(b.humidity_pct) + float(context.get("humidity_offset_pct", 0.0)), 5.0, 98.0))
        wind = float(np.clip(np.mean(b.wind_speed_m_s) * float(context.get("wind_multiplier", 1.0)), 0.0, 40.0))
        danger = "HIGH" if (hum < 40.0 or wind > 7.0 or temp > 30.0) else "MODERATE"
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=AgentStatus.SUCCESS,
            confidence=0.82,
            uncertainty=0.18,
            provenance=DataProvenance.CACHED.value,
            findings={
                "mean_temperature_c": round(temp, 2),
                "mean_humidity_pct": round(hum, 2),
                "mean_wind_speed_ms": round(wind, 2),
                "weather_danger_level": danger,
            },
            evidence=[f"Temp={temp:.1f}C, RH={hum:.1f}%, Wind={wind:.1f} m/s."],
        )


class GISInfrastructureAgent(BaseDisasterAgent):
    agent_id = "gis_agent"
    agent_name = "GIS & Terrain Intelligence Agent"
    role = "Analyzes terrain slope, elevation, boundaries, and proximity to settlements"
    dependencies = []

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        env = build_mission01_environment(context.get("data_dir", "output"))
        b = env.bundle
        lat = float(context.get("incident_lat", 11.412))
        lon = float(context.get("incident_lon", 76.698))
        in_nilgiris = (
            NILGIRIS_BOUNDS["south"] <= lat <= NILGIRIS_BOUNDS["north"]
            and NILGIRIS_BOUNDS["west"] <= lon <= NILGIRIS_BOUNDS["east"]
        )
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=AgentStatus.SUCCESS,
            confidence=0.90,
            uncertainty=0.10,
            provenance=DataProvenance.CACHED.value,
            findings={
                "mean_slope_deg": round(float(np.mean(b.slope_deg)), 2),
                "max_slope_deg": round(float(np.max(b.slope_deg)), 2),
                "mean_elevation_m": round(float(np.mean(b.elevation_m)), 1),
                "within_nilgiris_bounds": in_nilgiris,
                "target_lat": lat,
                "target_lon": lon,
            },
            evidence=[f"64x64x100m grid CRS={b.grid.crs}, max_slope={float(np.max(b.slope_deg)):.1f} deg."],
        )


class SatelliteObservationAgent(BaseDisasterAgent):
    agent_id = "satellite_agent"
    agent_name = "Satellite FIRMS Observation Agent"
    role = "Inspects cached/live NASA FIRMS hotspots and source corroboration"
    dependencies = []

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        db_path = Path(context.get("firms_db_path", "data/firms_observations.sqlite3"))
        if not db_path.is_file():
            return AgentOutput(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                role=self.role,
                dependencies=list(self.dependencies),
                status=AgentStatus.DEGRADED,
                confidence=0.25,
                uncertainty=0.75,
                provenance=DataProvenance.UNAVAILABLE.value,
                findings={"observation_count": 0, "cluster_count": 0},
                warnings=["FIRMS SQLite store unavailable; zero cached observations does not prove zero fire."],
            )
        store = ObservationStore(db_path)
        try:
            rows = store.list_recent(limit=500)
        finally:
            store.close()
        clusters = cluster_hotspots_to_incidents(rows) if rows else []
        prov = DataProvenance.CACHED.value if rows else DataProvenance.UNAVAILABLE.value
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=AgentStatus.SUCCESS if rows else AgentStatus.DEGRADED,
            confidence=0.78 if rows else 0.30,
            uncertainty=0.22 if rows else 0.70,
            provenance=prov,
            findings={"observation_count": len(rows), "cluster_count": len(clusters)},
            evidence=[f"Loaded {len(rows)} cached FIRMS observations into {len(clusters)} clusters."],
            warnings=[] if rows else ["Empty FIRMS cache; not proof of zero wildfire."],
        )


class PredictiveRiskAgent(BaseDisasterAgent):
    agent_id = "risk_agent"
    agent_name = "Predictive Risk Intelligence Agent"
    role = "Computes multi-factor wildfire susceptibility and 24h-72h risk"
    dependencies = ["weather_agent", "gis_agent", "satellite_agent"]

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        m16 = Module16RiskEngine(
            data_dir=context.get("data_dir", "output"),
            firms_db_path=context.get("firms_db_path", "data/firms_observations.sqlite3"),
        )
        res = m16.assess_risk(
            temp_offset_c=float(context.get("temp_offset_c", 0.0)),
            humidity_offset_pct=float(context.get("humidity_offset_pct", 0.0)),
            wind_multiplier=float(context.get("wind_multiplier", 1.0)),
        )
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=AgentStatus.SUCCESS,
            confidence=round(1.0 - float(res["mean_uncertainty"]), 3),
            uncertainty=float(res["mean_uncertainty"]),
            provenance=DataProvenance.ESTIMATED.value,
            findings={
                "mean_risk_score": res["mean_risk_score"],
                "max_risk_score": res["max_risk_score"],
                "risk_class_distribution": res["risk_class_distribution"],
                "top_zone": res["high_risk_zones"][0] if res["high_risk_zones"] else None,
            },
            evidence=[f"Mean risk={res['mean_risk_score']}, Max risk={res['max_risk_score']}."],
        )


class EmergencyResponseAgent(BaseDisasterAgent):
    agent_id = "response_agent"
    agent_name = "Emergency Response Planning Agent"
    role = "Prepares human-authorized incident response & vehicle staging plan"
    dependencies = ["fire_agent", "gis_agent"]

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        mgr: EmergencyResponseManager = context["emergency_manager"]
        fire_out = upstream.get("fire_agent")
        fire_prob = float(fire_out.findings.get("max_reconstructed_prob", 0.65)) if fire_out and fire_out.findings else 0.65
        lat = float(context.get("incident_lat", 11.412))
        lon = float(context.get("incident_lon", 76.698))

        reg = mgr.register_detection(
            latitude=lat,
            longitude=lon,
            detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
            observation_confidence=float(fire_out.confidence if fire_out else 0.7),
            fire_probability=max(0.2, fire_prob),
            estimated_affected_area_ha=6.0,
            estimated_perimeter_m=1200.0,
            fire_intensity=70.0,
            is_synthetic=True,
            notes="Module 17 multi-agent coordination registration",
        )
        inc_id = reg["incident"]["incident_id"]
        plan = mgr.build_response_plan(inc_id)
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=AgentStatus.SUCCESS,
            confidence=0.80,
            uncertainty=0.20,
            provenance=DataProvenance.SIMULATED.value,
            findings={
                "incident_id": inc_id,
                "selected_vehicle_id": plan["selected_vehicle"]["agent_id"] if plan["selected_vehicle"] else None,
                "staging_human_review_required": plan["staging_location"]["human_review_required"],
                "water_deficit_liters": plan["water_plan"].get("water_deficit_liters"),
                "requires_human_approval": True,
            },
            evidence=[f"Prepared response plan for {inc_id}; real dispatch blocked pending operator approval."],
        )


class ResourceOptimizationAgent(BaseDisasterAgent):
    agent_id = "resource_opt_agent"
    agent_name = "Resource Optimization Agent"
    role = "Runs Module 15 multi-scenario optimization over active incidents"
    dependencies = ["response_agent", "risk_agent"]

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        mgr: EmergencyResponseManager = context["emergency_manager"]
        resp = upstream.get("response_agent")
        inc_id = resp.findings.get("incident_id") if resp and resp.findings else None
        if not inc_id:
            raise ValueError("Missing incident_id from response_agent")
        m15 = Module15Engine(mgr)
        opt = m15.optimize_multi_scenario([inc_id])
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=AgentStatus.SUCCESS,
            confidence=0.78,
            uncertainty=0.22,
            provenance=DataProvenance.SIMULATED.value,
            findings={
                "scenario_count": len(opt["scenarios"]),
                "scenarios": opt["scenarios"],
                "requires_human_approval": True,
            },
            evidence=[f"Evaluated {len(opt['scenarios'])} multi-scenario optimization objectives for {inc_id}."],
        )


class EvacuationIntelligenceAgent(BaseDisasterAgent):
    agent_id = "evacuation_agent"
    agent_name = "Evacuation Intelligence Agent"
    role = "Assesses exposed population zones and evacuation corridor safety"
    dependencies = ["response_agent", "gis_agent", "weather_agent"]

    def execute(self, context: dict[str, Any], upstream: dict[str, AgentOutput]) -> AgentOutput:
        mgr: EmergencyResponseManager = context["emergency_manager"]
        resp = upstream.get("response_agent")
        inc_id = resp.findings.get("incident_id") if resp and resp.findings else None
        if not inc_id:
            raise ValueError("Missing incident_id from response_agent")
        m15 = Module15Engine(mgr)
        evac = m15.plan_evacuation_corridors(inc_id)
        blocked = [c for c in evac["corridors"] if c["route_status"] == "BLOCKED_OR_UNSAFE"]
        return AgentOutput(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            role=self.role,
            dependencies=list(self.dependencies),
            status=AgentStatus.SUCCESS,
            confidence=0.72,
            uncertainty=0.28,
            provenance=DataProvenance.ESTIMATED.value,
            findings={
                "corridor_count": len(evac["corridors"]),
                "blocked_or_unsafe_count": len(blocked),
                "corridors": evac["corridors"],
            },
            evidence=[f"Evaluated {len(evac['corridors'])} evacuation corridors ({len(blocked)} blocked/unsafe)."],
        )
