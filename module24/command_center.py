"""Module 24 — The Unified FIRELINE Command Center orchestration & module inventory."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from emergency_response import DetectionSourceType, EmergencyResponseManager, get_emergency_response_manager
from firms.config import FIRMSConfig
from firms.storage import ObservationStore
from mission01.data_pipeline import build_mission01_environment
from module16 import get_module16_engine
from module18 import Module18DigitalTwin, query_elevation_cell
from module20 import Module20ProtectionEngine
from module22 import get_module22_engine, list_registered_models
from module23 import get_api_metrics, get_security_manager, get_system_health


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


MODULE_INVENTORY: list[dict[str, Any]] = [
    {"module": "M01-M10", "name": "Core Physics, Terrain, Weather, Fuel & Member 1-4", "package": "core/, integration/, THE_FIRELINE_MEMBER4/", "api": "/api/integrated/*", "status": "IMPLEMENTED", "validation": "Unit & Integration Tested"},
    {"module": "M11", "name": "NASA FIRMS Live Ingestion & SQLite Store", "package": "firms/", "api": "/api/firms/*", "status": "IMPLEMENTED", "validation": "Mocked & Offline Tested"},
    {"module": "M12", "name": "Mission 01 64x64x100m Benchmark & MILP Coordination", "package": "mission01/", "api": "/api/mission01/evaluate", "status": "IMPLEMENTED", "validation": "Benchmarked"},
    {"module": "M13", "name": "Unified Simulation & Provenance Pipeline", "package": "module13/", "api": "/api/v13/*", "status": "IMPLEMENTED", "validation": "Unit Tested"},
    {"module": "M14", "name": "Synthetic Multi-Source Satellite & BLACKOUT Blind Eval", "package": "module14/, synthetic_firms/", "api": "/api/synthetic-firms/*", "status": "IMPLEMENTED", "validation": "24-Point Validated"},
    {"module": "M15", "name": "Emergency Response Optimization & Evacuation", "package": "module15/, emergency_response/", "api": "/api/v15/*, /api/dispatch/*", "status": "IMPLEMENTED", "validation": "Unit & API Tested"},
    {"module": "M16", "name": "Predictive Risk Intelligence (24h/48h/72h)", "package": "module16/", "api": "/api/v16/*", "status": "IMPLEMENTED", "validation": "Temporal/Spatial Backtested"},
    {"module": "M17", "name": "Multi-Agent Disaster Intelligence (8-Agent DAG)", "package": "module17/", "api": "/api/v17/*", "status": "IMPLEMENTED", "validation": "Parallel & Recovery Tested"},
    {"module": "M18", "name": "3D Digital Twin & Advanced Terrain Simulation", "package": "module18/", "api": "/api/v18/*", "status": "IMPLEMENTED", "validation": "Geometry & Timeline Tested"},
    {"module": "M19", "name": "Advanced Satellite Intelligence & dNBR Burn Area", "package": "module19/", "api": "/api/v19/*", "status": "IMPLEMENTED", "validation": "Spectral & Fusion Tested"},
    {"module": "M20", "name": "Population & Critical Infrastructure Protection", "package": "module20/", "api": "/api/v20/*", "status": "IMPLEMENTED", "validation": "Exposure & Vuln Tested"},
    {"module": "M21", "name": "Autonomous Scenario Laboratory & Pareto Lab", "package": "module21/", "api": "/api/v21/*", "status": "IMPLEMENTED", "validation": "Monte Carlo & Pareto Tested"},
    {"module": "M22", "name": "Explainable AI, Calibration & Model Drift", "package": "module22/", "api": "/api/v22/*", "status": "IMPLEMENTED", "validation": "Calibrated & PSI Tested"},
    {"module": "M23", "name": "Production Security, RBAC, Backup & Deployment", "package": "module23/", "api": "/api/v23/*", "status": "IMPLEMENTED", "validation": "Security & Backup Tested"},
    {"module": "M24", "name": "Unified FIRELINE Command Center", "package": "module24/", "api": "/api/v24/*", "status": "IMPLEMENTED", "validation": "E2E Nilgiris & Regression Tested"},
]


class UnifiedCommandCenter:
    """Integrates Modules 1-23 into a unified operational overview, grid inspector & E2E demo."""

    def __init__(
        self,
        *,
        data_dir: str = "output",
        firms_db_path: str | Path = "data/firms_observations.sqlite3",
    ) -> None:
        self.data_dir = str(data_dir)
        self.firms_db_path = Path(firms_db_path)

    def get_module_inventory(self) -> list[dict[str, Any]]:
        return [dict(item) for item in MODULE_INVENTORY]

    def get_operational_overview(self) -> dict[str, Any]:
        er_mgr = get_emergency_response_manager()
        m16 = get_module16_engine()
        health = get_system_health(db_path=self.firms_db_path, metrics=get_api_metrics())
        sec_stats = get_security_manager().summary_stats()

        obs_count = 0
        last_fetch = None
        firms_state = "UNAVAILABLE"
        if self.firms_db_path.is_file():
            store = ObservationStore(self.firms_db_path)
            try:
                st = store.last_ingestion_status()
                obs_count = int(st.get("observation_count", 0))
                last_fetch = st.get("last_fetched_at_utc")
                firms_state = "CACHED-SIMULATED" if obs_count > 0 else ("UNAVAILABLE" if not FIRMSConfig.from_env().configured else "NO_ACTIVE_DETECTIONS")
            finally:
                store.close()

        risk_summary = m16.assess_risk()
        dist = risk_summary["risk_class_distribution"]
        high_risk_cells = int(dist.get("HIGH", 0) + dist.get("VERY_HIGH", 0) + dist.get("EXTREME", 0))

        return {
            "generated_at_utc": _utc_now_iso(),
            "operational_overview": {
                "active_incidents": len(er_mgr.list_incidents()),
                "cached_satellite_detections": obs_count,
                "high_risk_grid_cells": high_risk_cells,
                "mean_risk_score": risk_summary["mean_risk_score"],
                "available_simulated_vehicles": len([v for v in er_mgr.list_vehicles() if v["availability"] == "available"]),
                "registered_models": len(list_registered_models()),
                "last_firms_refresh_utc": last_fetch,
            },
            "source_status_labels": {
                "firms_observations": firms_state,
                "terrain_and_environment": "CACHED-SIMULATED",
                "emergency_fleet": "CACHED-SIMULATED",
                "fire_simulation": "CACHED-SIMULATED",
            },
            "system_health": health,
            "security_summary": sec_stats,
            "module_count": len(MODULE_INVENTORY),
        }

    def inspect_grid_cell(self, row: int, col: int) -> dict[str, Any]:
        """Inspect a single cell in the 64x64x100m Nilgiris environmental & risk grid."""
        if not (0 <= row < 64 and 0 <= col < 64):
            raise ValueError("row and col must be in [0, 63]")
        env = build_mission01_environment(self.data_dir)
        b = env.bundle
        terrain_cell = query_elevation_cell(row, col, data_dir=self.data_dir)
        risk = get_module16_engine().assess_risk()

        return {
            "grid_spec": {"rows": 64, "cols": 64, "resolution_m": 100.0, "crs": b.grid.crs},
            "cell": {
                **terrain_cell,
                "veg_code": int(b.veg_code_m1[row, col]),
                "is_burnable": bool(b.is_burnable[row, col]),
                "fuel_load_kg_m2": round(float(b.fuel_load_kg_m2[row, col]), 3),
                "fuel_moisture": round(float(b.fuel_moisture[row, col]), 3),
                "temperature_c": round(float(b.temperature_c[row, col]), 2),
                "humidity_pct": round(float(b.humidity_pct[row, col]), 2),
                "wind_speed_m_s": round(float(b.wind_speed_m_s[row, col]), 2),
                "risk_score": round(float(risk["susceptibility_grid"][row, col]), 4),
                "risk_class": str(risk["risk_class_grid"][row, col]),
                "provenance": "CACHED-SIMULATED",
            },
        }

    def run_nilgiris_e2e_demo(self, *, steps: int = 4, seed: int = 42) -> dict[str, Any]:
        """Execute the 13-step end-to-end Nilgiris demonstration across Modules 1-23."""
        cell = self.inspect_grid_cell(30, 30)["cell"]
        risk = get_module16_engine().assess_risk()
        twin_sim = Module18DigitalTwin(self.data_dir).simulate_fire_timeline(steps=steps)
        val = get_module22_engine().evaluate_probabilistic_model(seed=seed)

        demo_mgr = EmergencyResponseManager()
        reg = demo_mgr.register_detection(
            latitude=cell["latitude"],
            longitude=cell["longitude"],
            detection_source=DetectionSourceType.RECONSTRUCTED_FIRE_STATE,
            observation_confidence=0.84,
            fire_probability=max(0.5, float(cell["risk_score"])),
            estimated_affected_area_ha=float(twin_sim["frames"][-1]["burned_area_ha"]),
            estimated_perimeter_m=1400.0,
            fire_intensity=72.0,
            is_synthetic=True,
            notes="Module 24 End-to-End Nilgiris Demonstration",
        )
        inc_id = reg["incident"]["incident_id"]
        prot = Module20ProtectionEngine(demo_mgr, self.data_dir).get_protection_summary(inc_id)
        plan = demo_mgr.build_response_plan(inc_id)

        return {
            "demonstration_id": f"DEMO-NILGIRIS-{seed}",
            "classification": "DEMONSTRATION_SIMULATED_AND_CACHED",
            "is_live_operational_deployment": False,
            "requires_human_authorization": True,
            "grid_cell_inspected": cell,
            "risk_overview": {
                "mean_risk_score": risk["mean_risk_score"],
                "max_risk_score": risk["max_risk_score"],
                "risk_class_distribution": risk["risk_class_distribution"],
            },
            "simulation_summary": {
                "steps": steps,
                "final_burned_area_ha": twin_sim["frames"][-1]["burned_area_ha"],
                "physics_engine": twin_sim["physics_engine"],
            },
            "validation_summary": {
                "available": val.get("available", False),
                "calibrated_roc_auc": val.get("calibrated_rf", {}).get("roc_auc") if val.get("available") else None,
                "calibrated_brier": val.get("calibrated_rf", {}).get("brier_score") if val.get("available") else None,
            },
            "emergency_and_protection": {
                "incident_id": inc_id,
                "selected_vehicle": plan["selected_vehicle"]["agent_id"] if plan["selected_vehicle"] else None,
                "estimated_exposed_population": prot["estimated_total_exposed_population"],
                "automated_public_evacuation_disabled": prot["automated_public_evacuation_disabled"],
            },
            "executed_at_utc": _utc_now_iso(),
        }
