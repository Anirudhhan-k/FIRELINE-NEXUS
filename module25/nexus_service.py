"""Module 25 — FIRELINE NEXUS navigation, module dependency graph, coverage matrix & global search."""

from __future__ import annotations

from typing import Any

from emergency_response import NILGIRIS_WATER_SOURCES, get_emergency_response_manager
from firms.geography import REGION_BOUNDS
from module20 import CRITICAL_INFRASTRUCTURE_CATALOG, POPULATION_SETTLEMENTS
from module22 import list_registered_models
from module24 import MODULE_INVENTORY

NEXUS_NAVIGATION_GROUPS: dict[str, list[dict[str, str]]] = {
    "COMMAND": [
        {"id": "mission_control", "label": "Mission Control", "modules": "M24, M11, M16, M23"},
        {"id": "ecosystem_hub", "label": "Autonomous Ecosystem Hub (M40)", "modules": "M01-M40"},
        {"id": "command_control", "label": "Command & Control (C2)", "modules": "M31, M28-M30"},
        {"id": "field_intelligence", "label": "Field Intelligence & SA", "modules": "M32, M11, M30-M31"},
        {"id": "early_warning", "label": "Early Warning Center", "modules": "M28, M11, M27"},
        {"id": "global_overview", "label": "Global Overview", "modules": "M11, M19, M26"},
        {"id": "incident_center", "label": "Incident Center", "modules": "ER, M15, M20"},
    ],
    "INTELLIGENCE": [
        {"id": "live_map", "label": "Live Intelligence Map", "modules": "M11, M24"},
        {"id": "satellite_intel", "label": "Satellite Monitoring", "modules": "M11, M19"},
        {"id": "aerial_sat_center", "label": "Satellite & Aerial: Observation & Thermal", "modules": "M34, M19, M11"},
        {"id": "aerial_drone_ai", "label": "Satellite & Aerial: Drone & AI Detection", "modules": "M34, M32"},
        {"id": "aerial_change_perim", "label": "Satellite & Aerial: Change & Perimeters", "modules": "M34, M19, M33"},
        {"id": "aerial_fusion_health", "label": "Satellite & Aerial: Fusion & Health", "modules": "M34, M19"},
        {"id": "env_terrain", "label": "Environmental & Terrain", "modules": "M12, M18"},
        {"id": "risk_forecast", "label": "Wildfire Risk & Forecast", "modules": "M16"},
    ],
    "SIMULATION": [
        {"id": "sim_lab", "label": "Fire Simulation Lab", "modules": "M12, M21"},
        {"id": "blackout_lab", "label": "BLACKOUT Partial Observability", "modules": "M14"},
        {"id": "digital_twin_3d", "label": "3D Digital Twin", "modules": "M18"},
        {"id": "twin_3d_explorer", "label": "Geospatial Twin: 3D Terrain & Wildfire", "modules": "M33, M18, M12"},
        {"id": "twin_geo_intel", "label": "Geospatial Twin: Vegetation & Fuel Map", "modules": "M33, M18, M19"},
        {"id": "twin_infra_exposure", "label": "Geospatial Twin: Infrastructure Exposure & Risk", "modules": "M33, M20"},
        {"id": "twin_profile_history", "label": "Geospatial Twin: Elevation Profile & Export", "modules": "M33, M11, M14"},
    ],
    "OPERATIONS": [
        {"id": "emergency_ops", "label": "Emergency Operations", "modules": "ER, M15"},
        {"id": "resource_deployment", "label": "Resource Deployment Center", "modules": "M30, ER, M15"},
        {"id": "evacuation_safety", "label": "Evacuation & Community Safety", "modules": "M29, M15, M20"},
        {"id": "population_infra", "label": "Population & Infrastructure", "modules": "M20"},
        {"id": "infra_protection_center", "label": "Critical Infrastructure Protection", "modules": "M36, M20, M33, M35"},
        {"id": "multi_agency_ops", "label": "Multi-Agency Operations & Comms", "modules": "M37, M31, M30, M36"},
    ],
    "SCIENTIFIC ANALYSIS": [
        {"id": "validation_xai", "label": "Model Validation & XAI", "modules": "M22"},
        {"id": "uq_ensemble_lab", "label": "Uncertainty: Ensemble & Spatial UQ", "modules": "M35, M21, M12"},
        {"id": "uq_sensitivity_bench", "label": "Uncertainty: Sensitivity & Benchmarks", "modules": "M35, M22, M33"},
        {"id": "post_fire_recovery", "label": "Post-Fire Recovery Intelligence", "modules": "M38, M19, M33, M36"},
        {"id": "multi_agent", "label": "Multi-Agent Intelligence", "modules": "M17"},
    ],
    "SYSTEM": [
        {"id": "module_explorer", "label": "Module Explorer (M1-M24)", "modules": "M01-M24"},
        {"id": "system_health", "label": "System Health & Security", "modules": "M23"},
        {"id": "security_readiness", "label": "Platform Security & Readiness", "modules": "M39, M23, M34"},
        {"id": "legacy_dashboard", "label": "Legacy Dashboard (M24)", "modules": "M24"},
    ],
}

MODULE_DEPENDENCY_EDGES: list[dict[str, str]] = [
    {"source": "M11 (NASA FIRMS)", "target": "M19 (Satellite Fusion)", "data": "Active fire hotspots & history"},
    {"source": "M12 (Mission 01 Env)", "target": "M16 (Risk Intelligence)", "data": "64x64 terrain, fuel & weather"},
    {"source": "M12 (Mission 01 Env)", "target": "M18 (3D Digital Twin)", "data": "EPSG:32643 DEM & Member 2 CA"},
    {"source": "M12 (Mission 01 Env)", "target": "M21 (Scenario Lab)", "data": "Monte Carlo & Pareto physics"},
    {"source": "M14 (BLACKOUT)", "target": "M17 (Multi-Agent DAG)", "data": "Reconstructed state & 30m/60m spread"},
    {"source": "M16 (Risk)", "target": "M22 (Validation & XAI)", "data": "CAL01 features & probabilities"},
    {"source": "M15 (Optimization)", "target": "M20 (Pop & Infra)", "data": "Evacuation corridors & safety"},
    {"source": "M15/M20/M23", "target": "M24 (Command Center)", "data": "Unified operational state & RBAC"},
]


def get_nexus_navigation() -> dict[str, Any]:
    return {
        "brand": "FIRELINE NEXUS",
        "groups": NEXUS_NAVIGATION_GROUPS,
        "module_count": len(MODULE_INVENTORY),
        "dependencies": MODULE_DEPENDENCY_EDGES,
    }


def global_nexus_search(query: str, *, limit: int = 20) -> dict[str, Any]:
    """Search across modules, regions, settlements, infrastructure, models, and active incidents."""
    q = query.strip().lower()
    if not q:
        return {"query": query, "count": 0, "results": []}

    results: list[dict[str, Any]] = []

    for mod in MODULE_INVENTORY:
        if q in mod["module"].lower() or q in mod["name"].lower() or q in mod["package"].lower():
            results.append(
                {
                    "category": "Module",
                    "id": mod["module"],
                    "title": f"{mod['module']} — {mod['name']}",
                    "target_page": "module_explorer",
                    "detail": mod["status"],
                }
            )

    for reg_name in REGION_BOUNDS:
        if q in reg_name.lower():
            results.append(
                {
                    "category": "Region",
                    "id": reg_name,
                    "title": reg_name,
                    "target_page": "live_map",
                    "detail": str(REGION_BOUNDS[reg_name]),
                }
            )

    for s in POPULATION_SETTLEMENTS:
        if q in s["name"].lower() or q in s["taluk"].lower():
            results.append(
                {
                    "category": "Settlement",
                    "id": s["settlement_id"],
                    "title": s["name"],
                    "target_page": "population_infra",
                    "detail": f"Census {s['census_year']}: {s['census_population']}",
                }
            )

    for fac in CRITICAL_INFRASTRUCTURE_CATALOG:
        if q in fac["name"].lower() or q in fac["category"].lower():
            results.append(
                {
                    "category": "Infrastructure",
                    "id": fac["facility_id"],
                    "title": fac["name"],
                    "target_page": "population_infra",
                    "detail": fac["category"],
                }
            )

    for ws in NILGIRIS_WATER_SOURCES:
        if q in ws["name"].lower():
            results.append(
                {
                    "category": "Water Source",
                    "id": ws["source_id"],
                    "title": ws["name"],
                    "target_page": "emergency_ops",
                    "detail": f"({ws['latitude']}, {ws['longitude']})",
                }
            )

    for m in list_registered_models():
        if q in m["model_id"].lower() or q in m["model_type"].lower():
            results.append(
                {
                    "category": "Model",
                    "id": m["model_id"],
                    "title": m["model_id"],
                    "target_page": "validation_xai",
                    "detail": m["validation_status"],
                }
            )

    for inc in get_emergency_response_manager().list_incidents():
        if q in inc["incident_id"].lower() or q in inc["incident_severity"].lower():
            results.append(
                {
                    "category": "Incident",
                    "id": inc["incident_id"],
                    "title": f"{inc['incident_id']} ({inc['incident_severity']})",
                    "target_page": "incident_center",
                    "detail": inc["verification_status"],
                }
            )

    return {"query": query, "count": len(results[:limit]), "results": results[:limit]}
