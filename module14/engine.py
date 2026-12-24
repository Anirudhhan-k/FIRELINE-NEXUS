from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .alerts import build_alerts
from .config import Module14Config
from .data_loader import Module14InputError, freshness, load_csv, load_geojson, load_json, load_optional_records
from .evacuation import assess_evacuation
from .impact_forecasting import build_impact_forecast
from .infrastructure import exposure_records
from .models import Module14Result
from .resources import allocate_resources


class Module14Engine:
    """Deterministic decision-support orchestration over Modules 11-13 outputs."""

    def __init__(self, config: Module14Config | None = None):
        self.config = config or Module14Config()
        self.config.resolved_output_dir.mkdir(parents=True, exist_ok=True)

    def _scenario_outputs(self) -> dict[str, dict[str, Any]]:
        root = self.config.resolved_module13_dir
        aggregate = load_json(root / "scenario_comparison.json")
        if not isinstance(aggregate, dict) or not isinstance(aggregate.get("scenarios"), dict):
            raise Module14InputError("Module 13 scenario_comparison.json has no scenarios mapping")
        output: dict[str, dict[str, Any]] = {}
        for name in aggregate["scenarios"]:
            scenario_dir = root / f"scenario_{name}"
            summary = load_json(scenario_dir / "simulation_summary.json", required=False) or aggregate["scenarios"][name]
            timeline = load_csv(scenario_dir / "simulation_timeline.csv", required=False)
            state = load_csv(scenario_dir / "fire_state_grid.csv", required=False)
            if timeline.empty and name == "baseline":
                timeline = load_csv(root / "simulation_timeline.csv", required=False)
            if state.empty and name == "baseline":
                state = load_csv(root / "fire_state_grid.csv", required=False)
            output[name] = {"summary": summary, "timeline": timeline, "state_grid": state}
        return output

    def _perimeter(self) -> dict[str, Any]:
        root = self.config.resolved_module13_dir
        data = load_geojson(root / "fire_perimeter.geojson", required=False)
        if data is not None:
            return data
        for scenario in sorted(root.glob("scenario_*/fire_perimeter.geojson")):
            data = load_geojson(scenario, required=False)
            if data is not None:
                return data
        return {"type": "FeatureCollection", "features": []}

    def _optional_records(self, stem: str) -> list[dict[str, Any]]:
        directory = self.config.resolved_input_dir
        for suffix in (".csv", ".geojson", ".json"):
            path = directory / f"{stem}{suffix}"
            if path.exists():
                return load_optional_records(path)
        return []

    def _firms_count(self) -> int:
        try:
            from firms import ObservationStore
            store_path = self.config.project_root / "data" / "firms_observations.sqlite3"
            if not store_path.is_file():
                return 0
            store = ObservationStore(store_path)
            count = store.count()
            store.close()
            return count
        except Exception:
            return 0

    def analyze(self) -> Module14Result:
        scenarios = self._scenario_outputs()
        perimeter = self._perimeter()
        infrastructure_records = self._optional_records("infrastructure")
        settlement_records = self._optional_records("settlements")
        roads = self._optional_records("roads")
        resources = self._optional_records("resources")

        infrastructure, invalid_infrastructure = exposure_records(infrastructure_records, perimeter, self.config, "infrastructure")
        settlement, invalid_settlements = exposure_records(settlement_records, perimeter, self.config, "settlement")
        road_rows, invalid_roads = assess_evacuation(roads, perimeter, self.config)
        impact = build_impact_forecast(scenarios, self.config)
        demands = [{**row, "demand_id": row["record_id"], "priority_score": 2 if row["exposure_category"] == "critical_proximity" else 1,
                    "demand": 1.0} for row in infrastructure + settlement if row["exposure_category"] != "outside_screening_band"]
        allocation, unmet = allocate_resources(resources, demands)
        alerts = build_alerts(infrastructure, road_rows, impact, provenance="Modules 11-13 and optional Module 14 inputs")
        max_burned = max((int(row.get("burned_cells", 0)) for row in impact), default=0)
        decisions = {
            "threat_zones": sorted(infrastructure + settlement, key=lambda x: x["distance_to_simulated_perimeter_m"]),
            "priority_settlements": sorted(settlement, key=lambda x: x["distance_to_simulated_perimeter_m"]),
            "infrastructure_requiring_attention": [x for x in infrastructure if x["exposure_category"] != "outside_screening_band"],
            "resource_allocations": allocation,
            "unmet_resource_demand": unmet,
            "explanations": ["Rankings are deterministic distance/proximity screening results over Module 13 simulated perimeter outputs.",
                             "No record is labelled damaged, safe, or confirmed solely from simulation proximity."],
        }
        overview = {
            "module": 14, "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "data_provenance": ["Module 11 FIRMS store", "Module 12 dynamic risk outputs", "Module 13 simulation outputs", "optional Module 14 datasets"],
            "module11_satellite_observation_count": self._firms_count(),
            "scenario_count": len(scenarios), "total_exposed_infrastructure": len(decisions["infrastructure_requiring_attention"]),
            "potentially_affected_settlements": len([x for x in settlement if x["exposure_category"] != "outside_screening_band"]),
            "high_priority_threat_zones": len(decisions["threat_zones"]), "active_alerts": len(alerts),
            "maximum_simulated_burned_cells": max_burned,
            "module13_freshness": freshness(next((data.get("summary", {}).get("simulation_timestamp_utc")
                                                   for data in scenarios.values() if isinstance(data.get("summary"), dict)), None),
                                             self.config.stale_after_seconds),
            "module12_freshness": self._module12_freshness(),
            "invalid_input_counts": {"infrastructure": invalid_infrastructure, "settlements": invalid_settlements, "roads": invalid_roads},
            "population_status": "not_available_without_optional settlements population field",
            "relative_risk_status": "Module 12 remains experimental relative risk, not ignition probability",
            "limitations": list(self.config.assumptions),
        }
        result = Module14Result(overview, infrastructure, impact, settlement, road_rows, allocation + unmet, alerts, decisions)
        self._write_outputs(result, scenarios)
        return result

    def _module12_freshness(self) -> dict[str, Any]:
        data = load_json(self.config.resolved_module12_dir / "risk_analysis.json", required=False)
        timestamp = data.get("timestamp_utc") if isinstance(data, dict) else None
        return freshness(timestamp, self.config.stale_after_seconds)

    def _write_outputs(self, result: Module14Result, scenarios: dict[str, dict[str, Any]]) -> None:
        root = self.config.resolved_output_dir
        self._write_csv(root / "infrastructure_exposure.csv", result.infrastructure,
                        ["record_id", "name", "kind", "latitude", "longitude", "distance_to_simulated_perimeter_m",
                         "exposure_category", "source", "confidence", "exposure_status"])
        self._write_csv(root / "impact_forecast.csv", result.impact_forecast,
                        ["scenario", "horizon_seconds", "supported_by_simulation", "simulation_time_seconds",
                         "burned_area_ha", "burned_cells", "spread_rate_m2_s", "potentially_affected_grid_cells",
                         "uncertainty", "provenance", "disclaimer"])
        self._write_csv(root / "settlement_risk.csv", result.settlement_risk,
                        ["record_id", "name", "kind", "latitude", "longitude", "distance_to_simulated_perimeter_m",
                         "exposure_category", "source", "confidence", "exposure_status"])
        self._write_csv(root / "evacuation_priorities.csv", result.evacuation,
                        ["record_id", "name", "kind", "latitude", "longitude", "distance_to_simulated_perimeter_m",
                         "exposure_category", "route_assessment", "recommendation", "source"])
        self._write_csv(root / "resource_allocation.csv", result.resources,
                        ["demand_id", "resource_id", "allocated_capacity", "unmet_capacity", "selection_reason", "reason"])
        (root / "alerts.json").write_text(json.dumps(result.alerts, indent=2, default=str), encoding="utf-8")
        (root / "decision_report.json").write_text(json.dumps(result.decisions, indent=2, default=str), encoding="utf-8")
        (root / "module14_summary.json").write_text(json.dumps(result.overview, indent=2, default=str), encoding="utf-8")
        (root / "module14_metadata.json").write_text(json.dumps({"module": 14, "generated_at_utc": result.overview["generated_at_utc"],
            "scenario_names": sorted(scenarios), "config": asdict(self.config), "forecast_scope": "supported Module 13 durations only"}, indent=2, default=str), encoding="utf-8")
        features = [{"type": "Feature", "properties": row, "geometry": {"type": "Point", "coordinates": [row["longitude"], row["latitude"]]}}
                    for row in result.decisions["threat_zones"] if row.get("latitude") is not None]
        (root / "threat_zones.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": features}, indent=2, default=str), encoding="utf-8")

    @staticmethod
    def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
        frame = pd.DataFrame(rows)
        for column in columns:
            if column not in frame:
                frame[column] = None
        extras = [column for column in frame.columns if column not in columns]
        frame[columns + extras].to_csv(path, index=False)

    def health(self) -> dict[str, Any]:
        root = self.config.resolved_module13_dir
        required = [root / "scenario_comparison.json"]
        available = [path.is_file() for path in required]
        return {"status": "ok" if all(available) else "degraded", "module": 14,
                "module13_comparison_available": all(available), "module13_dir": str(root),
                "module12_dir": str(self.config.resolved_module12_dir), "optional_input_dir": str(self.config.resolved_input_dir)}
