"""Module 18 — 3D Digital Twin orchestrating DEM, vegetation, weather, fire timeline & infrastructure."""

from __future__ import annotations

from typing import Any

import numpy as np

from emergency_response import NILGIRIS_WATER_SOURCES, get_emergency_response_manager
from integration.fire_adapter import create_member2_controller
from mission01.data_pipeline import build_mission01_environment
from module15 import POPULATION_INFRASTRUCTURE_CATALOG
from module16.models import DataProvenance
from synthetic_firms.wildfire_truth import grid_cell_lat_lon

from .terrain import build_3d_terrain_mesh


class Module18DigitalTwin:
    """Integrates Member 1/Mission 01 DEM & weather, Member 2 physics, and infrastructure in 3D."""

    def __init__(self, data_dir: str = "output") -> None:
        self.data_dir = str(data_dir)
        self._cache: dict[tuple[int, float], dict[str, Any]] = {}

    def get_terrain(self, *, stride: int = 1, exaggeration: float = 2.0) -> dict[str, Any]:
        key = (int(stride), round(float(exaggeration), 2))
        if key not in self._cache:
            self._cache[key] = build_3d_terrain_mesh(
                self.data_dir, downsample_stride=stride, exaggeration=exaggeration
            )
        return self._cache[key]

    def get_vegetation_layer(self, *, stride: int = 1) -> dict[str, Any]:
        env = build_mission01_environment(self.data_dir)
        b = env.bundle
        sl = slice(None, None, max(1, int(stride)))
        return {
            "veg_code": b.veg_code_m1[sl, sl],
            "fuel_load_kg_m2": b.fuel_load_kg_m2[sl, sl],
            "fuel_density_norm": b.fuel_density_norm[sl, sl],
            "fuel_moisture": b.fuel_moisture[sl, sl],
            "provenance": {
                "vegetation_classification": DataProvenance.CACHED.value,
                "fuel_load_and_moisture": DataProvenance.ESTIMATED.value,
            },
        }

    def get_weather_layer(self, *, stride: int = 1) -> dict[str, Any]:
        env = build_mission01_environment(self.data_dir)
        b = env.bundle
        sl = slice(None, None, max(1, int(stride)))
        return {
            "temperature_c": b.temperature_c[sl, sl],
            "humidity_pct": b.humidity_pct[sl, sl],
            "wind_speed_m_s": b.wind_speed_m_s[sl, sl],
            "wind_direction_ccw_east_toward": b.wind_direction_ccw_east_toward[sl, sl],
            "mean_temperature_c": round(float(np.mean(b.temperature_c)), 2),
            "mean_humidity_pct": round(float(np.mean(b.humidity_pct)), 2),
            "mean_wind_speed_m_s": round(float(np.mean(b.wind_speed_m_s)), 2),
            "provenance": DataProvenance.CACHED.value,
        }

    def get_infrastructure_layer(self) -> dict[str, Any]:
        vehicles = get_emergency_response_manager().list_vehicles()
        return {
            "settlements_and_infrastructure": POPULATION_INFRASTRUCTURE_CATALOG,
            "water_sources": NILGIRIS_WATER_SOURCES,
            "emergency_vehicles": vehicles,
            "hospitals_and_buildings": {
                "status": DataProvenance.UNKNOWN.value,
                "note": "Detailed building footprints and hospital bed counts are not bundled; marked UNKNOWN.",
            },
            "provenance": {
                "settlements": DataProvenance.ESTIMATED.value,
                "water_sources": DataProvenance.CACHED.value,
                "emergency_vehicles": DataProvenance.SIMULATED.value,
                "hospitals_and_buildings": DataProvenance.UNKNOWN.value,
            },
        }

    def simulate_fire_timeline(
        self,
        *,
        steps: int = 8,
        ignition_points: list[tuple[int, int]] | None = None,
        exaggeration: float = 2.0,
    ) -> dict[str, Any]:
        """Run authoritative Member 2 physics simulation and map fire front to 3D coordinates."""
        env = build_mission01_environment(self.data_dir)
        b = env.bundle
        ign = ignition_points or [(30, 30)]
        ctrl = create_member2_controller(b)
        burnable = b.is_burnable
        accepted = 0
        for r, c in ign:
            if 0 <= r < 64 and 0 <= c < 64 and burnable[r, c]:
                if ctrl.fire.ignite(r, c, current_time=0.0):
                    accepted += 1
        if accepted == 0:
            coords = np.argwhere(burnable)
            if len(coords) > 0:
                ctrl.fire.ignite(int(coords[0][0]), int(coords[0][1]), current_time=0.0)
        ctrl._update_intensity_and_perimeter()

        terrain = self.get_terrain(stride=1, exaggeration=exaggeration)
        z_grid = terrain["z_exaggerated"]

        frames: list[dict[str, Any]] = []
        for s in range(int(steps) + 1):
            if s > 0:
                ctrl.step(600.0)
            st = np.asarray(ctrl.fire.get_state(), dtype=np.int32)
            inten = np.asarray(ctrl.intensity, dtype=np.float32)
            burning_rc = np.argwhere(st == 1)
            burned_rc = np.argwhere(st == 2)

            burning_pts = []
            for r, c in burning_rc[:400]:
                lat, lon = grid_cell_lat_lon(int(r), int(c))
                burning_pts.append(
                    {
                        "row": int(r),
                        "col": int(c),
                        "latitude": lat,
                        "longitude": lon,
                        "z_m": round(float(z_grid[int(r), int(c)]) + 25.0, 2),
                        "intensity": round(float(inten[int(r), int(c)]), 3),
                    }
                )
            frames.append(
                {
                    "step": s,
                    "time_minutes": s * 10,
                    "burning_count": int(len(burning_rc)),
                    "burned_count": int(len(burned_rc)),
                    "burned_area_ha": round(float(len(burning_rc) + len(burned_rc)) * 1.0, 2),
                    "burning_points_3d": burning_pts,
                }
            )

        return {
            "physics_engine": "Member 2 Cellular Automaton (authoritative)",
            "provenance": DataProvenance.SIMULATED.value,
            "steps": int(steps),
            "frames": frames,
        }
