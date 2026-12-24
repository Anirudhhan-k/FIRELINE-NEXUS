"""Synthetic multi-source satellite observation, degradation, delay, and environmental sensor engines."""

from __future__ import annotations

import hashlib
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    DEFAULT_SYNTHETIC_SOURCES,
    PROVENANCE_LABEL,
    SYNTHETIC_CELL_SIZE_M,
    SYNTHETIC_GRID_SIZE,
    SyntheticScenarioSpec,
    SyntheticSourceSpec,
)
from .wildfire_truth import WildfireSimulationRun, grid_cell_lat_lon


class ObservationDegradationEngine:
    """Apply realistic footprint aggregation, outages, delays, duplicates, conflicts & false positives."""

    def generate(
        self,
        sim: WildfireSimulationRun,
        sources: tuple[SyntheticSourceSpec, ...] = DEFAULT_SYNTHETIC_SOURCES,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return (packets_df, coverage_df)."""
        rng = np.random.default_rng(sim.spec.seed + 500)
        deg = float(sim.spec.degradation_factor)
        packets: list[dict[str, Any]] = []
        coverage_rows: list[dict[str, Any]] = []

        for step_idx in range(0, sim.spec.steps + 1):
            state = sim.states_by_step[step_idx]
            intensity = sim.intensity_by_step[step_idx]
            ts = sim.timestamps_utc[step_idx]
            burning_cells = np.argwhere(state == 1)

            for src in sources:
                # Check overpass schedule & outage window
                in_schedule = (step_idx % src.overpass_interval_steps) == 0
                outage = src.source_id in sim.spec.outage_windows and (
                    sim.spec.outage_windows[src.source_id][0]
                    <= step_idx
                    <= sim.spec.outage_windows[src.source_id][1]
                )
                # Dynamic reliability score [0.05, 0.98]
                if outage:
                    reliability = round(float(rng.uniform(0.05, 0.20)), 3)
                else:
                    base_rel = max(0.35, 0.92 - 0.12 * (deg - 1.0))
                    reliability = round(float(np.clip(base_rel + rng.normal(0.0, 0.05), 0.25, 0.98)), 3)

                coverage_rows.append(
                    {
                        "scenario_id": sim.spec.scenario_id,
                        "event_step": step_idx,
                        "source_id": src.source_id,
                        "in_overpass_schedule": bool(in_schedule),
                        "outage_active": bool(outage),
                        "sensor_reliability": reliability,
                        "footprint_m": src.footprint_m,
                        "data_provenance": PROVENANCE_LABEL,
                    }
                )

                if not in_schedule or outage:
                    continue

                # Aggregate burning cells into 375m (3x3) or 1000m (5x5) satellite footprints
                fp_radius = 1 if src.footprint_m <= 400.0 else 2
                stride = 2 if fp_radius == 1 else 3
                seen_footprints: set[tuple[int, int]] = set()

                for br, bc in burning_cells:
                    cr = int((int(br) // stride) * stride + stride // 2)
                    cc = int((int(bc) // stride) * stride + stride // 2)
                    cr = min(SYNTHETIC_GRID_SIZE - 1, max(0, cr))
                    cc = min(SYNTHETIC_GRID_SIZE - 1, max(0, cc))
                    if (cr, cc) in seen_footprints:
                        continue
                    seen_footprints.add((cr, cc))

                    det_prob = np.clip(src.base_detection_prob / deg, 0.25, 0.98)
                    if rng.random() > det_prob:
                        continue

                    r0, r1 = max(0, cr - fp_radius), min(SYNTHETIC_GRID_SIZE, cr + fp_radius + 1)
                    c0, c1 = max(0, cc - fp_radius), min(SYNTHETIC_GRID_SIZE, cc + fp_radius + 1)
                    patch_burn = state[r0:r1, c0:c1] == 1
                    patch_int = intensity[r0:r1, c0:c1][patch_burn]
                    mean_int = float(np.mean(patch_int)) if patch_int.size else 0.3
                    n_burn = int(np.count_nonzero(patch_burn))

                    # Plausible synthetic VIIRS/MODIS values
                    frp = max(0.5, round(float((4.0 + 28.0 * mean_int * n_burn) + rng.normal(0.0, 2.5 * deg)), 2))
                    bright_ti4 = round(float(np.clip(312.0 + 42.0 * mean_int + rng.normal(0.0, 3.0 * deg), 295.0, 367.0)), 2)
                    bright_ti5 = round(float(np.clip(288.0 + 14.0 * mean_int + rng.normal(0.0, 1.5), 275.0, 325.0)), 2)
                    scan = round(float(rng.uniform(0.35, 0.65)), 2)
                    track = round(float(rng.uniform(0.35, 0.65)), 2)

                    # Confidence convention: 'h'/'n'/'l' for VIIRS, 0-100 for MODIS
                    conf_score = np.clip(0.85 * reliability - 0.10 * (deg - 1.0) + rng.normal(0.0, 0.08), 0.1, 0.99)
                    if "MODIS" in src.instrument:
                        confidence: str | int = int(round(conf_score * 100))
                    else:
                        confidence = "h" if conf_score >= 0.72 else ("n" if conf_score >= 0.42 else "l")

                    delay_steps = int(max(0, round(rng.exponential(src.mean_delay_steps * deg))))
                    avail_step = step_idx + delay_steps
                    lat, lon = grid_cell_lat_lon(cr, cc)
                    obs_id = hashlib.sha256(
                        f"{sim.spec.scenario_id}|{src.source_id}|{step_idx}|{cr}|{cc}".encode()
                    ).hexdigest()[:20]

                    pkt = {
                        "latitude": lat,
                        "longitude": lon,
                        "bright_ti4": bright_ti4,
                        "bright_ti5": bright_ti5,
                        "scan": scan,
                        "track": track,
                        "acq_date": ts.date().isoformat(),
                        "acq_time": ts.strftime("%H%M"),
                        "satellite": src.satellite,
                        "instrument": src.instrument,
                        "confidence": confidence,
                        "version": src.version_tag,
                        "frp": frp,
                        "daynight": "D" if 6 <= ts.hour < 18 else "N",
                        "event_step": step_idx,
                        "available_step": avail_step,
                        "source_id": src.source_id,
                        "observation_id": obs_id,
                        "row": cr,
                        "col": cc,
                        "is_duplicate_packet": False,
                        "is_false_positive": False,
                        "data_provenance": PROVENANCE_LABEL,
                    }
                    packets.append(pkt)

                    # Simulate duplicate packet delivery (later available_step, same observation_id)
                    if rng.random() < min(0.25, src.duplicate_rate * deg):
                        dup = dict(pkt)
                        dup["available_step"] = avail_step + int(rng.integers(1, 3))
                        dup["is_duplicate_packet"] = True
                        packets.append(dup)

                # False-positive thermal anomalies (glint/industrial/noise)
                if rng.random() < min(0.45, src.false_positive_rate * deg * 3.0):
                    fr = int(rng.integers(0, SYNTHETIC_GRID_SIZE))
                    fc = int(rng.integers(0, SYNTHETIC_GRID_SIZE))
                    if state[fr, fc] == 0:
                        lat, lon = grid_cell_lat_lon(fr, fc)
                        fp_id = hashlib.sha256(
                            f"{sim.spec.scenario_id}|{src.source_id}|FP|{step_idx}|{fr}|{fc}".encode()
                        ).hexdigest()[:20]
                        packets.append(
                            {
                                "latitude": lat,
                                "longitude": lon,
                                "bright_ti4": round(float(rng.uniform(305.0, 326.0)), 2),
                                "bright_ti5": round(float(rng.uniform(285.0, 302.0)), 2),
                                "scan": 0.45,
                                "track": 0.45,
                                "acq_date": ts.date().isoformat(),
                                "acq_time": ts.strftime("%H%M"),
                                "satellite": src.satellite,
                                "instrument": src.instrument,
                                "confidence": 35 if "MODIS" in src.instrument else "l",
                                "version": src.version_tag,
                                "frp": round(float(rng.uniform(1.2, 6.5)), 2),
                                "daynight": "D" if 6 <= ts.hour < 18 else "N",
                                "event_step": step_idx,
                                "available_step": step_idx + int(rng.integers(0, 2)),
                                "source_id": src.source_id,
                                "observation_id": fp_id,
                                "row": fr,
                                "col": fc,
                                "is_duplicate_packet": False,
                                "is_false_positive": True,
                                "data_provenance": PROVENANCE_LABEL,
                            }
                        )

        return pd.DataFrame(packets), pd.DataFrame(coverage_rows)


class EnvironmentalSensorGenerator:
    """Generate spatially correlated, degraded environmental sensor streams."""

    def generate(self, sim: WildfireSimulationRun) -> pd.DataFrame:
        rng = np.random.default_rng(sim.spec.seed + 900)
        deg = float(sim.spec.degradation_factor)
        stations = [
            ("ENV_NORTH", 14, 32),
            ("ENV_SOUTH", 50, 32),
            ("ENV_EAST", 32, 50),
            ("ENV_WEST", 32, 14),
        ]
        rows: list[dict[str, Any]] = []
        for step_idx in range(0, sim.spec.steps + 1):
            w = sim.weather_by_step[step_idx]
            mean_moist = float(np.mean(sim.fuel_moisture_by_step[step_idx][sim.is_burnable]))
            ts = sim.timestamps_utc[step_idx]
            for sid, _sr, _sc in stations:
                missing_flag = bool(rng.random() < min(0.30, 0.05 * deg))
                noise_lvl = round(float(0.5 * deg), 3)
                delay_steps = int(max(0, round(rng.exponential(0.4 * deg))))
                avail_step = step_idx + delay_steps
                avail_ts = ts + timedelta(seconds=avail_step * 600)
                rel = round(float(np.clip(0.92 - 0.14 * (deg - 1.0) - 0.25 * int(missing_flag) + rng.normal(0.0, 0.04), 0.1, 0.98)), 3)

                if missing_flag:
                    temp_v = np.nan
                    rh_v = np.nan
                    wspd_v = np.nan
                    wdir_v = np.nan
                    moist_v = np.nan
                else:
                    temp_v = round(float(w["temperature"] + rng.normal(0.0, 0.8 * deg)), 2)
                    rh_v = round(float(np.clip(w["humidity"] - 1.2 * (temp_v - w["temperature"]) + rng.normal(0.0, 2.0 * deg), 5.0, 98.0)), 2)
                    wspd_v = round(float(max(0.0, w["wind_speed"] + rng.normal(0.0, 0.6 * deg))), 2)
                    wdir_v = round(float(np.mod(w["wind_direction"] + rng.normal(0.0, 6.0 * deg), 360.0)), 1)
                    moist_v = round(float(np.clip(mean_moist + 0.002 * (rh_v - w["humidity"]), 0.02, 0.95)), 4)

                rows.append(
                    {
                        "scenario_id": sim.spec.scenario_id,
                        "sensor_id": sid,
                        "event_step": step_idx,
                        "available_step": avail_step,
                        "measurement_timestamp": ts.isoformat(),
                        "packet_arrival_timestamp": avail_ts.isoformat(),
                        "temperature": temp_v,
                        "relative_humidity": rh_v,
                        "wind_speed": wspd_v,
                        "wind_direction": wdir_v,
                        "fuel_moisture": moist_v,
                        "atmospheric_conditions": "hazy_smoke" if deg > 1.3 else "clear_dry",
                        "sensor_reliability": rel,
                        "missing_data_flag": missing_flag,
                        "noise_level": noise_lvl,
                        "data_provenance": PROVENANCE_LABEL,
                    }
                )
        return pd.DataFrame(rows)
