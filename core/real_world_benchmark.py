"""Real-world NASA FIRMS & documented Nilgiris/Western Ghats wildfire benchmarking engine."""

from __future__ import annotations

import math
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from integration.fire_adapter import create_member2_controller
from mission01.data_pipeline import build_mission01_environment
from mission01.scenario_evaluator import _extract_scored_targets
from mission01.agent_coordinator import GridAgentCoordinator, default_realistic_mission01_fleet

# Independently documented historical Nilgiris/Western Ghats incidents (Feb 21-25, 2019)
DOCUMENTED_HISTORICAL_INCIDENTS: list[dict[str, Any]] = [
    {
        "incident_id": "HIST-MUDUMALAI-2019",
        "name": "Mudumalai Tiger Reserve Buffer Wildfire (2019)",
        "region": "Nilgiris / Tamil Nadu",
        "date_range": "2019-02-21 to 2019-02-25",
        "observed_burned_ha": 50.0,
        "source": "Tamil Nadu Forest Dept / New Indian Express (2019)",
        "fits_64x64_100m_grid": True,
    },
    {
        "incident_id": "HIST-BANDIPUR-2019",
        "name": "Bandipur Tiger Reserve Wildfire (2019)",
        "region": "Nilgiris Biosphere / Karnataka",
        "date_range": "2019-02-21 to 2019-02-25",
        "observed_burned_ha": 4419.54,
        "source": "ISRO NRSC / The Hindu / NASA VIIRS 375m (2019)",
        "fits_64x64_100m_grid": False,
        "domain_note": "Observed 4419.54 ha exceeds single 64x64x100m grid capacity (4096 ha).",
    },
]

REAL_FIRMS_CLUSTERS: list[dict[str, Any]] = [
    {"cluster_id": "FIRMS-SI-152-767", "split": "CALIBRATION", "region": "South India (Ballari/Sandur)", "lat": 15.2, "lon": 76.7},
    {"cluster_id": "FIRMS-SI-148-758", "split": "VALIDATION", "region": "South India (Haveri/Karnataka)", "lat": 14.8, "lon": 75.8},
    {"cluster_id": "FIRMS-SI-139-760", "split": "VALIDATION", "region": "South India (Chikmagalur/Karnataka)", "lat": 13.9, "lon": 76.0},
    {"cluster_id": "FIRMS-SI-152-764", "split": "BLIND", "region": "South India (Koppal/Karnataka)", "lat": 15.2, "lon": 76.4},
    {"cluster_id": "FIRMS-AU-189-1439", "split": "BLIND", "region": "Queensland, Australia (Global Comparison)", "lat": -18.9, "lon": 143.9},
]


def _compute_perimeter_metrics(pred_mask: np.ndarray, obs_mask: np.ndarray) -> dict[str, Any]:
    p = np.asarray(pred_mask, dtype=bool)
    o = np.asarray(obs_mask, dtype=bool)
    inter = int(np.count_nonzero(p & o))
    union = int(np.count_nonzero(p | o))
    iou = (inter / union) if union > 0 else 1.0
    denom = int(np.count_nonzero(p)) + int(np.count_nonzero(o))
    dice = (2.0 * inter / denom) if denom > 0 else 1.0

    pred_ha = float(np.count_nonzero(p))
    obs_ha = float(np.count_nonzero(o))
    abs_err_ha = abs(pred_ha - obs_ha)
    pct_err = (abs_err_ha / max(obs_ha, 1.0)) * 100.0

    # Centroid / boundary displacement (m)
    p_pts = np.argwhere(p)
    o_pts = np.argwhere(o)
    if len(p_pts) > 0 and len(o_pts) > 0:
        disp_m = float(np.linalg.norm(np.mean(p_pts, axis=0) - np.mean(o_pts, axis=0)) * 100.0)
    else:
        disp_m = 0.0

    return {
        "predicted_area_ha": round(pred_ha, 2),
        "observed_area_ha": round(obs_ha, 2),
        "abs_error_ha": round(abs_err_ha, 2),
        "pct_error": round(pct_err, 2),
        "iou": round(iou, 4),
        "dice": round(dice, 4),
        "boundary_displacement_m": round(disp_m, 1),
    }


def _rasterize_firms_cluster(
    db_path: Path,
    *,
    center_lat: float,
    center_lon: float,
    half_deg: float = 0.08,
) -> dict[str, Any]:
    """Query real FIRMS detections around (center_lat, center_lon) and map onto 64x64x100m grid."""
    if not db_path.is_file():
        return {"available": False, "count": 0, "init_mask": np.zeros((64, 64), dtype=bool), "full_mask": np.zeros((64, 64), dtype=bool)}

    conn = sqlite3.connect(str(db_path))
    rows = conn.execute(
        """SELECT latitude, longitude, observed_at_utc, frp_mw, source
           FROM satellite_observations
           WHERE latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?
           ORDER BY observed_at_utc ASC""",
        (center_lat - half_deg, center_lat + half_deg, center_lon - half_deg, center_lon + half_deg),
    ).fetchall()
    conn.close()

    if not rows:
        return {"available": False, "count": 0, "init_mask": np.zeros((64, 64), dtype=bool), "full_mask": np.zeros((64, 64), dtype=bool)}

    lats = np.array([float(r[0]) for r in rows])
    lons = np.array([float(r[1]) for r in rows])
    lat0, lon0 = float(np.median(lats)), float(np.median(lons))
    m_per_lat = 111132.0
    m_per_lon = 111320.0 * math.cos(math.radians(lat0))

    t0 = datetime.fromisoformat(str(rows[0][2]).replace("Z", "+00:00"))
    t_last = datetime.fromisoformat(str(rows[-1][2]).replace("Z", "+00:00"))
    duration_h = max(1.0, (t_last - t0).total_seconds() / 3600.0)

    init_mask = np.zeros((64, 64), dtype=bool)
    full_mask = np.zeros((64, 64), dtype=bool)
    for lat, lon, obs_ts, _frp, _src in rows:
        dy_m = (float(lat) - lat0) * m_per_lat
        dx_m = (float(lon) - lon0) * m_per_lon
        r = int(round(32 - dy_m / 100.0))
        c = int(round(32 + dx_m / 100.0))
        if 0 <= r < 64 and 0 <= c < 64:
            full_mask[r, c] = True
            # VIIRS 375m pixel footprint (~3x3 cells at 100m resolution)
            r0, r1 = max(0, r - 1), min(64, r + 2)
            c0, c1 = max(0, c - 1), min(64, c + 2)
            full_mask[r0:r1, c0:c1] = True
            dt_h = (datetime.fromisoformat(str(obs_ts).replace("Z", "+00:00")) - t0).total_seconds() / 3600.0
            if dt_h <= 12.0:
                init_mask[r, c] = True

    if not np.any(init_mask):
        init_mask[32, 32] = True

    return {
        "available": True,
        "count": len(rows),
        "centroid": [round(lat0, 4), round(lon0, 4)],
        "duration_hours": round(duration_h, 2),
        "sources": sorted({str(r[4]) for r in rows}),
        "init_mask": init_mask,
        "full_mask": full_mask,
    }


def run_real_world_benchmark(
    *,
    firms_db_path: str | Path = "data/firms_observations.sqlite3",
    data_dir: str = "output",
    spread_scale: float = 1.0,
) -> dict[str, Any]:
    """Benchmark Member 2 physics on real cached FIRMS clusters & documented 2019 Nilgiris incidents."""
    dbp = Path(firms_db_path)
    env = build_mission01_environment(data_dir=data_dir)
    cluster_results: list[dict[str, Any]] = []

    for cl in REAL_FIRMS_CLUSTERS:
        rast = _rasterize_firms_cluster(dbp, center_lat=cl["lat"], center_lon=cl["lon"])
        if not rast["available"]:
            cluster_results.append({**cl, "available": False, "reason": "No FIRMS records in SQLite cache"})
            continue

        rates = {k: v * float(spread_scale) for k, v in {0: 0.0, 1: 0.085, 2: 0.065, 3: 0.050, 4: 0.045}.items()}
        ctrl = create_member2_controller(
            env.bundle,
            random_seed=42,
            default_burn_duration_s=3600.0,
            spread_rates=rates,
            fuel_parameters={
                1: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                2: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
                3: {"consumption_rate": 0.0004, "burn_duration": 3600.0},
                4: {"consumption_rate": 0.0005, "burn_duration": 3600.0},
            },
        )
        for r, c in np.argwhere(rast["init_mask"]):
            ctrl.fire.ignite(int(r), int(c), current_time=0.0)
        sim_steps = max(6, min(18, int(round(rast["duration_hours"] / 4.0))))
        for _ in range(sim_steps):
            ctrl.step(600.0)

        pred_mask = np.asarray(ctrl.fire.get_state()) >= 1
        m = _compute_perimeter_metrics(pred_mask, rast["full_mask"])
        obs_rate = m["observed_area_ha"] / max(rast["duration_hours"], 1.0)
        sim_rate = m["predicted_area_ha"] / max((sim_steps * 600.0) / 3600.0, 1.0)
        cluster_results.append(
            {
                **cl,
                "available": True,
                "detection_count": rast["count"],
                "sources": rast["sources"],
                "duration_hours": rast["duration_hours"],
                **m,
                "observed_spread_rate_ha_hr": round(obs_rate, 3),
                "simulated_spread_rate_ha_hr": round(sim_rate, 3),
                "spread_rate_error_ha_hr": round(abs(sim_rate - obs_rate), 3),
            }
        )

    # Documented 2019 historical reconstruction (Mudumalai 50 ha & Bandipur 4419.54 ha)
    hist_results: list[dict[str, Any]] = []
    for h in DOCUMENTED_HISTORICAL_INCIDENTS:
        ctrl = create_member2_controller(env.bundle, random_seed=42, default_burn_duration_s=3600.0)
        for r, c in [(31, 31), (32, 32), (33, 33)]:
            ctrl.fire.ignite(r, c, current_time=0.0)
        for _ in range(18):
            ctrl.step(600.0)
        sim_ha = float(np.count_nonzero(np.asarray(ctrl.fire.get_state()) >= 1))
        obs_ha = float(h["observed_burned_ha"])
        hist_results.append(
            {
                **h,
                "simulated_burned_ha": round(sim_ha, 2),
                "abs_error_ha": round(abs(sim_ha - obs_ha), 2),
                "pct_error": round((abs(sim_ha - obs_ha) / max(obs_ha, 1.0)) * 100.0, 2),
            }
        )

    # Statistical summary across available clusters
    avail = [c for c in cluster_results if c.get("available")]
    abs_errs = [c["abs_error_ha"] for c in avail]
    ious = [c["iou"] for c in avail]
    stats = {
        "clusters_evaluated": len(avail),
        "mean_abs_error_ha": round(float(np.mean(abs_errs)), 2) if abs_errs else None,
        "median_abs_error_ha": round(float(np.median(abs_errs)), 2) if abs_errs else None,
        "worst_case_error_ha": round(float(np.max(abs_errs)), 2) if abs_errs else None,
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
    }

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "cluster_benchmarks": cluster_results,
        "historical_incidents": hist_results,
        "summary_statistics": stats,
    }
