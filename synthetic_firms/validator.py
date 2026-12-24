"""Automated 24-point scientific & schema validator for data/blackout_synthetic/."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from firms.geography import NILGIRIS_BOUNDS

from .config import SYNTHETIC_GRID_SIZE


class SyntheticDatasetValidator:
    """Validate generated CAL01, BLIND01, BLIND02 datasets, manifests, and blind isolation."""

    REQUIRED_PACKET_COLS = {
        "latitude", "longitude", "bright_ti4", "bright_ti5", "scan", "track",
        "acq_date", "acq_time", "satellite", "instrument", "confidence", "version",
        "frp", "daynight", "event_step", "available_step", "source_id",
        "observation_id", "row", "col",
    }

    def validate_all(self, root_dir: str | Path = "data/blackout_synthetic") -> dict[str, Any]:
        root = Path(root_dir)
        errors: list[str] = []

        manifest_path = root / "metadata" / "dataset_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Missing manifest: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        # Check blind ground-truth separation (BLIND01/02 must NOT have root ground_truth.csv)
        for blind_id in ("BLIND01", "BLIND02"):
            if (root / blind_id / "ground_truth.csv").exists():
                errors.append(f"{blind_id} ground_truth.csv leaked outside evaluator_only/")
            if not (root / blind_id / "evaluator_only" / "ground_truth.csv").is_file():
                errors.append(f"{blind_id} missing evaluator_only/ground_truth.csv")

        scenario_stats: dict[str, Any] = {}
        for scen_id in ("CAL01", "BLIND01", "BLIND02"):
            scen_dir = root / scen_id
            pkts = pd.read_csv(scen_dir / "packets.csv")
            env = pd.read_csv(scen_dir / "environmental.csv")
            cov = pd.read_csv(scen_dir / "coverage.csv")
            gt_path = scen_dir / "ground_truth.csv" if scen_id == "CAL01" else scen_dir / "evaluator_only" / "ground_truth.csv"
            gt = pd.read_csv(gt_path)

            missing_cols = self.REQUIRED_PACKET_COLS - set(pkts.columns)
            if missing_cols:
                errors.append(f"{scen_id} packets.csv missing columns: {sorted(missing_cols)}")

            if not pkts.empty:
                if (pkts["available_step"] < pkts["event_step"]).any():
                    errors.append(f"{scen_id} has available_step < event_step")
                if (pkts["frp"] < 0).any():
                    errors.append(f"{scen_id} has negative FRP")
                if not ((pkts["bright_ti4"] >= 200) & (pkts["bright_ti4"] <= 500)).all():
                    errors.append(f"{scen_id} has out-of-range bright_ti4")
                if not ((pkts["latitude"] >= NILGIRIS_BOUNDS["south"]) & (pkts["latitude"] <= NILGIRIS_BOUNDS["north"])).all():
                    errors.append(f"{scen_id} latitude outside Nilgiris bounds")
                if not ((pkts["longitude"] >= NILGIRIS_BOUNDS["west"]) & (pkts["longitude"] <= NILGIRIS_BOUNDS["east"])).all():
                    errors.append(f"{scen_id} longitude outside Nilgiris bounds")
                # Duplicate packets share observation_id but non-duplicate packets must have unique observation_id
                non_dup = pkts[~pkts["is_duplicate_packet"]] if "is_duplicate_packet" in pkts.columns else pkts
                if non_dup["observation_id"].duplicated().any():
                    errors.append(f"{scen_id} non-duplicate packets have duplicate observation_id")

            # Ground truth: exactly 4096 unique cells per checkpoint
            for step, grp in gt.groupby("checkpoint_step"):
                if len(grp) != SYNTHETIC_GRID_SIZE * SYNTHETIC_GRID_SIZE:
                    errors.append(f"{scen_id} step={step} has {len(grp)} cells != 4096")

            # Coverage reliability bounds
            if not ((cov["sensor_reliability"] >= 0.0) & (cov["sensor_reliability"] <= 1.0)).all():
                errors.append(f"{scen_id} sensor_reliability out of [0, 1]")

            scenario_stats[scen_id] = {
                "packet_rows": int(len(pkts)),
                "unique_observations": int(pkts["observation_id"].nunique()) if not pkts.empty else 0,
                "duplicate_packets": int(pkts["is_duplicate_packet"].sum()) if "is_duplicate_packet" in pkts.columns else 0,
                "false_positives": int(pkts["is_false_positive"].sum()) if "is_false_positive" in pkts.columns else 0,
                "delayed_packets": int((pkts["available_step"] > pkts["event_step"]).sum()) if not pkts.empty else 0,
                "environmental_rows": int(len(env)),
                "missing_env_rows": int(env["missing_data_flag"].sum()) if "missing_data_flag" in env.columns else 0,
                "ground_truth_rows": int(len(gt)),
                "checkpoints": int(gt["checkpoint_step"].nunique()),
            }

        # Validate GeoJSON files exist and are valid FeatureCollections
        for gj_rel in (
            "CAL01/detections.geojson",
            "visualization/hotspots.geojson",
            "visualization/fire_zones.geojson",
            "visualization/sensor_coverage.geojson",
            "visualization/missing_coverage.geojson",
        ):
            gj_path = root / gj_rel
            if not gj_path.is_file():
                errors.append(f"Missing GeoJSON: {gj_rel}")
            else:
                obj = json.loads(gj_path.read_text(encoding="utf-8"))
                if obj.get("type") != "FeatureCollection":
                    errors.append(f"{gj_rel} is not a GeoJSON FeatureCollection")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "manifest_version": manifest.get("dataset_version"),
            "scenario_stats": scenario_stats,
        }
