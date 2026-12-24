"""System health, readiness, rate limiting, and SQLite/config backup & recovery."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from firms.config import FIRMSConfig
from module16.models import DataProvenance


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class RateLimiter:
    """Sliding-window in-memory rate limiter."""

    def __init__(self, max_requests: int = 120, window_seconds: int = 60) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1, int(window_seconds))
        self._hits: dict[str, list[float]] = {}

    def check(self, client_key: str) -> bool:
        now = time.time()
        window_start = now - self.window_seconds
        recent = [t for t in self._hits.get(client_key, []) if t >= window_start]
        if len(recent) >= self.max_requests:
            self._hits[client_key] = recent
            return False
        recent.append(now)
        self._hits[client_key] = recent
        return True


class APIMetricsTracker:
    def __init__(self) -> None:
        self.total_requests: int = 0
        self.error_responses: int = 0
        self.total_latency_ms: float = 0.0

    def record(self, status_code: int, latency_ms: float) -> None:
        self.total_requests += 1
        self.total_latency_ms += float(latency_ms)
        if status_code >= 500:
            self.error_responses += 1

    def snapshot(self) -> dict[str, Any]:
        mean_ms = round(self.total_latency_ms / max(1, self.total_requests), 2)
        err_rate = round(self.error_responses / max(1, self.total_requests), 4)
        return {
            "total_requests": self.total_requests,
            "server_errors_5xx": self.error_responses,
            "error_rate": err_rate,
            "mean_latency_ms": mean_ms,
        }


class BackupManager:
    """Transaction-safe SQLite & non-secret configuration backup/restore manager."""

    def __init__(
        self,
        *,
        db_path: str | Path = "data/firms_observations.sqlite3",
        backup_root: str | Path = "backups",
        keep_last: int = 5,
    ) -> None:
        self.db_path = Path(db_path)
        self.backup_root = Path(backup_root)
        self.keep_last = max(1, int(keep_last))

    def create_backup(self, *, actor: str = "system") -> dict[str, Any]:
        self.backup_root.mkdir(parents=True, exist_ok=True)
        backup_id = f"bkp-{_utc_stamp()}"
        dest = self.backup_root / backup_id
        dest.mkdir(parents=True, exist_ok=True)

        files_meta: dict[str, str] = {}
        if self.db_path.is_file():
            dst_db = dest / self.db_path.name
            src_conn = sqlite3.connect(str(self.db_path))
            dst_conn = sqlite3.connect(str(dst_db))
            try:
                src_conn.backup(dst_conn)
            finally:
                dst_conn.close()
                src_conn.close()
            files_meta[self.db_path.name] = _sha256(dst_db)

        # Non-secret sanitized config snapshot
        cfg = FIRMSConfig.from_env()
        cfg_snap = {
            "firms_enabled": cfg.enabled,
            "firms_configured": cfg.configured,
            "firms_default_source": cfg.default_source,
            "timeout_seconds": cfg.timeout_seconds,
            "created_by": actor,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        cfg_file = dest / "config_sanitized.json"
        cfg_file.write_text(json.dumps(cfg_snap, indent=2), encoding="utf-8")
        files_meta["config_sanitized.json"] = _sha256(cfg_file)

        manifest = {
            "backup_id": backup_id,
            "created_at_utc": cfg_snap["created_at_utc"],
            "created_by": actor,
            "files_sha256": files_meta,
            "status": "COMPLETED",
        }
        (dest / "backup_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        self._prune_old_backups()
        return manifest

    def _prune_old_backups(self) -> None:
        dirs = sorted([d for d in self.backup_root.iterdir() if d.is_dir() and d.name.startswith("bkp-")])
        for old in dirs[: max(0, len(dirs) - self.keep_last)]:
            shutil.rmtree(old, ignore_errors=True)

    def list_backups(self) -> list[dict[str, Any]]:
        if not self.backup_root.is_dir():
            return []
        out = []
        for d in sorted([p for p in self.backup_root.iterdir() if p.is_dir()], reverse=True):
            mf = d / "backup_manifest.json"
            if mf.is_file():
                out.append(json.loads(mf.read_text(encoding="utf-8")))
        return out

    def verify_backup(self, backup_id: str) -> dict[str, Any]:
        dest = self.backup_root / backup_id
        mf = dest / "backup_manifest.json"
        if not mf.is_file():
            raise FileNotFoundError(f"Unknown backup: {backup_id}")
        manifest = json.loads(mf.read_text(encoding="utf-8"))
        mismatches = []
        for fname, expected in manifest.get("files_sha256", {}).items():
            fpath = dest / fname
            if not fpath.is_file() or _sha256(fpath) != expected:
                mismatches.append(fname)
        return {
            "backup_id": backup_id,
            "integrity_valid": len(mismatches) == 0,
            "mismatched_files": mismatches,
        }

    def restore_backup(self, backup_id: str, *, confirm: bool = False) -> dict[str, Any]:
        if not confirm:
            raise ValueError("Explicit confirmation (confirm=True) is required before restoring a backup.")
        check = self.verify_backup(backup_id)
        if not check["integrity_valid"]:
            raise ValueError(f"Backup integrity check failed: {check['mismatched_files']}")
        dest = self.backup_root / backup_id
        src_db = dest / self.db_path.name
        if src_db.is_file():
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_db, self.db_path)
        return {"restored": True, "backup_id": backup_id, "restored_at_utc": datetime.now(timezone.utc).isoformat()}


def get_system_health(
    *,
    db_path: str | Path = "data/firms_observations.sqlite3",
    metrics: APIMetricsTracker | None = None,
) -> dict[str, Any]:
    """Return safe system health without exposing secrets or internal paths."""
    db_ok = False
    p = Path(db_path)
    if p.is_file():
        try:
            conn = sqlite3.connect(str(p))
            conn.execute("SELECT 1").fetchone()
            conn.close()
            db_ok = True
        except sqlite3.Error:
            db_ok = False

    firms_cfg = FIRMSConfig.from_env()
    cal01_ok = Path("data/blackout_synthetic/CAL01/ground_truth.csv").is_file()
    return {
        "application_status": "HEALTHY",
        "database_status": "CONNECTED" if db_ok else "UNAVAILABLE",
        "benchmark_dataset_status": DataProvenance.SIMULATED.value if cal01_ok else DataProvenance.UNAVAILABLE.value,
        "external_firms_status": "KEY_CONFIGURED" if firms_cfg.configured else DataProvenance.UNAVAILABLE.value,
        "api_metrics": metrics.snapshot() if metrics else {},
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
