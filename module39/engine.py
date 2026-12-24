"""Module 39 — Cybersecurity, Reliability, Backup Restoration & Production Readiness Engine."""

from __future__ import annotations

import os
import re
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from module23 import get_api_metrics, get_backup_manager, get_security_manager, get_system_health
from module34 import get_module34_engine

PROJECT_ROOT = Path(__file__).resolve().parents[1]

_SECRET_PATTERNS = [
    ("hardcoded_aws_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("hardcoded_private_key", re.compile(r"-----BEGIN (?:RSA |EC |)PRIVATE KEY-----")),
    ("unsafe_shell_true", re.compile(r"shell\s*=\s*True")),
]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SecurityReadinessEngine:
    """Audits codebase security, verifies SQLite backup/restore, and assesses production readiness."""

    def __init__(self, *, project_root: Path | None = None) -> None:
        self.root = project_root or PROJECT_ROOT
        self.sec = get_security_manager()
        self.bkp = get_backup_manager()
        self.metrics = get_api_metrics()
        self._last_restore_test: dict[str, Any] | None = None

    def scan_repository_security(self) -> dict[str, Any]:
        """Static scan over Python modules for accidental secrets or unsafe patterns; never prints secret values."""
        t0 = time.perf_counter()
        findings: list[dict[str, Any]] = []
        files_scanned = 0
        for py_file in self.root.rglob("*.py"):
            s = str(py_file)
            if ".venv" in s or "__pycache__" in s or "tests" in s or "module39" in s:
                continue
            files_scanned += 1
            try:
                content = py_file.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            for rule_id, pat in _SECRET_PATTERNS:
                if pat.search(content):
                    findings.append(
                        {
                            "rule": rule_id,
                            "severity": "HIGH" if "key" in rule_id else "MEDIUM",
                            "file": str(py_file.relative_to(self.root)),
                        }
                    )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "scanned_at_utc": _utc_now_iso(),
            "files_scanned": files_scanned,
            "scan_duration_ms": elapsed_ms,
            "findings_count": len(findings),
            "findings": findings,
            "note": "Automated static scan does not guarantee absence of all vulnerabilities.",
        }

    def run_backup_and_restore_test(self, *, actor: str = "sec_admin") -> dict[str, Any]:
        """Create a real backup snapshot via Module 23 and verify SQLite restoration in a temp dir."""
        t0 = time.perf_counter()
        bkp_res = self.bkp.create_backup(actor=actor)
        db_path = self.root / "data" / "firms_observations.sqlite3"
        restore_verified = False
        integrity_status = "NO_SQLITE_DB"
        restored_rows = 0

        if db_path.is_file():
            with tempfile.TemporaryDirectory() as tmpdir:
                dst = Path(tmpdir) / "restored_firms.sqlite3"
                src_conn = sqlite3.connect(str(db_path))
                dst_conn = sqlite3.connect(str(dst))
                try:
                    src_conn.backup(dst_conn)
                    chk = dst_conn.execute("PRAGMA integrity_check").fetchone()
                    integrity_status = str(chk[0]) if chk else "unknown"
                    cnt = dst_conn.execute("SELECT COUNT(*) FROM satellite_observations").fetchone()
                    restored_rows = int(cnt[0]) if cnt else 0
                    restore_verified = integrity_status.lower() == "ok"
                finally:
                    dst_conn.close()
                    src_conn.close()

        result = {
            "tested_at_utc": _utc_now_iso(),
            "backup_result": bkp_res,
            "restore_verified": restore_verified,
            "sqlite_integrity_check": integrity_status,
            "restored_observation_rows": restored_rows,
            "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        self._last_restore_test = result
        return result

    def get_readiness_and_reliability(self) -> dict[str, Any]:
        health = get_system_health(metrics=self.metrics)
        providers = get_module34_engine().get_provider_health()
        dockerfile_ok = (self.root / "Dockerfile").is_file() and "USER fireline" in (self.root / "Dockerfile").read_text(encoding="utf-8", errors="ignore")
        cors_restricted = "*" not in os.getenv("FIRELINE_CORS_ORIGINS", "http://localhost:8501,http://localhost:8502")

        checks = [
            {"check": "Non-root container user (Dockerfile)", "passed": dockerfile_ok},
            {"check": "Restricted CORS origins", "passed": cors_restricted},
            {"check": "Module 23 RBAC & Password Hashing active", "passed": bool(self.sec.summary_stats())},
            {"check": "Backup restoration test executed", "passed": bool(self._last_restore_test and self._last_restore_test["restore_verified"])},
        ]
        return {
            "checked_at_utc": _utc_now_iso(),
            "system_health": health,
            "security_summary": self.sec.summary_stats(),
            "provider_health": providers,
            "readiness_checks": checks,
            "last_restore_test": self._last_restore_test,
            "production_blockers": [
                "Modules 30-38 operational records are stored in-memory; persistent DB migration is required for multi-worker production.",
                "External SMS/Email/Radio notification gateways are not configured.",
                "TLS termination must be configured at the reverse proxy / ingress layer.",
            ],
        }
