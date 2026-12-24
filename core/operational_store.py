"""Thread-safe SQLite persistent operational state store for shared FastAPI + Streamlit state."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sqlite3
import threading
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OPERATIONAL_DB = PROJECT_ROOT / "data" / "fireline_operational.sqlite3"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class OperationalStateStore:
    """WAL-enabled SQLite persistence for incidents, alerts, resources, tasks, and workflow runs."""

    def __init__(self, db_path: str | Path | None = None) -> None:
        env_path = os.getenv("FIRELINE_OPERATIONAL_DB_PATH")
        self.db_path = Path(db_path or env_path or DEFAULT_OPERATIONAL_DB)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS module_snapshots (
                        namespace TEXT PRIMARY KEY,
                        payload_json TEXT NOT NULL,
                        updated_at_utc TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS workflow_audit_events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_type TEXT NOT NULL,
                        entity_id TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at_utc TEXT NOT NULL
                    )
                    """
                )
                conn.commit()
            finally:
                conn.close()

    def load_namespace(self, namespace: str) -> dict[str, Any] | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT payload_json FROM module_snapshots WHERE namespace = ?",
                    (namespace,),
                ).fetchone()
                if row is None:
                    return None
                data = json.loads(row[0])
                return data if isinstance(data, dict) else None
            finally:
                conn.close()

    def save_namespace(self, namespace: str, payload: dict[str, Any]) -> None:
        serialized = json.dumps(payload, default=str)
        now = _utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO module_snapshots (namespace, payload_json, updated_at_utc)
                    VALUES (?, ?, ?)
                    ON CONFLICT(namespace) DO UPDATE SET
                        payload_json = excluded.payload_json,
                        updated_at_utc = excluded.updated_at_utc
                    """,
                    (namespace, serialized, now),
                )
                conn.commit()
            finally:
                conn.close()

    def append_event(self, event_type: str, entity_id: str, payload: dict[str, Any]) -> None:
        serialized = json.dumps(payload, default=str)
        now = _utc_now_iso()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """
                    INSERT INTO workflow_audit_events (event_type, entity_id, payload_json, created_at_utc)
                    VALUES (?, ?, ?, ?)
                    """,
                    (event_type, entity_id, serialized, now),
                )
                conn.commit()
            finally:
                conn.close()

    def list_events(self, limit: int = 100) -> list[dict[str, Any]]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT id, event_type, entity_id, payload_json, created_at_utc
                    FROM workflow_audit_events
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (int(limit),),
                ).fetchall()
                return [
                    {
                        "id": r[0],
                        "event_type": r[1],
                        "entity_id": r[2],
                        "payload": json.loads(r[3]),
                        "created_at_utc": r[4],
                    }
                    for r in rows
                ]
            finally:
                conn.close()


_DEFAULT_STORE: OperationalStateStore | None = None
_DEFAULT_STORE_PATH: str | None = None


def get_operational_store(db_path: str | Path | None = None) -> OperationalStateStore:
    """Return process-wide OperationalStateStore, honoring FIRELINE_OPERATIONAL_DB_PATH changes."""
    global _DEFAULT_STORE, _DEFAULT_STORE_PATH
    resolved = str(Path(db_path or os.getenv("FIRELINE_OPERATIONAL_DB_PATH") or DEFAULT_OPERATIONAL_DB))
    if _DEFAULT_STORE is None or _DEFAULT_STORE_PATH != resolved:
        _DEFAULT_STORE = OperationalStateStore(resolved)
        _DEFAULT_STORE_PATH = resolved
    return _DEFAULT_STORE
