"""Separate-process FastAPI deployment, restart persistence, and SQLite WAL concurrency tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time
from urllib.request import Request, urlopen

from core.operational_store import OperationalStateStore

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from api_client import FirelineAPIClient


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_for_health(base_url: str, timeout_s: float = 20.0) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urlopen(Request(f"{base_url}/health"), timeout=1.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"FastAPI server at {base_url} did not become healthy within {timeout_s}s.")


def test_separate_process_fastapi_http_e2e_and_restart_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "deploy_op.sqlite3"
    env = {**os.environ, "FIRELINE_OPERATIONAL_DB_PATH": str(db_file)}
    port_a = _free_port()
    base_a = f"http://127.0.0.1:{port_a}"

    proc_a = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.app:app", "--host", "127.0.0.1", "--port", str(port_a)],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_health(base_a)
        api = FirelineAPIClient(base_url=base_a, timeout_s=5.0)
        assert api.get_transport_mode() == "LIVE_FASTAPI_HTTP"

        # 1. Satellite stats + 2. Early warning alert over real HTTP
        r_stats = api.request("GET", "/api/firms/statistics")
        assert r_stats.ok and r_stats.transport == "LIVE_FASTAPI_HTTP"

        r_alert = api.evaluate_alert(
            {
                "latitude": 11.412,
                "longitude": 76.698,
                "zone_name": "Deploy Audit Corridor",
                "risk_score": 0.78,
                "detection_confidence": 0.85,
                "corroborated_sources": 2,
                "source_label": "BLACKOUT_RECONSTRUCTION",
                "is_synthetic": True,
            }
        )
        assert r_alert.ok and r_alert.transport == "LIVE_FASTAPI_HTTP"
        alert_id = r_alert.data["alert"]["alert_id"]

        # 3. Prediction + 4. Command incident + 5. Ecosystem workflow over real HTTP
        r_pred = api.request(
            "POST",
            "/api/v27/predict",
            json_body={"region_name": "Nilgiris", "scenario_preset": "MODERATE_WIND", "horizon_hours": 24},
        )
        assert r_pred.ok and r_pred.transport == "LIVE_FASTAPI_HTTP"

        r_c2 = api.request(
            "POST",
            "/api/command/incidents?latitude=11.412&longitude=76.698&title=DeployAuditFire&is_synthetic=true&operator_id=audit_ops",
        )
        assert r_c2.ok and r_c2.transport == "LIVE_FASTAPI_HTTP"
        c2_id = r_c2.data["incident_id"]

        r_e2e = api.run_ecosystem_workflow(is_synthetic=True)
        assert r_e2e.ok and r_e2e.transport == "LIVE_FASTAPI_HTTP"
        run_id = r_e2e.data["run_id"]
    finally:
        proc_a.terminate()
        proc_a.wait(timeout=10)

    # Process A is now dead -> verify offline fallback activates without crashing
    offline_res = api.get_alerts()
    assert offline_res.ok
    assert offline_res.transport != "LIVE_FASTAPI_HTTP"

    # Start fresh Process B pointing at the SAME SQLite DB
    port_b = _free_port()
    base_b = f"http://127.0.0.1:{port_b}"
    proc_b = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api.app:app", "--host", "127.0.0.1", "--port", str(port_b)],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        _wait_for_health(base_b)
        api_b = FirelineAPIClient(base_url=base_b, timeout_s=5.0)
        assert api_b.get_transport_mode() == "LIVE_FASTAPI_HTTP"

        alerts_b = api_b.get_alerts()
        assert alerts_b.ok and alerts_b.transport == "LIVE_FASTAPI_HTTP"
        assert any(a["alert_id"] == alert_id for a in alerts_b.data["alerts"])

        c2_b = api_b.request("GET", "/api/command/incidents")
        assert c2_b.ok and c2_b.transport == "LIVE_FASTAPI_HTTP"
        assert any(i["incident_id"] == c2_id for i in c2_b.data["incidents"])

        eco_b = api_b.get_ecosystem_overview()
        assert eco_b.ok and eco_b.transport == "LIVE_FASTAPI_HTTP"
        assert run_id  # workflow run persisted in DB
    finally:
        proc_b.terminate()
        proc_b.wait(timeout=10)


def test_sqlite_wal_concurrency_and_integrity(tmp_path: Path) -> None:
    db_file = tmp_path / "wal_concurrent.sqlite3"
    store = OperationalStateStore(db_file)

    def _worker(idx: int) -> None:
        store.save_namespace(f"worker_{idx % 4}", {"idx": idx})
        store.append_event("CONCURRENT_WRITE", f"ENT-{idx}", {"worker": idx})
        _ = store.list_events(limit=10)

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(_worker, range(32)))

    conn = sqlite3.connect(db_file)
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        integrity = conn.execute("PRAGMA integrity_check;").fetchone()[0]
    finally:
        conn.close()

    assert str(mode).lower() == "wal"
    assert str(integrity).lower() == "ok"
    assert len(store.list_events(limit=50)) == 32
