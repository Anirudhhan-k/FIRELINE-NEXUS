from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import app
from module23 import (
    BackupManager,
    RateLimiter,
    Role,
    SecurityManager,
    hash_password,
    validate_external_url,
    verify_password,
)


def test_scrypt_password_hashing_and_brute_force_lockout() -> None:
    h = hash_password("StrongPass#2026")
    assert verify_password("StrongPass#2026", h) is True
    assert verify_password("WrongPass", h) is False

    sec = SecurityManager(max_failed_attempts=3, lockout_seconds=60)
    for _ in range(3):
        with pytest.raises(PermissionError):
            sec.authenticate("viewer", "bad_password")
    with pytest.raises(PermissionError, match="locked"):
        sec.authenticate("viewer", "FirelineView#2026")


def test_rbac_enforcement_and_audit_log() -> None:
    sec = SecurityManager()
    viewer_tok = sec.authenticate("viewer", "FirelineView#2026")["access_token"]
    admin_tok = sec.authenticate("admin", "FirelineAdmin#2026")["access_token"]

    with pytest.raises(PermissionError):
        sec.authorize(viewer_tok, "user_manage", resource="users")
    with pytest.raises(PermissionError):
        sec.authorize(viewer_tok, "emergency_approve", resource="dispatch")

    sess = sec.authorize(admin_tok, "user_manage", resource="users")
    assert sess["role"] == Role.ADMINISTRATOR.value
    assert len(sec.query_audit_logs(result_filter="DENIED")) >= 2
    assert sec.logout(admin_tok) is True
    with pytest.raises(PermissionError):
        sec.validate_session(admin_tok)


def test_ssrf_guard_and_rate_limiter() -> None:
    assert validate_external_url("https://firms.modaps.eosdis.nasa.gov/api/area") is True
    with pytest.raises(ValueError):
        validate_external_url("http://127.0.0.1:8000/secret")
    with pytest.raises(ValueError):
        validate_external_url("https://169.254.169.254/latest/meta-data")

    rl = RateLimiter(max_requests=2, window_seconds=60)
    assert rl.check("c1") is True
    assert rl.check("c1") is True
    assert rl.check("c1") is False


def test_backup_verify_and_restore_with_confirmation(tmp_path: Path) -> None:
    db_file = tmp_path / "obs.sqlite3"
    import sqlite3

    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE t (x INT)")
    conn.execute("INSERT INTO t VALUES (42)")
    conn.commit()
    conn.close()

    bm = BackupManager(db_path=db_file, backup_root=tmp_path / "backups", keep_last=3)
    mf = bm.create_backup(actor="admin")
    bid = mf["backup_id"]
    ver = bm.verify_backup(bid)
    assert ver["integrity_valid"] is True

    # Must refuse restore without explicit confirm=True
    with pytest.raises(ValueError):
        bm.restore_backup(bid, confirm=False)
    rest = bm.restore_backup(bid, confirm=True)
    assert rest["restored"] is True


def test_deployment_files_and_module23_api() -> None:
    root = Path(__file__).resolve().parents[1]
    assert (root / "Dockerfile").is_file()
    assert (root / "docker-compose.yml").is_file()
    assert (root / ".env.example").is_file()
    assert (root / "docs" / "MODULE_23_SECURITY_DEPLOYMENT.md").is_file()

    client = TestClient(app)
    r_h = client.get("/api/v23/health")
    assert r_h.status_code == 200
    assert "X-Correlation-ID" in r_h.headers
    assert "map_key" not in r_h.text.lower()
    assert client.get("/api/v23/ready").status_code == 200

    # Unauthorized access blocked
    assert client.get("/api/v23/users").status_code == 403
    v_tok = client.post("/api/v23/auth/login", json={"username": "viewer", "password": "FirelineView#2026"}).json()["access_token"]
    assert client.get("/api/v23/users", headers={"Authorization": f"Bearer {v_tok}"}).status_code == 403

    a_tok = client.post("/api/v23/auth/login", json={"username": "admin", "password": "FirelineAdmin#2026"}).json()["access_token"]
    assert client.get("/api/v23/users", headers={"Authorization": f"Bearer {a_tok}"}).status_code == 200
    assert client.get("/api/v23/audit", headers={"Authorization": f"Bearer {a_tok}"}).status_code == 200
    r_bkp = client.post("/api/v23/backups/create", headers={"Authorization": f"Bearer {a_tok}"})
    assert r_bkp.status_code == 200
    bid = r_bkp.json()["backup"]["backup_id"]
    assert client.post(f"/api/v23/backups/{bid}/verify", headers={"Authorization": f"Bearer {a_tok}"}).status_code == 200
