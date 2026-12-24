"""Authentication, scrypt password hashing, RBAC, brute-force protection, SSRF guard & audit log."""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import os
import secrets
import socket
import time
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from urllib.parse import urlparse


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Role(str, Enum):
    ADMINISTRATOR = "Administrator"
    EMERGENCY_OFFICER = "Emergency Operations Officer"
    ANALYST = "GIS / Intelligence Analyst"
    SIM_OPERATOR = "Simulation Operator"
    VIEWER = "Viewer"


ROLE_PERMISSIONS: dict[Role, set[str]] = {
    Role.ADMINISTRATOR: {
        "user_manage",
        "config_manage",
        "backup_manage",
        "emergency_approve",
        "simulation_run",
        "data_export",
        "audit_read",
        "view",
    },
    Role.EMERGENCY_OFFICER: {
        "emergency_approve",
        "simulation_run",
        "data_export",
        "audit_read",
        "view",
    },
    Role.ANALYST: {"simulation_run", "data_export", "view"},
    Role.SIM_OPERATOR: {"simulation_run", "view"},
    Role.VIEWER: {"view"},
}


def hash_password(password: str, *, salt: bytes | None = None) -> str:
    """Hash password with scrypt (salt$hex_digest)."""
    if len(password) < 8:
        raise ValueError("Password must be at least 8 characters.")
    salt_b = salt or secrets.token_bytes(16)
    dk = hashlib.scrypt(password.encode("utf-8"), salt=salt_b, n=2**14, r=8, p=1, dklen=32)
    return f"{salt_b.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        salt_hex, dk_hex = stored_hash.split("$", 1)
        salt_b = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(dk_hex)
    except (ValueError, TypeError):
        return False
    actual = hashlib.scrypt(password.encode("utf-8"), salt=salt_b, n=2**14, r=8, p=1, dklen=32)
    return hmac.compare_digest(actual, expected)


def validate_external_url(url: str) -> bool:
    """Reject non-HTTPS schemes and private/loopback/link-local IP targets (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError("Only public HTTPS URLs are permitted.")
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("Loopback hosts are blocked.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("Private or reserved IP ranges are blocked.")
    except ValueError as exc:
        if "blocked" in str(exc):
            raise
        # Hostname: resolve only if needed; avoid network crash if offline
        try:
            for info in socket.getaddrinfo(host, None):
                addr = ipaddress.ip_address(info[4][0])
                if addr.is_private or addr.is_loopback or addr.is_link_local:
                    raise ValueError("Hostname resolves to private/loopback IP.")
        except socket.gaierror:
            pass
    return True


class SecurityManager:
    """Centralized auth, RBAC, brute-force lockout, session expiry & audit logging."""

    def __init__(
        self,
        *,
        max_failed_attempts: int = 5,
        lockout_seconds: int = 300,
        session_ttl_seconds: int = 3600,
    ) -> None:
        self.max_failed_attempts = max_failed_attempts
        self.lockout_seconds = lockout_seconds
        self.session_ttl_seconds = session_ttl_seconds
        self._users: dict[str, dict[str, Any]] = {}
        self._sessions: dict[str, dict[str, Any]] = {}
        self._failed_attempts: dict[str, list[float]] = {}
        self._locked_until: dict[str, float] = {}
        self._audit_log: list[dict[str, Any]] = []
        self._bootstrap_default_users()

    def _bootstrap_default_users(self) -> None:
        # Use env override in production; deterministic demo credentials only in local dev
        admin_pw = os.getenv("FIRELINE_ADMIN_PASSWORD") or "FirelineAdmin#2026"
        officer_pw = os.getenv("FIRELINE_OFFICER_PASSWORD") or "FirelineOps#2026"
        viewer_pw = os.getenv("FIRELINE_VIEWER_PASSWORD") or "FirelineView#2026"
        self.create_user("admin", admin_pw, Role.ADMINISTRATOR, actor="system_bootstrap")
        self.create_user("officer", officer_pw, Role.EMERGENCY_OFFICER, actor="system_bootstrap")
        self.create_user("viewer", viewer_pw, Role.VIEWER, actor="system_bootstrap")

    def _record_audit(
        self,
        *,
        actor: str,
        action: str,
        resource: str,
        result: str,
        correlation_id: str = "",
        detail: str = "",
    ) -> None:
        self._audit_log.append(
            {
                "audit_id": f"SEC-{len(self._audit_log) + 1:05d}",
                "timestamp_utc": utc_now_iso(),
                "correlation_id": correlation_id or secrets.token_hex(6),
                "actor": actor,
                "action": action,
                "resource": resource,
                "result": result,
                "detail": detail,
            }
        )

    def create_user(self, username: str, password: str, role: Role | str, *, actor: str = "admin") -> dict[str, Any]:
        uname = username.strip().lower()
        if not uname or len(uname) < 3:
            raise ValueError("Username must be at least 3 characters.")
        r = Role(role)
        self._users[uname] = {
            "username": uname,
            "password_hash": hash_password(password),
            "role": r.value,
            "active": True,
            "created_at_utc": utc_now_iso(),
        }
        self._record_audit(actor=actor, action="USER_CREATED", resource=uname, result="SUCCESS", detail=f"role={r.value}")
        return {"username": uname, "role": r.value, "active": True}

    def assign_role(self, username: str, role: Role | str, *, actor: str) -> dict[str, Any]:
        uname = username.strip().lower()
        if uname not in self._users:
            raise KeyError(f"Unknown user: {uname}")
        r = Role(role)
        self._users[uname]["role"] = r.value
        self._record_audit(actor=actor, action="ROLE_ASSIGNED", resource=uname, result="SUCCESS", detail=f"role={r.value}")
        return {"username": uname, "role": r.value, "active": self._users[uname]["active"]}

    def authenticate(self, username: str, password: str, *, correlation_id: str = "") -> dict[str, Any]:
        uname = username.strip().lower()
        now = time.time()
        locked_until = self._locked_until.get(uname, 0.0)
        if now < locked_until:
            self._record_audit(actor=uname, action="LOGIN", resource="session", result="DENIED", correlation_id=correlation_id, detail="account_locked")
            raise PermissionError("Account temporarily locked due to repeated failed login attempts.")

        user = self._users.get(uname)
        if user is None or not user["active"] or not verify_password(password, user["password_hash"]):
            attempts = [t for t in self._failed_attempts.get(uname, []) if now - t < self.lockout_seconds]
            attempts.append(now)
            self._failed_attempts[uname] = attempts
            if len(attempts) >= self.max_failed_attempts:
                self._locked_until[uname] = now + self.lockout_seconds
            self._record_audit(actor=uname, action="LOGIN", resource="session", result="FAILURE", correlation_id=correlation_id, detail="invalid_credentials")
            raise PermissionError("Invalid username or password.")

        self._failed_attempts.pop(uname, None)
        self._locked_until.pop(uname, None)
        token = secrets.token_urlsafe(32)
        expires_at = now + self.session_ttl_seconds
        self._sessions[token] = {
            "username": uname,
            "role": user["role"],
            "expires_at": expires_at,
            "created_at_utc": utc_now_iso(),
        }
        self._record_audit(actor=uname, action="LOGIN", resource="session", result="SUCCESS", correlation_id=correlation_id)
        return {
            "access_token": token,
            "token_type": "bearer",
            "username": uname,
            "role": user["role"],
            "permissions": sorted(ROLE_PERMISSIONS[Role(user["role"])]),
            "expires_in_seconds": self.session_ttl_seconds,
        }

    def logout(self, token: str, *, correlation_id: str = "") -> bool:
        sess = self._sessions.pop(token, None)
        if sess:
            self._record_audit(actor=sess["username"], action="LOGOUT", resource="session", result="SUCCESS", correlation_id=correlation_id)
            return True
        return False

    def validate_session(self, token: str | None) -> dict[str, Any]:
        if not token or token not in self._sessions:
            raise PermissionError("Authentication required: missing or invalid token.")
        sess = self._sessions[token]
        if time.time() > float(sess["expires_at"]):
            self._sessions.pop(token, None)
            raise PermissionError("Session expired; please log in again.")
        return sess

    def authorize(self, token: str | None, permission: str, *, resource: str = "", correlation_id: str = "") -> dict[str, Any]:
        sess = self.validate_session(token)
        role = Role(sess["role"])
        allowed = ROLE_PERMISSIONS.get(role, set())
        if permission not in allowed:
            self._record_audit(
                actor=sess["username"],
                action=f"PERMISSION_CHECK:{permission}",
                resource=resource,
                result="DENIED",
                correlation_id=correlation_id,
                detail=f"role={role.value}",
            )
            raise PermissionError(f"Role '{role.value}' lacks permission '{permission}'.")
        return sess

    def list_users(self) -> list[dict[str, Any]]:
        return [
            {
                "username": u["username"],
                "role": u["role"],
                "active": u["active"],
                "created_at_utc": u["created_at_utc"],
                "permissions": sorted(ROLE_PERMISSIONS[Role(u["role"])]),
            }
            for u in self._users.values()
        ]

    def query_audit_logs(
        self,
        *,
        action_filter: str | None = None,
        result_filter: str | None = None,
        actor_filter: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        rows = list(self._audit_log)
        if action_filter:
            rows = [r for r in rows if action_filter.lower() in r["action"].lower()]
        if result_filter:
            rows = [r for r in rows if r["result"] == result_filter]
        if actor_filter:
            rows = [r for r in rows if actor_filter.lower() in r["actor"].lower()]
        return rows[-limit:]

    def summary_stats(self) -> dict[str, Any]:
        return {
            "total_users": len(self._users),
            "active_sessions": len(self._sessions),
            "failed_logins": sum(1 for r in self._audit_log if r["action"] == "LOGIN" and r["result"] in {"FAILURE", "DENIED"}),
            "permission_denials": sum(1 for r in self._audit_log if r["result"] == "DENIED"),
            "locked_accounts": [u for u, ts in self._locked_until.items() if ts > time.time()],
        }
