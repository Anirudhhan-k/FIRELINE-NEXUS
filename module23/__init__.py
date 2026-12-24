"""Module 23 — Production Security, Reliability & Deployment."""

from __future__ import annotations

from .reliability import APIMetricsTracker, BackupManager, RateLimiter, get_system_health
from .security import ROLE_PERMISSIONS, Role, SecurityManager, hash_password, validate_external_url, verify_password

_SECURITY_MGR: SecurityManager | None = None
_BACKUP_MGR: BackupManager | None = None
_METRICS: APIMetricsTracker | None = None
_RATE_LIMITER: RateLimiter | None = None


def get_security_manager() -> SecurityManager:
    global _SECURITY_MGR
    if _SECURITY_MGR is None:
        _SECURITY_MGR = SecurityManager()
    return _SECURITY_MGR


def get_backup_manager() -> BackupManager:
    global _BACKUP_MGR
    if _BACKUP_MGR is None:
        _BACKUP_MGR = BackupManager()
    return _BACKUP_MGR


def get_api_metrics() -> APIMetricsTracker:
    global _METRICS
    if _METRICS is None:
        _METRICS = APIMetricsTracker()
    return _METRICS


def get_rate_limiter() -> RateLimiter:
    global _RATE_LIMITER
    if _RATE_LIMITER is None:
        _RATE_LIMITER = RateLimiter(max_requests=300, window_seconds=60)
    return _RATE_LIMITER


__all__ = [
    "Role",
    "ROLE_PERMISSIONS",
    "hash_password",
    "verify_password",
    "validate_external_url",
    "SecurityManager",
    "RateLimiter",
    "APIMetricsTracker",
    "BackupManager",
    "get_system_health",
    "get_security_manager",
    "get_backup_manager",
    "get_api_metrics",
    "get_rate_limiter",
]
