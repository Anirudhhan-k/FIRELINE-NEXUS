from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_PLACEHOLDER_KEYS = {"", "your_nasa_firms_map_key", "changeme", "none", "null"}
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _read_dotenv_vars(env_path: Path | None = None) -> dict[str, str]:
    """Parse key=value pairs from .env, stripping whitespace around keys and quotes."""
    path = env_path or (_PROJECT_ROOT / ".env")
    if not path.is_file():
        return {}
    parsed: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        clean_key = key.strip()
        clean_val = value.strip().strip('"').strip("'").strip()
        if clean_key:
            parsed[clean_key] = clean_val
    return parsed


@dataclass(frozen=True)
class FIRMSConfig:
    """Runtime configuration. The MAP_KEY is intentionally never serialized."""

    map_key: str | None
    timeout_seconds: float = 20.0
    max_retries: int = 3
    retry_backoff_seconds: float = 1.0
    enabled: bool = True
    default_source: str = "VIIRS_SNPP_NRT"

    @classmethod
    def from_env(cls, env_path: Path | None = None) -> "FIRMSConfig":
        dotenv = _read_dotenv_vars(env_path)

        def _get(name: str, default: str | None = None) -> str | None:
            val = os.getenv(name)
            if val is not None and val.strip() != "":
                return val.strip()
            if name in dotenv and dotenv[name] != "":
                return dotenv[name]
            return default

        raw_timeout = _get("NASA_FIRMS_TIMEOUT_SECONDS", "20") or "20"
        raw_retries = _get("NASA_FIRMS_MAX_RETRIES", "3") or "3"
        raw_backoff = _get("NASA_FIRMS_RETRY_BACKOFF_SECONDS", "1") or "1"
        try:
            timeout = float(raw_timeout)
            retries = int(raw_retries)
            backoff = float(raw_backoff)
        except ValueError as exc:
            raise ValueError("NASA_FIRMS_TIMEOUT_SECONDS/MAX_RETRIES must be numeric") from exc
        if timeout <= 0 or retries < 0 or backoff < 0:
            raise ValueError("NASA FIRMS timeout must be positive and retries/backoff non-negative")
        enabled_raw = (_get("FIRMS_ENABLED", "true") or "true").strip().lower()
        enabled = enabled_raw not in {"0", "false", "no", "off"}

        # Respect explicit os.environ aliases first before falling back to .env
        raw_key = os.getenv("NASA_FIRMS_MAP_KEY") or os.getenv("FIRMS_MAP_KEY")
        if not raw_key or not raw_key.strip():
            raw_key = dotenv.get("NASA_FIRMS_MAP_KEY") or dotenv.get("FIRMS_MAP_KEY")
        clean_key = raw_key.strip() if raw_key else None
        if clean_key and clean_key.lower() in _PLACEHOLDER_KEYS:
            clean_key = None

        return cls(
            map_key=clean_key,
            timeout_seconds=timeout,
            max_retries=retries,
            retry_backoff_seconds=backoff,
            enabled=enabled,
            default_source=_get("FIRMS_DEFAULT_SOURCE", "VIIRS_SNPP_NRT") or "VIIRS_SNPP_NRT",
        )

    @property
    def configured(self) -> bool:
        if not self.enabled or not self.map_key:
            return False
        return self.map_key.strip().lower() not in _PLACEHOLDER_KEYS
