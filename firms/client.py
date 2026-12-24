from __future__ import annotations

import time as time_module
import urllib.error
import urllib.request
from datetime import date
from typing import Callable

from .config import FIRMSConfig
from .geography import BoundingBox, validate_bounds

BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
Transport = Callable[[str, float], tuple[int, str, dict[str, str]]]


class FIRMSServiceError(RuntimeError):
    def __init__(self, message: str, *, status_code: int | None = None, retryable: bool = False):
        super().__init__(message)
        self.status_code, self.retryable = status_code, retryable


class FIRMSClient:
    SOURCES = (
        "MODIS_NRT",
        "MODIS_SP",
        "VIIRS_SNPP_NRT",
        "VIIRS_SNPP_SP",
        "VIIRS_NOAA20_NRT",
        "VIIRS_NOAA20_SP",
        "VIIRS_NOAA21_NRT",
        "VIIRS_NOAA21_SP",
    )

    def __init__(self, config: FIRMSConfig | None = None, transport: Transport | None = None):
        self.config = config or FIRMSConfig.from_env()
        self._transport = transport or self._request

    def _redact(self, text: str) -> str:
        if self.config.map_key:
            return text.replace(self.config.map_key.strip(), "***")
        return text

    def _request(self, url: str, timeout: float) -> tuple[int, str, dict[str, str]]:
        request = urllib.request.Request(
            url,
            headers={"Accept": "text/csv", "User-Agent": "THE_FIRELINE/11"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return int(response.status), response.read().decode("utf-8-sig"), dict(response.headers)
        except urllib.error.HTTPError as exc:
            body = self._redact(exc.read().decode("utf-8", errors="replace")[:300])
            if exc.code in (401, 403):
                msg = f"FIRMS authentication failed (HTTP {exc.code}): {body}"
            elif exc.code == 429:
                msg = f"FIRMS rate limit exceeded (HTTP 429): {body}"
            elif exc.code == 400:
                msg = f"FIRMS invalid request (HTTP 400): {body}"
            else:
                msg = f"FIRMS HTTP {exc.code}: {body}"
            raise FIRMSServiceError(
                msg,
                status_code=exc.code,
                retryable=exc.code == 429 or exc.code >= 500,
            ) from exc
        except TimeoutError as exc:
            raise FIRMSServiceError(f"FIRMS network timeout: {self._redact(str(exc))}", retryable=True) from exc
        except (urllib.error.URLError, OSError) as exc:
            raise FIRMSServiceError(f"FIRMS request failed: {self._redact(str(exc))}", retryable=True) from exc

    def fetch_area(
        self,
        source: str,
        bounds: BoundingBox | dict[str, float],
        *,
        day_range: int = 1,
        query_date: date | None = None,
    ) -> str:
        if not self.config.configured:
            raise FIRMSServiceError(
                "NASA_FIRMS_MAP_KEY/FIRMS_MAP_KEY is not configured or FIRMS_ENABLED is false"
            )
        if source not in self.SOURCES:
            raise ValueError(f"unsupported FIRMS source: {source}")
        if not 1 <= day_range <= 5:
            raise ValueError("FIRMS day_range must be 1..5")
        area = validate_bounds(bounds).as_api_area()
        suffix = f"/{query_date.isoformat()}" if query_date else ""
        key = self.config.map_key.strip()  # type: ignore[union-attr]
        url = f"{BASE_URL}/{key}/{source}/{area}/{day_range}{suffix}"
        last: FIRMSServiceError | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                status, payload, _headers = self._transport(url, self.config.timeout_seconds)
                if status == 401 or status == 403:
                    raise FIRMSServiceError(f"FIRMS authentication failed (HTTP {status})", status_code=status, retryable=False)
                if status == 429:
                    raise FIRMSServiceError("FIRMS rate limit exceeded (HTTP 429)", status_code=429, retryable=True)
                if status >= 400:
                    raise FIRMSServiceError(
                        f"FIRMS HTTP {status}",
                        status_code=status,
                        retryable=status >= 500,
                    )
                stripped = payload.strip()
                lowered = stripped.lower()
                if "invalid map_key" in lowered or "invalid api key" in lowered:
                    raise FIRMSServiceError("FIRMS authentication failed: invalid MAP_KEY", status_code=403, retryable=False)
                if "exceeded" in lowered and "latitude" not in lowered:
                    raise FIRMSServiceError("FIRMS rate limit exceeded", status_code=429, retryable=True)
                return payload
            except FIRMSServiceError as exc:
                last = exc
                if not exc.retryable or attempt >= self.config.max_retries:
                    raise
                time_module.sleep(self.config.retry_backoff_seconds * (2 ** attempt))
        raise last or FIRMSServiceError("FIRMS request failed")
