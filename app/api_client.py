"""FastAPI client bridge for FIRELINE NEXUS.

Prefers live HTTP (`FIRELINE_API_URL`) when configured and reachable; otherwise routes
through FastAPI's in-process ASGI `TestClient` (when `httpx2` is installed) or direct
FastAPI route-handler dispatch with structured error handling and logging.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import logging
import os
from typing import Any
from urllib.error import URLError
from urllib.request import Request, urlopen
import uuid

logger = logging.getLogger("fireline.api_client")


@dataclass
class APIResponse:
    ok: bool
    status_code: int
    data: Any
    transport: str
    error: str | None = None


class FirelineAPIClient:
    """Unified API client connecting FIRELINE NEXUS UI to FastAPI endpoints."""

    def __init__(self, base_url: str | None = None, *, timeout_s: float = 4.0) -> None:
        self.base_url = (base_url or os.getenv("FIRELINE_API_URL") or "").strip().rstrip("/")
        self.timeout_s = float(timeout_s)
        self._test_client: Any = None
        self._fastapi_app: Any = None

    def _get_fastapi_app(self):
        if self._fastapi_app is None:
            from api.app import app as fastapi_app

            self._fastapi_app = fastapi_app
        return self._fastapi_app

    def _get_test_client(self):
        if self._test_client is not None:
            return self._test_client
        try:
            from fastapi.testclient import TestClient

            self._test_client = TestClient(self._get_fastapi_app())
        except Exception:
            self._test_client = False
        return self._test_client

    def _http_request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> APIResponse | None:
        if not self.base_url:
            return None
        url = f"{self.base_url}{path}"
        headers = {
            "Accept": "application/json",
            "X-Correlation-ID": f"nexus-{uuid.uuid4().hex[:8]}",
        }
        body = None
        if payload is not None:
            body = json.dumps(payload, default=str).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = Request(url, data=body, headers=headers, method=method.upper())
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                return APIResponse(
                    ok=200 <= resp.status < 300,
                    status_code=int(resp.status),
                    data=json.loads(raw) if raw else {},
                    transport="LIVE_FASTAPI_HTTP",
                )
        except (URLError, TimeoutError, OSError, ValueError) as exc:
            logger.warning("FastAPI HTTP request failed (%s %s): %s", method, path, exc)
            return None

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        fallback_fn=None,
    ) -> APIResponse:
        # 1. Live FastAPI HTTP if configured and reachable
        live_res = self._http_request(method, path, json_body)
        if live_res is not None:
            return live_res

        # 2. In-process FastAPI TestClient (full ASGI/Pydantic/middleware pipeline)
        tc = self._get_test_client()
        if tc is not False:
            try:
                resp = tc.request(method.upper(), path, json=json_body)
                data = resp.json() if resp.content else {}
                return APIResponse(
                    ok=200 <= resp.status_code < 300,
                    status_code=int(resp.status_code),
                    data=data,
                    transport="IN_PROCESS_FASTAPI",
                    error=None if resp.status_code < 400 else str(data.get("detail", resp.text)),
                )
            except Exception as exc:
                logger.exception("In-process FastAPI call failed (%s %s)", method, path)
                return APIResponse(ok=False, status_code=500, data={}, transport="IN_PROCESS_FASTAPI", error=str(exc))

        # 3. Direct fallback when TestClient (httpx2) is not installed in the UI runtime
        if callable(fallback_fn):
            try:
                return APIResponse(ok=True, status_code=200, data=fallback_fn(), transport="FASTAPI_DIRECT_FALLBACK")
            except Exception as exc:
                logger.exception("Fallback handler failed (%s %s)", method, path)
                return APIResponse(ok=False, status_code=500, data={}, transport="FASTAPI_DIRECT_FALLBACK", error=str(exc))

        return APIResponse(ok=False, status_code=503, data={}, transport="UNAVAILABLE", error="FastAPI unavailable")

    def get_transport_mode(self) -> str:
        res = self.request("GET", "/health", fallback_fn=lambda: {"status": "ok"})
        return res.transport

    def get_command_overview(self) -> APIResponse:
        from module24 import get_module24_command_center

        return self.request("GET", "/api/v24/overview", fallback_fn=lambda: get_module24_command_center().get_operational_overview())

    def get_alerts(self) -> APIResponse:
        from module28 import get_module28_engine

        return self.request("GET", "/api/v28/alerts", fallback_fn=lambda: {"alerts": get_module28_engine().list_alerts()})

    def evaluate_alert(self, payload: dict[str, Any]) -> APIResponse:
        from module28 import get_module28_engine

        return self.request("POST", "/api/v28/evaluate", json_body=payload, fallback_fn=lambda: get_module28_engine().evaluate_and_generate_alert(**payload))

    def get_resources(self) -> APIResponse:
        from module30 import get_module30_engine

        return self.request("GET", "/api/v30/resources", fallback_fn=lambda: {"resources": get_module30_engine().search_resources()})

    def recommend_deployment(self, incident_id: str, category: str = "fire_vehicle") -> APIResponse:
        from module30 import get_module30_engine

        return self.request(
            "POST",
            f"/api/v30/deployments/recommend?incident_id={incident_id}&category={category}",
            fallback_fn=lambda: get_module30_engine().recommend_for_incident(incident_id, category=category),
        )

    def get_ecosystem_overview(self) -> APIResponse:
        from module40 import get_module40_engine

        return self.request("GET", "/api/ecosystem/overview", fallback_fn=lambda: get_module40_engine().get_ecosystem_overview())

    def run_ecosystem_workflow(self, *, is_synthetic: bool = True) -> APIResponse:
        from module40 import get_module40_engine

        return self.request(
            "POST",
            "/api/ecosystem/workflow/e2e",
            json_body={"is_synthetic": is_synthetic},
            fallback_fn=lambda: get_module40_engine().run_end_to_end_workflow(is_synthetic=is_synthetic),
        )

    def get_system_health(self) -> APIResponse:
        from module23 import get_api_metrics, get_security_manager, get_system_health

        return self.request(
            "GET",
            "/api/v23/health",
            fallback_fn=lambda: {"health": get_system_health(metrics=get_api_metrics()), "security": get_security_manager().summary_stats()},
        )


_CLIENT: FirelineAPIClient | None = None


def get_api_client() -> FirelineAPIClient:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = FirelineAPIClient()
    return _CLIENT
