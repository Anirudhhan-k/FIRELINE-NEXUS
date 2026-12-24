from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.app import app
from firms import (
    FIRMSClient,
    FIRMSConfig,
    FIRMSServiceError,
    LiveDataState,
    MultiSatelliteFIRMSService,
    NILGIRIS_BOUNDS,
    ObservationStore,
    SOUTH_INDIA_BOUNDS,
    compare_satellite_sources,
)

HEADER = "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"


def _csv_row(lat: float, lon: float, acq_date: str, acq_time: str, sat: str, instr: str, frp: float, conf: str = "high") -> str:
    return f"{lat},{lon},340.0,0.4,0.4,{acq_date},{acq_time},{sat},{instr},{conf},2.0NRT,295.0,{frp},D\n"


def test_multi_source_live_data_available_and_corroboration(tmp_path: Path):
    today = datetime.now(timezone.utc).date().isoformat()

    def transport(url: str, timeout: float):
        if "/MODIS_NRT/" in url:
            return 200, HEADER + _csv_row(11.4100, 76.7000, today, "0540", "Terra", "MODIS", 22.0, "85"), {}
        if "/VIIRS_NOAA21_NRT/" in url:
            return 200, HEADER + _csv_row(11.4110, 76.7010, today, "0550", "N21", "VIIRS", 18.5, "high"), {}
        return 200, HEADER, {}

    store = ObservationStore(tmp_path / "obs.sqlite3")
    try:
        svc = MultiSatelliteFIRMSService(FIRMSClient(FIRMSConfig("k"), transport=transport), store)
        res = svc.fetch_live(region_name="Nilgiris", window_label="24h")
        assert res["status"] == LiveDataState.LIVE_DATA_AVAILABLE.value
        assert res["freshness_state"] == "live"
        assert res["deduplicated_count"] == 2
        assert res["source_counts"]["MODIS_NRT"] == 1
        assert res["source_counts"]["VIIRS_NOAA21_NRT"] == 1
        assert res["corroborations"]["corroboration_count"] == 1
        assert "never merged" in res["corroborations"]["clustering_note"].lower()
    finally:
        store.close()


def test_http_200_empty_returns_no_active_detections_not_error(tmp_path: Path):
    def transport(url: str, timeout: float):
        return 200, HEADER, {}

    store = ObservationStore(tmp_path / "empty.sqlite3")
    try:
        svc = MultiSatelliteFIRMSService(FIRMSClient(FIRMSConfig("k"), transport=transport), store)
        res = svc.fetch_live(region_name="Nilgiris", window_label="24h")
        assert res["status"] == LiveDataState.NO_ACTIVE_DETECTIONS.value
        assert res["errors"] == {}
        assert res["deduplicated_count"] == 0
    finally:
        store.close()


def test_partial_satellite_source_failure(tmp_path: Path):
    today = datetime.now(timezone.utc).date().isoformat()

    def transport(url: str, timeout: float):
        if "/MODIS_NRT/" in url:
            return 503, "Service Unavailable", {}
        if "/VIIRS_NOAA21_NRT/" in url:
            return 200, HEADER + _csv_row(11.41, 76.70, today, "0540", "N21", "VIIRS", 12.0), {}
        return 200, HEADER, {}

    store = ObservationStore(tmp_path / "partial.sqlite3")
    try:
        svc = MultiSatelliteFIRMSService(
            FIRMSClient(FIRMSConfig("k", max_retries=0), transport=transport), store
        )
        res = svc.fetch_live(region_name="Nilgiris", window_label="24h")
        assert res["status"] == LiveDataState.PARTIAL_DATA.value
        assert "MODIS_NRT" in res["errors"]
        assert res["source_statuses"]["MODIS_NRT"]["status"] == "error"
        assert res["source_statuses"]["VIIRS_NOAA21_NRT"]["status"] == "ok"
        assert res["deduplicated_count"] == 1
    finally:
        store.close()


def test_complete_source_failure_and_stale_cache_fallback(tmp_path: Path):
    today = datetime.now(timezone.utc).date().isoformat()

    def ok_transport(url: str, timeout: float):
        if "/VIIRS_NOAA21_NRT/" in url:
            return 200, HEADER + _csv_row(11.41, 76.70, today, "0540", "N21", "VIIRS", 14.0), {}
        return 200, HEADER, {}

    def fail_transport(url: str, timeout: float):
        raise FIRMSServiceError("timeout", retryable=False)

    # 1. No prior data + all sources fail -> DATA_SOURCE_UNAVAILABLE
    empty_store = ObservationStore(tmp_path / "none.sqlite3")
    try:
        svc_none = MultiSatelliteFIRMSService(
            FIRMSClient(FIRMSConfig("k", max_retries=0), transport=fail_transport), empty_store
        )
        res_none = svc_none.fetch_live(region_name="Nilgiris", window_label="24h")
        assert res_none["status"] == LiveDataState.DATA_SOURCE_UNAVAILABLE.value
        assert res_none["freshness_state"] == "unavailable"
    finally:
        empty_store.close()

    # 2. Prior data exists + all sources fail -> STALE_DATA
    stale_store = ObservationStore(tmp_path / "stale.sqlite3")
    try:
        svc_ok = MultiSatelliteFIRMSService(FIRMSClient(FIRMSConfig("k"), transport=ok_transport), stale_store)
        svc_ok.fetch_live(region_name="Nilgiris", window_label="24h")

        svc_fail = MultiSatelliteFIRMSService(
            FIRMSClient(FIRMSConfig("k", max_retries=0), transport=fail_transport), stale_store
        )
        res_stale = svc_fail.fetch_live(region_name="Nilgiris", window_label="24h", force_refresh=True)
        assert res_stale["status"] == LiveDataState.STALE_DATA.value
        assert res_stale["freshness_state"] == "stale"
        assert res_stale["deduplicated_count"] == 1
    finally:
        stale_store.close()


def test_ttl_cache_avoids_redundant_requests(tmp_path: Path):
    calls = 0

    def transport(url: str, timeout: float):
        nonlocal calls
        calls += 1
        return 200, HEADER, {}

    store = ObservationStore(tmp_path / "cache.sqlite3")
    try:
        svc = MultiSatelliteFIRMSService(
            FIRMSClient(FIRMSConfig("k"), transport=transport), store, cache_ttl_seconds=300.0
        )
        r1 = svc.fetch_live(region_name="Nilgiris", window_label="24h")
        r2 = svc.fetch_live(region_name="Nilgiris", window_label="24h")
        assert calls == 4  # 4 sources once
        assert r1["freshness_state"] == "live"
        assert r2["freshness_state"] == "cached"
    finally:
        store.close()


def test_30_day_window_chunks_into_5_day_requests():
    chunks = MultiSatelliteFIRMSService._chunk_windows(30)
    assert len(chunks) == 6
    assert all(1 <= span <= 5 for span, _ in chunks)
    assert sum(span for span, _ in chunks) == 30


def test_api_firms_live_endpoint_contract(tmp_path: Path, monkeypatch):
    today = datetime.now(timezone.utc).date().isoformat()
    store = ObservationStore(tmp_path / "api_live.sqlite3")

    def fake_fetch(self, source, bounds, *, day_range=1, query_date=None):
        if source == "MODIS_NRT":
            return HEADER + _csv_row(11.42, 76.71, today, "0600", "Terra", "MODIS", 25.0)
        return HEADER

    monkeypatch.setattr("api.app._SESSION", {"firms_store": store})
    monkeypatch.setattr("firms.client.FIRMSClient.fetch_area", fake_fetch)
    monkeypatch.setenv("NASA_FIRMS_MAP_KEY", "test-key-123")
    try:
        client = TestClient(app)
        resp = client.get("/api/firms/live?region=Nilgiris&window=24h")
        assert resp.status_code == 200
        data = resp.json()
        for key in (
            "status",
            "freshness_state",
            "region",
            "window_label",
            "source_statuses",
            "source_counts",
            "total_raw_observations",
            "deduplicated_count",
            "corroborations",
            "last_successful_refresh_utc",
            "data_age_seconds",
            "errors",
            "observations",
        ):
            assert key in data
        assert data["status"] == LiveDataState.LIVE_DATA_AVAILABLE.value
        assert data["deduplicated_count"] == 1
    finally:
        store.close()


def test_frontend_empty_state_and_unavailable_state():
    import sys
    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import maplibre_fire_map_v4 as m4

    captured: list[str] = []
    with patch.object(m4.st, "iframe", side_effect=lambda html, **kw: captured.append(html)):
        m4.render_maplibre_fire_map([], state_label="NO_ACTIVE_DETECTIONS")
        assert "Empty live-data state — not a zero-fire claim" in captured[-1]

        m4.render_maplibre_fire_map([], state_label="DATA_SOURCE_UNAVAILABLE", diagnostic="HTTP 403")
        assert "NASA FIRMS DATA SOURCE UNAVAILABLE" in captured[-1]
