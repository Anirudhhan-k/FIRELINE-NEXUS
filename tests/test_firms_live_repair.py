from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pytest

from firms.client import FIRMSClient, FIRMSServiceError
from firms.config import FIRMSConfig
from firms.geography import INDIA_BOUNDS, NILGIRIS_BOUNDS, SOUTH_INDIA_BOUNDS, filter_bounds
from firms.models import parse_firms_csv
from firms.pipeline import FIRMSIngestionPipeline
from firms.storage import ObservationStore

SAMPLE_CSV = (
    "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
    "11.4100,76.7000,340.5,0.4,0.4,2026-12-20,0542,N,VIIRS,high,2.0NRT,295.1,18.4,D\n"
    "12.9700,77.5900,331.2,0.5,0.5,2026-12-19,1120,N,VIIRS,nominal,2.0NRT,290.0,6.2,N\n"
)


def test_missing_and_placeholder_api_key(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("NASA_FIRMS_MAP_KEY", raising=False)
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("NASA_FIRMS_MAP_KEY=your_nasa_firms_map_key\n", encoding="utf-8")
    cfg = FIRMSConfig.from_env(env_path=env_file)
    assert cfg.configured is False
    with pytest.raises(FIRMSServiceError, match="not configured"):
        FIRMSClient(cfg).fetch_area("VIIRS_SNPP_NRT", NILGIRIS_BOUNDS)


def test_dotenv_key_with_whitespace_loaded_cleanly(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("NASA_FIRMS_MAP_KEY", raising=False)
    monkeypatch.delenv("FIRMS_MAP_KEY", raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("NASA_FIRMS_MAP_KEY = abcdef1234567890abcdef1234567890 \n", encoding="utf-8")
    cfg = FIRMSConfig.from_env(env_path=env_file)
    assert cfg.configured is True
    assert cfg.map_key == "abcdef1234567890abcdef1234567890"


def test_successful_api_response_and_sqlite_persistence(tmp_path: Path):
    def transport(url, timeout):
        return 200, SAMPLE_CSV, {}

    store = ObservationStore(tmp_path / "obs.sqlite3")
    try:
        pipeline = FIRMSIngestionPipeline(
            FIRMSClient(FIRMSConfig("valid-key"), transport=transport), store
        )
        res = pipeline.ingest("VIIRS_NOAA21_NRT", SOUTH_INDIA_BOUNDS, day_range=5)
        assert res["fetched"] == 2
        assert res["accepted"] == 2
        assert res["added"] == 2
        assert store.count() == 2
        rows = store.list_recent()
        assert len(rows) == 2
        status = store.last_ingestion_status()
        assert status["observation_count"] == 2
        assert status["last_source"] == "VIIRS_NOAA21_NRT"
        assert status["last_fetched_at_utc"] is not None
    finally:
        store.close()


def test_empty_api_response_header_only_and_blank():
    header_only = "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_ti5,frp,daynight\n"
    assert parse_firms_csv(header_only, "VIIRS_SNPP_NRT") == []
    assert parse_firms_csv("   \n", "VIIRS_SNPP_NRT") == []


def test_authentication_failure_http_and_body_without_leaking_key():
    def transport_403(url, timeout):
        return 403, "Forbidden", {}

    client_403 = FIRMSClient(FIRMSConfig("secret123", max_retries=0), transport=transport_403)
    with pytest.raises(FIRMSServiceError, match="authentication failed") as exc_info:
        client_403.fetch_area("VIIRS_SNPP_NRT", NILGIRIS_BOUNDS)
    assert "secret123" not in str(exc_info.value)

    def transport_200_bad_key(url, timeout):
        return 200, "Invalid MAP_KEY.", {}

    client_200 = FIRMSClient(FIRMSConfig("secret123", max_retries=0), transport=transport_200_bad_key)
    with pytest.raises(FIRMSServiceError, match="invalid MAP_KEY"):
        client_200.fetch_area("VIIRS_SNPP_NRT", NILGIRIS_BOUNDS)


def test_rate_limiting_and_network_timeout(monkeypatch):
    monkeypatch.setattr("firms.client.time_module.sleep", lambda _: None)

    def transport_429(url, timeout):
        return 429, "Too Many Requests", {}

    with pytest.raises(FIRMSServiceError, match="rate limit"):
        FIRMSClient(FIRMSConfig("k", max_retries=1, retry_backoff_seconds=0), transport=transport_429).fetch_area(
            "MODIS_NRT", NILGIRIS_BOUNDS
        )

    def transport_timeout(url, timeout):
        raise FIRMSServiceError("FIRMS network timeout: timed out", retryable=True)

    with pytest.raises(FIRMSServiceError, match="timeout"):
        FIRMSClient(FIRMSConfig("k", max_retries=1, retry_backoff_seconds=0), transport=transport_timeout).fetch_area(
            "MODIS_NRT", NILGIRIS_BOUNDS
        )


def test_invalid_csv_and_invalid_coordinates():
    with pytest.raises(ValueError, match="missing required columns"):
        parse_firms_csv("col1,col2\n1,2\n", "MODIS_NRT")

    bad_lat = (
        "latitude,longitude,acq_date,acq_time\n"
        "95.0,76.7,2026-12-20,0542\n"
    )
    with pytest.raises(ValueError, match="invalid FIRMS latitude"):
        parse_firms_csv(bad_lat, "MODIS_NRT")

    bad_lon = (
        "latitude,longitude,acq_date,acq_time\n"
        "11.4,190.0,2026-12-20,0542\n"
    )
    with pytest.raises(ValueError, match="invalid FIRMS longitude"):
        parse_firms_csv(bad_lon, "MODIS_NRT")


def test_duplicate_observations_and_geographic_filtering(tmp_path: Path):
    obs = parse_firms_csv(SAMPLE_CSV, "VIIRS_NOAA21_NRT")
    assert len(filter_bounds(obs, NILGIRIS_BOUNDS)) == 1
    assert len(filter_bounds(obs, SOUTH_INDIA_BOUNDS)) == 2
    assert len(filter_bounds(obs, INDIA_BOUNDS)) == 2

    store = ObservationStore(tmp_path / "dup.sqlite3")
    try:
        r1 = store.add_many(obs)
        r2 = store.add_many(obs)
        assert r1 == {"added": 2, "duplicates": 0}
        assert r2 == {"added": 0, "duplicates": 2}
    finally:
        store.close()


def test_dashboard_filtering_date_and_preservation_on_error(tmp_path: Path):
    import sys
    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    from integrated_dashboard import _filter_firms_observations, _perform_firms_ingest

    now = datetime.now(timezone.utc)
    recent = {
        "latitude": 11.41,
        "longitude": 76.70,
        "source": "VIIRS_NOAA21_NRT",
        "observed_at_utc": now.isoformat(),
        "confidence": "high",
        "frp_mw": 18.4,
    }
    old = {
        "latitude": 11.41,
        "longitude": 76.70,
        "source": "MODIS_NRT",
        "observed_at_utc": "2020-01-01T00:00:00+00:00",
        "confidence": "low",
        "frp_mw": 2.0,
    }
    res = _filter_firms_observations(
        [recent, old],
        source="All",
        lookback_hours=24,
        region_name="Nilgiris",
        min_confidence=50,
        min_frp=10.0,
    )
    assert len(res) == 1
    assert res[0]["source"] == "VIIRS_NOAA21_NRT"

    # Verify existing SQLite records are preserved when a subsequent ingest fails
    store_path = tmp_path / "preserve.sqlite3"
    store = ObservationStore(store_path)
    store.add_many(parse_firms_csv(SAMPLE_CSV, "VIIRS_NOAA21_NRT"))
    store.close()

    with patch("integrated_dashboard.FIRMSClient.fetch_area", side_effect=FIRMSServiceError("network down")):
        with pytest.raises(FIRMSServiceError):
            _perform_firms_ingest(store_path, region_name="Nilgiris", selected_source="VIIRS_NOAA21_NRT")

    store_after = ObservationStore(store_path)
    try:
        assert store_after.count() == 2
    finally:
        store_after.close()


def test_maplibre_empty_and_populated_rendering():
    import sys
    app_dir = str(Path(__file__).resolve().parents[1] / "app")
    if app_dir not in sys.path:
        sys.path.insert(0, app_dir)
    import maplibre_fire_map_v4 as m4

    captured: list[str] = []
    with patch.object(m4.st, "iframe", side_effect=lambda html, **kw: captured.append(html)):
        m4.render_maplibre_fire_map([], diagnostic="Test diagnostic reason")
        assert "LIVE FIRMS OBSERVATIONS CURRENTLY UNAVAILABLE" in captured[-1]
        assert "Empty live-data state — not a zero-fire claim" in captured[-1]
        assert "Test diagnostic reason" in captured[-1]

        m4.render_maplibre_fire_map([{"latitude": 11.41, "longitude": 76.70, "frp_mw": 12.0, "source": "MODIS_NRT"}])
        assert "LIVE FIRMS OBSERVATIONS CURRENTLY UNAVAILABLE" not in captured[-1]
