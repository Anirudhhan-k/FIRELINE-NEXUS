from datetime import date
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from firms.client import FIRMSClient, FIRMSServiceError
from firms.config import FIRMSConfig
from firms.geography import NILGIRIS_BOUNDS, filter_nilgiris, validate_bounds
from firms.models import parse_firms_csv
from firms.pipeline import FIRMSIngestionPipeline
from firms.storage import ObservationStore
from api.app import app

FIXTURE = Path(__file__).parent / "fixtures" / "firms_nilgiris_viirs.csv"


def test_fixture_parsing_and_nilgiris_filtering():
    observations = parse_firms_csv(FIXTURE.read_text(), "VIIRS_SNPP_NRT")
    assert len(observations) == 3
    assert len(filter_nilgiris(observations)) == 2
    assert observations[0].brightness_temperature_k == pytest.approx(342.7)
    assert observations[0].frp_mw == pytest.approx(18.4)
    assert observations[0].observed_at_utc.isoformat() == "2026-12-20T05:42:00+00:00"
    assert observations[0].to_dict()["classification"] == "satellite_detection_unconfirmed"
    assert observations[0].to_dict()["daynight"] == "D"


def test_boundary_validation():
    assert validate_bounds(NILGIRIS_BOUNDS).as_api_area() == "76.6,11.3,76.85,11.5"
    with pytest.raises(ValueError):
        validate_bounds({"west": 1, "south": 2, "east": 0, "north": 3})


def test_duplicate_tracking_and_module13_interface(tmp_path):
    body = FIXTURE.read_text()

    def transport(url, timeout):
        assert "/VIIRS_SNPP_NRT/76.6,11.3,76.85,11.5/1/2026-12-20" in url
        return 200, body, {}

    store = ObservationStore(tmp_path / "observations.sqlite3")
    pipeline = FIRMSIngestionPipeline(
        FIRMSClient(FIRMSConfig("test-key"), transport=transport), store
    )
    first = pipeline.ingest("VIIRS_SNPP_NRT", NILGIRIS_BOUNDS, query_date=date(2026, 12, 20))
    second = pipeline.ingest("VIIRS_SNPP_NRT", NILGIRIS_BOUNDS, query_date=date(2026, 12, 20))
    assert first["added"] == 2 and first["duplicates"] == 0
    assert second["added"] == 0 and second["duplicates"] == 2
    assert store.count() == 2
    assert pipeline.physics_inputs()[0]["status"] == "satellite_detection_unconfirmed"


def test_missing_key_fails_without_network():
    with pytest.raises(FIRMSServiceError, match="NASA_FIRMS_MAP_KEY"):
        FIRMSClient(FIRMSConfig(None)).fetch_area("MODIS_NRT", NILGIRIS_BOUNDS)


def test_retryable_service_error_is_retried_without_leaking_key(monkeypatch):
    calls = []

    def transport(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise FIRMSServiceError("temporarily unavailable", status_code=503, retryable=True)
        return 200, FIXTURE.read_text(), {}

    monkeypatch.setattr("firms.client.time_module.sleep", lambda _: None)
    client = FIRMSClient(FIRMSConfig("secret-key", max_retries=1, retry_backoff_seconds=0), transport=transport)
    assert "secret-key" not in client.fetch_area("MODIS_NRT", NILGIRIS_BOUNDS)
    assert len(calls) == 2


def test_firms_env_aliases(monkeypatch):
    monkeypatch.delenv("NASA_FIRMS_MAP_KEY", raising=False)
    monkeypatch.setenv("FIRMS_MAP_KEY", "alias-key")
    monkeypatch.setenv("FIRMS_ENABLED", "true")
    monkeypatch.setenv("FIRMS_DEFAULT_SOURCE", "VIIRS_NOAA20_NRT")
    config = FIRMSConfig.from_env()
    assert config.configured is True
    assert config.default_source == "VIIRS_NOAA20_NRT"


def test_firms_api_statistics_and_latest(tmp_path, monkeypatch):
    store = ObservationStore(tmp_path / "observations.sqlite3")
    observations = parse_firms_csv(FIXTURE.read_text(), "VIIRS_SNPP_NRT")
    store.add_many(filter_nilgiris(observations))
    monkeypatch.setattr("api.app._SESSION", {"firms_store": store})
    client = TestClient(app)
    assert client.get("/api/firms/latest?limit=2").json()["count"] == 2
    stats = client.get("/api/firms/statistics").json()
    assert stats["count"] == 2
    assert stats["max_frp_mw"] == pytest.approx(18.4)
