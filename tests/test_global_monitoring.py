from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import app
from emergency_response import discover_nearby_resources
from firms.geography import (
    GLOBAL_BOUNDS,
    REGION_BOUNDS,
    filter_polygon,
    filter_radius,
    partition_global_bounds,
)
from firms.global_monitoring import (
    GLOBAL_DATA_AVAILABLE,
    GLOBAL_DATA_UNAVAILABLE,
    GLOBAL_NO_DETECTIONS,
    GLOBAL_PARTIAL_DATA,
    GlobalMonitoringService,
    MonitoringAreaStore,
    cluster_hotspots_to_incidents,
)
from firms.storage import ObservationStore


class _MockGlobalClient:
    def __init__(self, fail_continent: str | None = None, empty: bool = False) -> None:
        self.fail_continent = fail_continent
        self.empty = empty

    def fetch_area(self, source: str, box, *, day_range: int = 1, query_date=None) -> str:
        if self.fail_continent == "ALL":
            raise RuntimeError("API unreachable")
        if self.fail_continent == "Asia" and box.west >= 25.0 and box.east <= 180.0 and box.north > 0:
            raise RuntimeError("Simulated Asia timeout")
        if self.empty:
            return "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,confidence,version,bright_ti5,frp,daynight\n"
        lat = round((box.south + box.north) / 2.0, 4)
        lon = round((box.west + box.east) / 2.0, 4)
        return (
            "latitude,longitude,bright_ti4,scan,track,acq_date,acq_time,satellite,confidence,version,bright_ti5,frp,daynight\n"
            f"{lat},{lon},335.2,0.4,0.4,2026-12-21,0830,N,h,2.0NRT,295.1,28.4,D\n"
        )


def test_global_bounds_partitions_and_polygon_radius() -> None:
    assert "Global Earth" in REGION_BOUNDS
    assert REGION_BOUNDS["Global Earth"] == GLOBAL_BOUNDS
    parts = partition_global_bounds()
    names = {n for n, _ in parts}
    assert {"Asia", "Europe", "North America", "South America", "Africa", "Australia", "Antarctica"} <= names

    pts = [
        {"latitude": 11.41, "longitude": 76.70},
        {"latitude": 38.50, "longitude": -121.50},
    ]
    assert len(filter_radius(pts, 11.40, 76.70, 10.0)) == 1
    poly = [(11.30, 76.60), (11.30, 76.85), (11.50, 76.85), (11.50, 76.60)]
    assert len(filter_polygon(pts, poly)) == 1


def test_global_monitoring_state_machine(tmp_path: Path) -> None:
    db = tmp_path / "firms.sqlite3"
    store = ObservationStore(db)
    try:
        svc_ok = GlobalMonitoringService(_MockGlobalClient(), store)
        res_ok = svc_ok.fetch_global(sources=["VIIRS_SNPP_NRT"], continents=["Asia", "Europe"])
        assert res_ok["status"] == GLOBAL_DATA_AVAILABLE
        assert res_ok["fetched_observations"] == 2

        svc_partial = GlobalMonitoringService(_MockGlobalClient(fail_continent="Asia"), store)
        res_partial = svc_partial.fetch_global(sources=["VIIRS_SNPP_NRT"], continents=["Asia", "Europe"])
        assert res_partial["status"] == GLOBAL_PARTIAL_DATA

        svc_fail = GlobalMonitoringService(_MockGlobalClient(fail_continent="ALL"), ObservationStore(tmp_path / "empty.sqlite3"))
        res_fail = svc_fail.fetch_global(sources=["VIIRS_SNPP_NRT"], continents=["Asia"])
        assert res_fail["status"] == GLOBAL_DATA_UNAVAILABLE

        svc_empty = GlobalMonitoringService(_MockGlobalClient(empty=True), ObservationStore(tmp_path / "empty2.sqlite3"))
        res_empty = svc_empty.fetch_global(sources=["VIIRS_SNPP_NRT"], continents=["Europe"])
        assert res_empty["status"] == GLOBAL_NO_DETECTIONS
    finally:
        store.close()


def test_saved_monitoring_areas_alerts_and_clustering(tmp_path: Path) -> None:
    ma = MonitoringAreaStore(tmp_path / "areas.sqlite3")
    try:
        areas = ma.list_areas()
        assert any(a["name"] == "Nilgiris Forest Monitoring" for a in areas)
        assert any(a["name"] == "Amazon Rainforest Monitoring" for a in areas)

        custom = ma.create_area(
            name="California Watch Test",
            bounds={"west": -123.0, "south": 37.0, "east": -120.0, "north": 40.0},
            alert_threshold_count=1,
        )
        obs = [
            {"observation_id": "o1", "latitude": 38.5, "longitude": -121.5, "source": "VIIRS_SNPP_NRT", "frp_mw": 30.0, "observed_at_utc": "2026-12-21T08:00:00Z"},
            {"observation_id": "o2", "latitude": 38.51, "longitude": -121.51, "source": "MODIS_NRT", "frp_mw": 35.0, "observed_at_utc": "2026-12-21T08:10:00Z"},
        ]
        incidents = cluster_hotspots_to_incidents(obs)
        assert len(incidents) == 1
        assert incidents[0]["classification"] == "CORROBORATED_WILDFIRE"
        assert incidents[0]["is_confirmed_wildfire"] is False

        alerts = ma.evaluate_area_alerts(custom["area_id"], obs)
        assert len(alerts) == 1
        ack = ma.acknowledge_alert(alerts[0]["alert_id"], operator_id="cmd_01")
        assert ack["acknowledged"] == 1
        assert ma.delete_area(custom["area_id"]) is True
    finally:
        ma.close()


def test_global_resource_discovery_does_not_fabricate_capacity() -> None:
    cal = discover_nearby_resources(40.70, -122.40, radius_km=100.0)
    assert len(cal["water_sources"]) >= 1
    assert cal["water_sources"][0]["water_capacity_known"] is False
    assert cal["water_sources"][0]["capacity_liters"] is None


def test_global_api_endpoints() -> None:
    client = TestClient(app)
    assert client.get("/api/global/viewport").status_code == 200
    assert client.get("/api/monitoring-areas").status_code == 200
    assert client.get("/api/alerts").status_code == 200
    r_disc = client.get("/api/resources/discover?latitude=11.41&longitude=76.70&radius_km=100")
    assert r_disc.status_code == 200
    assert len(r_disc.json()["water_sources"]) >= 1
