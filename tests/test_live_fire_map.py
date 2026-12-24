import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
import maplibre_fire_map_v4 as maplibre_fire_map


def test_live_map_empty_state_and_controls(monkeypatch):
    captured = {}
    monkeypatch.setattr(maplibre_fire_map.st, "iframe", lambda value, **kwargs: captured.update({"html": value, **kwargs}))
    maplibre_fire_map.render_maplibre_fire_map([])
    html = captured["html"]
    assert "LIVE FIRMS OBSERVATIONS CURRENTLY UNAVAILABLE" in html
    assert "Distance measurement" in html
    assert "requestFullscreen" in html
    assert "FIRELINE_SATELLITE_TILE_URL" not in html


def test_live_map_injects_only_supplied_observations(monkeypatch):
    captured = {}
    monkeypatch.setattr(maplibre_fire_map.st, "iframe", lambda value, **kwargs: captured.update({"html": value, **kwargs}))
    maplibre_fire_map.render_maplibre_fire_map([{"latitude": 11.4, "longitude": 76.7, "frp_mw": 12.5, "confidence": 90, "satellite": "VIIRS_SNPP"}])
    html = captured["html"]
    assert "11.4" in html and "76.7" in html
    assert "Unconfirmed satellite detection" in html
    assert 'const original=' in html
    assert "maplibregl" in html


def test_live_map_uses_configured_satellite_tiles_without_exposing_credentials(monkeypatch):
    captured = {}
    monkeypatch.setenv("FIRELINE_SATELLITE_TILE_URL", "https://tiles.example/{z}/{x}/{y}.png")
    monkeypatch.setenv("FIRELINE_SATELLITE_ATTRIBUTION", "Configured provider")
    monkeypatch.setattr(maplibre_fire_map.st, "iframe", lambda value, **kwargs: captured.update({"html": value, **kwargs}))
    maplibre_fire_map.render_maplibre_fire_map([])
    html = captured["html"]
    assert "https://tiles.example/{z}/{x}/{y}.png" in html
    assert "Configured provider" in html
    assert "NASA_FIRMS_MAP_KEY" not in html
