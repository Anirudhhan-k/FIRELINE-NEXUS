from __future__ import annotations

from fastapi.testclient import TestClient

from api.app import app
from module25 import MODULE_DEPENDENCY_EDGES, NEXUS_NAVIGATION_GROUPS, get_nexus_navigation, global_nexus_search


def test_nexus_navigation_and_dependencies() -> None:
    nav = get_nexus_navigation()
    assert nav["brand"] == "FIRELINE NEXUS"
    assert set(NEXUS_NAVIGATION_GROUPS.keys()) == {
        "COMMAND",
        "INTELLIGENCE",
        "SIMULATION",
        "OPERATIONS",
        "SCIENTIFIC ANALYSIS",
        "SYSTEM",
    }
    assert len(MODULE_DEPENDENCY_EDGES) >= 6


def test_nexus_global_search() -> None:
    r_ooty = global_nexus_search("Ooty")
    assert r_ooty["count"] >= 1
    assert any(item["category"] in {"Settlement", "Infrastructure", "Water Source"} for item in r_ooty["results"])

    r_mod = global_nexus_search("M24")
    assert r_mod["count"] >= 1
    assert any(item["category"] == "Module" for item in r_mod["results"])

    r_empty = global_nexus_search("")
    assert r_empty["count"] == 0


def test_module25_api_endpoints() -> None:
    client = TestClient(app)
    r_nav = client.get("/api/v25/navigation")
    assert r_nav.status_code == 200
    assert r_nav.json()["brand"] == "FIRELINE NEXUS"

    r_srch = client.get("/api/v25/search?q=Nilgiris")
    assert r_srch.status_code == 200
    assert r_srch.json()["count"] >= 1

    r_dep = client.get("/api/v25/dependencies")
    assert r_dep.status_code == 200
    assert r_dep.json()["count"] >= 6
