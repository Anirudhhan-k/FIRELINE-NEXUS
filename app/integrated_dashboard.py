"""Orchestrator-backed Streamlit dashboard for THE FIRELINE."""

from __future__ import annotations

import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from integration import FirelineOrchestrator  # noqa: E402
from firms import (  # noqa: E402
    FIRMSClient,
    FIRMSConfig,
    FIRMSIngestionPipeline,
    MultiSatelliteFIRMSService,
    NILGIRIS_BOUNDS,
    OBSERVATION_WINDOWS_DAYS,
    ObservationStore,
    SUPPORTED_LIVE_SOURCES,
    compare_satellite_sources,
)
from firms.geography import REGION_BOUNDS  # noqa: E402
from risk_intelligence import RiskIntelligenceEngine  # noqa: E402
from module13 import EnvironmentalGrid, UnifiedSimulationConfig, UnifiedSimulationEngine, run_scenario_comparison  # noqa: E402
from module14 import Module14Config, Module14Engine  # noqa: E402
from mission01 import evaluate_strategies as run_mission01_eval  # noqa: E402
from geo_workspace import GRID_MODES, build_grid_figure, cell_details, grid_array, load_grid, load_simulation_frames, state_array  # noqa: E402
from maplibre_fire_map_v4 import render_maplibre_fire_map  # noqa: E402
from theme import ThemeChoice, ThemeMode, apply_plotly_theme, build_theme_css, get_tokens, normalize_theme, normalize_theme_choice  # noqa: E402


def _load_module13_outputs(output_root: str | Path) -> dict[str, object] | None:
    """Load a complete persisted Module 13 output set for display."""
    root = Path(output_root)
    required = ("simulation_summary.json", "simulation_timeline.csv", "fire_state_grid.csv")
    if not all((root / name).is_file() for name in required):
        return None
    try:
        summary = json.loads((root / "simulation_summary.json").read_text(encoding="utf-8"))
        timeline = pd.read_csv(root / "simulation_timeline.csv")
        state_grid = pd.read_csv(root / "fire_state_grid.csv")
        scenario_path = root / "scenario_comparison.json"
        comparison = json.loads(scenario_path.read_text(encoding="utf-8")) if scenario_path.is_file() else None
    except (OSError, ValueError, pd.errors.ParserError):
        return None
    return {"summary": summary, "timeline": timeline, "state_grid": state_grid, "comparison": comparison}


def _grid_map(orchestrator: FirelineOrchestrator, show_risk: bool, show_prediction: bool, theme: ThemeMode = "dark") -> go.Figure:
    fire = orchestrator.get_current_fire_state()
    environment = orchestrator.environment
    prediction = orchestrator.prediction
    assert environment is not None
    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=environment.elevation_m, colorscale="Earth", name="Elevation", opacity=0.85))
    if show_risk and prediction is not None:
        fig.add_trace(go.Heatmap(
            z=np.where(np.isfinite(prediction.risk_map), prediction.risk_map, np.nan),
            colorscale="YlOrRd", zmin=0, zmax=1, opacity=0.42, name="AI risk",
        ))
    if show_prediction and prediction is not None and prediction.predicted_fire:
        forecast = prediction.predicted_fire[max(prediction.predicted_fire)]
        r, c = np.where(forecast == 1)
        if r.size:
            r = r + prediction.window_origin[0]
            c = c + prediction.window_origin[1]
            fig.add_trace(go.Scatter(x=c, y=r, mode="markers", name="Predicted fire",
                                     marker=dict(color="#ffd33d", size=5, symbol="x")))
    r, c = np.where(fire.fire_state_m2 == 2)
    if r.size:
        fig.add_trace(go.Scatter(x=c, y=r, mode="markers", name="Burned",
                                 marker=dict(color="#30363d", size=5, symbol="square")))
    r, c = np.where(fire.fire_state_m2 == 1)
    if r.size:
        fig.add_trace(go.Scatter(x=c, y=r, mode="markers", name="Current fire",
                                 marker=dict(color="#ff4b2b", size=9, symbol="circle")))
    fig.update_layout(height=600, xaxis_title="Grid column",
                      yaxis_title="Grid row", yaxis_autorange="reversed")
    return apply_plotly_theme(fig, theme)


def _geo_map(orchestrator: FirelineOrchestrator, satellite_observations: list[dict] | None = None, theme: ThemeMode = "dark") -> go.Figure:
    coordination = orchestrator.get_coordination_state()
    fig = go.Figure()
    fires = coordination.get("fires", [])
    if fires:
        fig.add_trace(go.Scattergeo(
            lat=[f["latitude"] for f in fires], lon=[f["longitude"] for f in fires],
            text=[f["fire_id"] for f in fires], mode="markers+text", name="Incidents",
            marker=dict(size=12, color="red"), textposition="top center",
        ))
    agents = coordination.get("agents", [])
    if agents:
        positions = [a.get("current_position", {}) for a in agents]
        fig.add_trace(go.Scattergeo(
            lat=[p.get("latitude") for p in positions], lon=[p.get("longitude") for p in positions],
            text=[a.get("agent_id") for a in agents], mode="markers+text", name="Agents",
            marker=dict(size=9, color="deepskyblue"), textposition="bottom center",
        ))
    if satellite_observations:
        frp_values = [float(item["frp_mw"]) for item in satellite_observations if item.get("frp_mw") is not None]
        max_frp = max(frp_values, default=1.0)
        marker_sizes = [8 + 18 * min(1.0, (float(item.get("frp_mw") or 0.0) / max_frp) ** 0.5) for item in satellite_observations]
        marker_opacity = [0.45 + 0.55 * (float(item["confidence"]) / 100.0) if str(item.get("confidence", "")).replace(".", "", 1).isdigit() else 0.8 for item in satellite_observations]
        fig.add_trace(go.Scattergeo(
            lat=[o["latitude"] for o in satellite_observations],
            lon=[o["longitude"] for o in satellite_observations],
            text=[f"{o.get('satellite', 'satellite')} / FRP {o.get('frp_mw', 'n/a')} MW" for o in satellite_observations],
            customdata=[[o.get("acquisition_date"), o.get("confidence")] for o in satellite_observations],
            hovertemplate="Satellite detection (unconfirmed)<br>%{text}<br>Date: %{customdata[0]}<br>Confidence: %{customdata[1]}<extra></extra>",
            mode="markers", name="NASA FIRMS detections (unconfirmed)",
            marker=dict(size=marker_sizes, color="orange", symbol="triangle-up", opacity=marker_opacity),
        ))
    t = get_tokens(theme)
    fig.update_layout(height=420, geo=dict(showland=True, landcolor=t["geo_land"]))
    return apply_plotly_theme(fig, theme)


_FIRMS_REFRESH_COOLDOWN_S = 900.0  # 15-minute controlled refresh window
_FIRMS_DEFAULT_SOURCES = ("VIIRS_NOAA21_NRT", "MODIS_NRT", "VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT")


def _perform_firms_ingest(
    store_path: Path,
    *,
    region_name: str,
    selected_source: str,
    day_range: int = 5,
) -> dict[str, object]:
    """Run controlled NASA FIRMS ingestion without duplicating pipelines."""
    bounds = REGION_BOUNDS.get(region_name, NILGIRIS_BOUNDS)
    sources = list(_FIRMS_DEFAULT_SOURCES) if selected_source == "All" else [selected_source]
    cfg = FIRMSConfig.from_env()
    if not cfg.configured:
        raise RuntimeError(
            "NASA FIRMS API key is not configured. Set NASA_FIRMS_MAP_KEY in .env."
        )
    store = ObservationStore(store_path)
    try:
        pipeline = FIRMSIngestionPipeline(FIRMSClient(cfg), store)
        total_fetched = 0
        total_accepted = 0
        total_added = 0
        total_dups = 0
        last_fetched_at = None
        for src in sources:
            res = pipeline.ingest(src, bounds, day_range=min(5, max(1, int(day_range))))
            total_fetched += int(res["fetched"])
            total_accepted += int(res["accepted"])
            total_added += int(res["added"])
            total_dups += int(res["duplicates"])
            last_fetched_at = res.get("fetched_at_utc")
        return {
            "region": region_name,
            "sources": sources,
            "fetched": total_fetched,
            "accepted": total_accepted,
            "added": total_added,
            "duplicates": total_dups,
            "fetched_at_utc": last_fetched_at,
            "db_total": store.count(),
        }
    finally:
        store.close()


def _filter_firms_observations(
    raw: list[dict],
    *,
    source: str,
    lookback_hours: float,
    region_name: str,
    min_confidence: float = 0.0,
    min_frp: float = 0.0,
) -> list[dict]:
    cutoff = pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=float(lookback_hours))
    bounds = REGION_BOUNDS.get(region_name, NILGIRIS_BOUNDS)
    filtered: list[dict] = []
    for item in raw:
        if source != "All" and item.get("source") != source:
            continue
        obs_ts = pd.to_datetime(item.get("observed_at_utc"), utc=True, errors="coerce")
        if pd.isna(obs_ts) or obs_ts < cutoff:
            continue
        try:
            lat = float(item["latitude"])
            lon = float(item["longitude"])
        except (KeyError, TypeError, ValueError):
            continue
        if not (bounds["south"] <= lat <= bounds["north"] and bounds["west"] <= lon <= bounds["east"]):
            continue
        conf_raw = item.get("confidence")
        if min_confidence > 0:
            conf_num = None
            if str(conf_raw).replace(".", "", 1).isdigit():
                conf_num = float(conf_raw)
            elif str(conf_raw).lower() in {"high", "h"}:
                conf_num = 90.0
            elif str(conf_raw).lower() in {"nominal", "n"}:
                conf_num = 50.0
            elif str(conf_raw).lower() in {"low", "l"}:
                conf_num = 20.0
            if conf_num is None or conf_num < min_confidence:
                continue
        if min_frp > 0:
            frp_val = item.get("frp_mw")
            if frp_val is None or float(frp_val) < min_frp:
                continue
        filtered.append(item)
    return filtered


def _render_map_first(st, theme: ThemeMode = "dark", theme_choice: ThemeChoice = "dark") -> None:
    """Render the NASA FIRMS-style map as the default, low-distraction view."""
    import time as _time

    store_path = PROJECT_ROOT / "data" / "firms_observations.sqlite3"
    region_name = st.sidebar.selectbox("Region", list(REGION_BOUNDS.keys()), index=0, key="map_region")
    window_label = st.sidebar.selectbox(
        "Observation window",
        list(OBSERVATION_WINDOWS_DAYS.keys()),
        index=3,  # 7 days default
        key="map_window",
    )
    lookback = float(OBSERVATION_WINDOWS_DAYS[window_label] * 24)
    source = st.sidebar.selectbox(
        "Satellite source",
        ["All", *list(SUPPORTED_LIVE_SOURCES.keys())],
        key="map_source",
    )
    min_conf = st.sidebar.slider("Min confidence", 0, 100, 0, key="map_min_conf")
    min_frp = st.sidebar.number_input("Min FRP (MW)", min_value=0.0, value=0.0, step=1.0, key="map_min_frp")

    now_epoch = _time.time()
    last_epoch = float(st.session_state.get("firms_last_refresh_epoch", 0.0))
    manual_refresh = st.sidebar.button("Refresh NASA FIRMS Now", key="map_fetch")

    if manual_refresh or (not st.session_state.get("firms_initial_checked") and (now_epoch - last_epoch) > _FIRMS_REFRESH_COOLDOWN_S):
        st.session_state["firms_initial_checked"] = True
        if not st.session_state.get("firms_ingest_in_progress", False):
            st.session_state["firms_ingest_in_progress"] = True
            store = ObservationStore(store_path)
            try:
                service = MultiSatelliteFIRMSService(FIRMSClient(FIRMSConfig.from_env()), store)
                selected = None if source == "All" else [source]
                live_res = service.fetch_live(
                    region_name=region_name,
                    window_label=window_label,
                    sources=selected,
                    force_refresh=manual_refresh,
                )
                st.session_state["firms_live_response"] = live_res
                st.session_state["firms_last_refresh_epoch"] = now_epoch
                if live_res["errors"]:
                    st.session_state["firms_last_ingest_error"] = "; ".join(
                        f"{k}: {v}" for k, v in live_res["errors"].items()
                    )
                else:
                    st.session_state.pop("firms_last_ingest_error", None)
            except Exception as exc:
                st.session_state["firms_last_ingest_error"] = str(exc)
            finally:
                store.close()
                st.session_state["firms_ingest_in_progress"] = False

    raw = []
    status_info: dict[str, object] = {}
    if store_path.is_file():
        store = ObservationStore(store_path)
        try:
            raw = store.list_recent(limit=2000)
            status_info = store.last_ingestion_status()
        finally:
            store.close()

    filtered = _filter_firms_observations(
        raw,
        source=source,
        lookback_hours=lookback,
        region_name=region_name,
        min_confidence=float(min_conf),
        min_frp=float(min_frp),
    )
    comp = compare_satellite_sources(filtered)
    live_meta = st.session_state.get("firms_live_response", {})
    state_label = str(live_meta.get("status") or ("LIVE_DATA_AVAILABLE" if filtered else "NO_ACTIVE_DETECTIONS"))
    last_err = st.session_state.get("firms_last_ingest_error")
    last_fetched = status_info.get("last_fetched_at_utc") or "never"
    if last_err:
        st.sidebar.warning(f"Source notice: {last_err}")
    st.sidebar.caption(
        f"State: {state_label} | DB: {status_info.get('observation_count', 0)} | "
        f"Filtered: {len(filtered)} | Corroborations: {comp['corroboration_count']} | "
        f"Last refresh: {last_fetched}"
    )

    diagnostic = None
    if not filtered:
        if state_label == "DATA_SOURCE_UNAVAILABLE" and last_err:
            diagnostic = f"Diagnostic: {last_err}"
        else:
            diagnostic = (
                f"State {state_label} — 0 detections in {region_name} "
                f"for {source} ({window_label}). Last refresh: {last_fetched}."
            )

    bounds = REGION_BOUNDS.get(region_name, NILGIRIS_BOUNDS)
    center = ((bounds["west"] + bounds["east"]) / 2.0, (bounds["south"] + bounds["north"]) / 2.0)
    zoom = (
        1.5 if region_name == "Global Earth"
        else (9.0 if region_name == "Nilgiris" else (6.0 if "South India" in region_name else (4.2 if region_name == "India" else 3.2)))
    )

    st.markdown(build_theme_css(theme, map_first=True, choice=theme_choice), unsafe_allow_html=True)
    active_sources = list(SUPPORTED_LIVE_SOURCES.keys()) if source == "All" else [source]
    render_maplibre_fire_map(
        filtered,
        height=790,
        diagnostic=diagnostic,
        center=center,
        zoom=zoom,
        bounds=bounds,
        state_label=state_label,
        theme=theme,
        region_name=region_name,
        window_label=window_label,
        active_sources=active_sources,
        last_refresh_utc=str(last_fetched),
    )


def _resolve_theme(st) -> tuple[ThemeMode, ThemeChoice]:
    qp_theme = st.query_params.get("theme") if hasattr(st, "query_params") else None
    stored = st.session_state.get("ui_theme_choice") or qp_theme or "dark"
    options = ["Dark", "Light", "System"]
    idx_map = {"dark": 0, "light": 1, "system": 2}
    default_idx = idx_map.get(normalize_theme_choice(stored), 0)
    choice_label = st.sidebar.radio("Theme", options, index=default_idx, horizontal=True, key="ui_theme_radio")
    theme_choice: ThemeChoice = normalize_theme_choice(choice_label)
    theme: ThemeMode = normalize_theme(choice_label)
    st.session_state["ui_theme_choice"] = theme_choice
    st.session_state["ui_theme"] = theme
    if hasattr(st, "query_params"):
        st.query_params["theme"] = theme_choice
    return theme, theme_choice


def _render_command_center(st, theme: ThemeMode, theme_choice: ThemeChoice) -> None:
    """Module 24: Unified FIRELINE Command Center across Modules 1-23."""
    from module24 import get_module24_command_center

    st.markdown(build_theme_css(theme, map_first=False, choice=theme_choice), unsafe_allow_html=True)
    cc = get_module24_command_center()
    ov = cc.get_operational_overview()
    op = ov["operational_overview"]
    src = ov["source_status_labels"]

    st.title("THE FIRELINE — Unified Command Center (Module 24)")
    st.caption(
        "Integrated wildfire intelligence & emergency operations across Modules 1–23. "
        "All simulated/cached values carry explicit provenance."
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Active Incidents", op["active_incidents"])
    k2.metric("Cached FIRMS Detections", op["cached_satellite_detections"])
    k3.metric("High-Risk Cells (64×64)", op["high_risk_grid_cells"])
    k4.metric("Available Vehicles (Sim)", op["available_simulated_vehicles"])
    k5.metric("Registered Models", op["registered_models"])

    st.subheader("Source Transparency & System Health")
    st.json({"source_status_labels": src, "system_health": ov["system_health"], "security": ov["security_summary"]})

    st.subheader("Nilgiris 64×64×100m Grid-Cell Inspector")
    gc1, gc2 = st.columns(2)
    g_row = gc1.number_input("Grid Row (0-63)", min_value=0, max_value=63, value=30, key="m24_cell_row")
    g_col = gc2.number_input("Grid Col (0-63)", min_value=0, max_value=63, value=30, key="m24_cell_col")
    st.json(cc.inspect_grid_cell(int(g_row), int(g_col)))

    st.subheader("End-to-End Nilgiris Integrated Demonstration")
    if st.button("Run End-to-End Nilgiris Demo", type="primary", key="m24_demo_btn"):
        st.session_state["m24_demo_res"] = cc.run_nilgiris_e2e_demo(steps=4, seed=42)
    if "m24_demo_res" in st.session_state:
        st.json(st.session_state["m24_demo_res"])

    st.subheader("Module Explorer (Modules 1–24)")
    st.dataframe(pd.DataFrame(cc.get_module_inventory()), width="stretch", hide_index=True)


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="THE FIRELINE", page_icon="🔥", layout="wide", initial_sidebar_state="collapsed")
    st.sidebar.title("THE FIRELINE")
    st.sidebar.caption("GLOBAL WILDFIRE INTELLIGENCE")
    theme, theme_choice = _resolve_theme(st)
    workspace = st.sidebar.radio("Workspace", ["Satellite Map", "Command Center", "Analytics"], index=0, key="workspace")
    if workspace == "Satellite Map":
        _render_map_first(st, theme=theme, theme_choice=theme_choice)
        return
    if workspace == "Command Center":
        _render_command_center(st, theme=theme, theme_choice=theme_choice)
        return
    st.markdown(build_theme_css(theme, map_first=False, choice=theme_choice), unsafe_allow_html=True)
    scenario_id = st.sidebar.text_input("Scenario ID", "dashboard-scenario")
    seed = st.sidebar.number_input("Random seed", min_value=0, max_value=100000, value=42)
    row = st.sidebar.number_input("Ignition row", min_value=0, max_value=99, value=50)
    col = st.sidebar.number_input("Ignition column", min_value=0, max_value=99, value=50)
    dt = st.sidebar.select_slider("Step interval (s)", options=[60, 120, 300, 600], value=300)
    show_risk = st.sidebar.checkbox("Risk heatmap", True)
    show_prediction = st.sidebar.checkbox("Predicted spread", True)
    firms_region = st.sidebar.selectbox("FIRMS region", list(REGION_BOUNDS.keys()), index=0, key="analytics_firms_region")
    firms_source = st.sidebar.selectbox("FIRMS satellite source", ["All", "VIIRS_NOAA21_NRT", "MODIS_NRT", "VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT"])
    firms_since_hours = st.sidebar.number_input("FIRMS lookback (hours)", min_value=1, max_value=720, value=168)
    st.markdown(
        "<div class='ops-header'><div><div class='ops-title'>THE FIRELINE / NILGIRIS OPERATIONS</div>"
        "<div class='ops-subtitle'>Satellite intelligence · environmental risk · physics simulation · emergency decision support</div></div>"
        "<div class='status-pill'>● DATA PIPELINE ONLINE</div></div>", unsafe_allow_html=True,
    )

    def start() -> FirelineOrchestrator:
        orchestrator = FirelineOrchestrator(
            PROJECT_ROOT / "output", scenario_id=scenario_id, random_seed=int(seed)
        )
        orchestrator.initialize_simulation([(int(row), int(col))])
        orchestrator.run_cycle()
        st.session_state["fireline_orchestrator"] = orchestrator
        return orchestrator

    if st.sidebar.button("Initialize / Reset Scenario", type="primary", width="stretch"):
        start()
    if "fireline_orchestrator" not in st.session_state:
        start()
    orchestrator: FirelineOrchestrator = st.session_state["fireline_orchestrator"]

    if "firms_observations" not in st.session_state:
        store_path = PROJECT_ROOT / "data" / "firms_observations.sqlite3"
        if store_path.is_file():
            store = ObservationStore(store_path)
            st.session_state["firms_observations"] = store.list_recent()
            store.close()
        else:
            st.session_state["firms_observations"] = []

    if st.sidebar.button("Advance Simulation", width="stretch"):
        orchestrator.advance_simulation(1, float(dt))
        orchestrator.run_cycle()
    if st.sidebar.button("Refresh Predictions", width="stretch"):
        orchestrator.predict()
    if st.sidebar.button("Fetch NASA FIRMS", width="stretch"):
        try:
            store_path = PROJECT_ROOT / "data" / "firms_observations.sqlite3"
            st.session_state["firms_last_ingest"] = _perform_firms_ingest(
                store_path,
                region_name=firms_region,
                selected_source=firms_source,
                day_range=max(1, min(5, int(np.ceil(float(firms_since_hours) / 24.0)))),
            )
            firms_store = ObservationStore(store_path)
            try:
                st.session_state["firms_observations"] = firms_store.list_recent(limit=2000)
            finally:
                firms_store.close()
            st.session_state.pop("firms_last_ingest_error", None)
        except Exception as exc:
            st.session_state["firms_last_ingest_error"] = str(exc)

    state = orchestrator.get_integrated_state()
    fire = orchestrator.get_current_fire_state()
    prediction = orchestrator.prediction
    coordination = state["coordination"]

    st.markdown(
        f"<div class='fireline-banner'><h2>🔥 THE FIRELINE — Integrated Emergency Command</h2>"
        f"<b>Scenario:</b> {state['simulation']['scenario_id']} &nbsp; "
        f"<b>Step:</b> {state['simulation']['step']} &nbsp; "
        f"<b>CRS:</b> {state['environment']['grid']['crs']} &nbsp; "
        f"<b>Data:</b> {state['environment']['source']}</div>", unsafe_allow_html=True,
    )
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Active fire cells", fire.active_fire_count)
    k2.metric("Burned area", f"{fire.burned_area_ha:.2f} ha")
    k3.metric("Perimeter", f"{fire.perimeter_length_m:.0f} m")
    k4.metric("Risk cells", int(np.count_nonzero(prediction.risk_map >= 0.6)) if prediction else "n/a")
    k5.metric("Agents", len(coordination.get("agents", [])) if coordination else 0)

    tab_map, tab_global_ops, tab_grid, tab_risk, tab_m16, tab_m17, tab_m18, tab_m19, tab_m20, tab_m21, tab_m22, tab_m23, tab_module13, tab_module14, tab_mission01, tab_synthetic_firms, tab_emergency, tab_prediction, tab_coordination, tab_resources, tab_commander = st.tabs(
        ["Global Fire Map", "Global & Area Monitoring", "Grid Lab", "Dynamic Risk", "Risk Intelligence (M16)", "Multi-Agent Intelligence (M17)", "3D Digital Twin (M18)", "Satellite Intelligence (M19)", "Population & Infrastructure (M20)", "Scenario Laboratory (M21)", "Scientific Intelligence (M22)", "System Ops & Security (M23)", "Unified Simulation", "Decision Support", "Mission 01 (64×64)", "Synthetic Satellite Lab", "Emergency Response", "Prediction Intelligence", "Multi-Agent Coordination", "Resources", "Incident Commander"]
    )
    with tab_map:
        raw_observations = st.session_state.get("firms_observations", [])
        observations = _filter_firms_observations(
            raw_observations,
            source=firms_source,
            lookback_hours=float(firms_since_hours),
            region_name=firms_region,
        )
        numeric_frp = [float(item["frp_mw"]) for item in observations if item.get("frp_mw") is not None]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("FIRMS observations", len(observations))
        s2.metric("High-confidence", sum(str(item.get("confidence", "")).lower() in {"high", "h"} or (str(item.get("confidence", "")).replace(".", "", 1).isdigit() and float(item["confidence"]) >= 80) for item in observations))
        s3.metric("Mean FRP", f"{sum(numeric_frp) / len(numeric_frp):.1f} MW" if numeric_frp else "n/a")
        s4.metric("Max FRP", f"{max(numeric_frp):.1f} MW" if numeric_frp else "n/a")
        render_maplibre_fire_map(observations, height=680, theme=theme)
        st.caption("FIRMS-style operational map. Satellite imagery is shown only when an authorized FIRELINE_SATELLITE_TILE_URL is configured; the default basemap is OpenStreetMap.")
        with st.expander("Open scientific grid and simulation map", expanded=False):
            st.plotly_chart(_grid_map(orchestrator, show_risk, show_prediction, theme=theme), width="stretch")
        st.caption("Environmental and fire layers use grid coordinates; geographic agent locations are shown separately.")
        st.plotly_chart(_geo_map(orchestrator, observations, theme=theme), width="stretch")
        st.caption("Orange markers are NASA FIRMS satellite detections and are not confirmed ground-level incidents.")
        if st.session_state.get("firms_last_ingest"):
            st.json(st.session_state["firms_last_ingest"])
        if st.session_state.get("firms_last_ingest_error"):
            st.warning(f"NASA FIRMS unavailable: {st.session_state['firms_last_ingest_error']}")
        if observations:
            comp_analytics = compare_satellite_sources(observations)
            st.caption(
                f"Multi-source counts: {comp_analytics['source_counts']} | "
                f"Potential cross-satellite corroborations: {comp_analytics['corroboration_count']} (not merged)"
            )
            st.subheader("Satellite observation detail")
            st.dataframe(pd.DataFrame(observations)[["observation_id", "source", "latitude", "longitude", "acquisition_date", "acquisition_time", "satellite", "instrument", "confidence", "frp_mw", "brightness_temperature_k", "daynight", "classification"]], width="stretch", hide_index=True)
        else:
            st.info("No FIRMS observations are available for the selected source and lookback. This is an empty live-data state, not a zero-fire claim.")

    with tab_global_ops:
        from emergency_response import discover_nearby_resources, get_emergency_response_manager
        from firms.global_monitoring import MonitoringAreaStore, cluster_hotspots_to_incidents

        st.caption(
            "Global Earth monitoring, user-defined saved monitoring areas, spatial-temporal hotspot clustering, "
            "configurable alerting, and global resource discovery."
        )
        ma_store = MonitoringAreaStore(PROJECT_ROOT / "data" / "firms_observations.sqlite3")
        try:
            saved_areas = ma_store.list_areas()
            st.subheader("1. Saved Monitoring Areas")
            st.dataframe(
                pd.DataFrame(saved_areas)[["area_id", "name", "window_days", "min_confidence", "min_frp", "alert_threshold_count"]],
                width="stretch",
                hide_index=True,
            )
            with st.expander("Create New Monitoring Area (Lat/Lon + Radius)", expanded=False):
                na_name = st.text_input("Monitoring Name", value="Custom Watch Zone", key="gm_new_name")
                c_a, c_b, c_c = st.columns(3)
                na_lat = c_a.number_input("Center Latitude", value=11.41, min_value=-89.0, max_value=89.0, key="gm_new_lat")
                na_lon = c_b.number_input("Center Longitude", value=76.70, min_value=-179.0, max_value=179.0, key="gm_new_lon")
                na_rad = c_c.number_input("Radius (km)", value=50.0, min_value=5.0, max_value=2000.0, key="gm_new_rad")
                if st.button("Save Monitoring Area", key="gm_save_area_btn"):
                    d_lat = na_rad / 111.0
                    d_lon = na_rad / max(20.0, 111.0 * abs(float(np.cos(np.radians(na_lat)))))
                    created = ma_store.create_area(
                        name=na_name,
                        bounds={
                            "west": max(-180.0, na_lon - d_lon),
                            "south": max(-90.0, na_lat - d_lat),
                            "east": min(180.0, na_lon + d_lon),
                            "north": min(90.0, na_lat + d_lat),
                        },
                        radius_km=na_rad,
                    )
                    st.success(f"Saved {created['name']} ({created['area_id']})")

            st.subheader("2. Clustered Potential Incidents & Alerts")
            raw_obs = st.session_state.get("firms_observations", [])
            clustered = cluster_hotspots_to_incidents(raw_obs)
            if clustered:
                st.dataframe(pd.DataFrame(clustered)[["cluster_id", "latitude", "longitude", "observation_count", "source_count", "classification", "max_frp_mw"]], width="stretch", hide_index=True)
            else:
                st.info("No cached/live NASA FIRMS observations in the current session to cluster.")

            alerts = ma_store.list_alerts()
            if alerts:
                st.dataframe(pd.DataFrame(alerts)[["alert_id", "area_name", "alert_type", "severity", "observation_count", "acknowledged"]], width="stretch", hide_index=True)

            st.subheader("3. Global Resource & Water Discovery")
            r_col1, r_col2, r_col3 = st.columns(3)
            q_lat = r_col1.number_input("Search Latitude", value=11.41, key="gm_res_lat")
            q_lon = r_col2.number_input("Search Longitude", value=76.70, key="gm_res_lon")
            q_rad = r_col3.number_input("Search Radius (km)", value=150.0, key="gm_res_rad")
            disc = discover_nearby_resources(
                q_lat, q_lon, radius_km=q_rad, vehicles=get_emergency_response_manager().list_vehicles()
            )
            st.caption(disc["data_notice"])
            if disc["water_sources"]:
                st.dataframe(pd.DataFrame(disc["water_sources"])[["source_id", "name", "distance_km", "water_capacity_known", "road_accessible", "data_provenance"]], width="stretch", hide_index=True)
        finally:
            ma_store.close()

    with tab_grid:
        st.subheader("Interactive Environmental Grid Lab")
        st.caption("Actual Module 13 environmental cells with explicit units, provenance, and optional real simulation-frame playback.")
        try:
            grid_path = PROJECT_ROOT / "data" / "nilgiris_sample" / "nilgiris_environmental_grid_sample.csv"
            grid_frame = load_grid(grid_path)
            risk_path = PROJECT_ROOT / "outputs" / "dynamic_risk_grid.csv"
            if risk_path.is_file():
                risk = pd.read_csv(risk_path)[["grid_row", "grid_col", "risk_index_0_100"]]
                grid_frame = grid_frame.drop(columns=["risk_index_0_100"], errors="ignore").merge(risk, on=["grid_row", "grid_col"], how="left")
            grid_mode = st.selectbox("Visualization layer", ["Simulation state", *GRID_MODES.keys()], key="grid_mode")
            grid_view = st.radio("Render mode", ["2D", "3D"], horizontal=True, key="grid_view")
            grid_scenario = st.session_state.get("m13_scenario", "baseline")
            output_dir = st.session_state.get("module13_output_dir", PROJECT_ROOT / "outputs" / "module13" / f"scenario_{grid_scenario}")
            frames = load_simulation_frames(output_dir)
            frame_index = None
            if frames is not None:
                _, frame_times = frames
                frame_index = st.slider("Simulation timestep", 0, len(frame_times) - 1, len(frame_times) - 1, key="grid_frame_index")
                st.caption(f"Actual persisted frame time: {frame_times[frame_index]:.0f} seconds")
            else:
                st.info("No persisted Module 13 frames are available for this scenario. Run the simulation to enable playback.")
            if grid_mode == "Simulation state":
                values = state_array(grid_frame, output_dir, frame_index)
                title, unit = "Simulation state (0 unburned, 1 burning, 2 burned, 3 non-fuel)", "state code"
            else:
                column, unit = GRID_MODES[grid_mode]
                values = grid_array(grid_frame, column)
                title = f"{grid_mode} — actual grid values"
            elevation = grid_array(grid_frame, "elevation_m")
            st.plotly_chart(build_grid_figure(grid_frame, values, title=title, unit=unit, view=grid_view, elevation=elevation, theme=theme), width="stretch")
            c1, c2 = st.columns(2)
            selected_row = c1.number_input("Inspect row", 0, int(grid_frame.grid_row.max()), 0, key="inspect_row")
            selected_col = c2.number_input("Inspect column", 0, int(grid_frame.grid_col.max()), 0, key="inspect_col")
            st.json(cell_details(grid_frame, int(selected_row), int(selected_col)))
        except Exception as exc:
            st.error(f"Grid workspace unavailable: {exc}")

    with tab_risk:
        st.subheader("Module 12 — Dynamic Relative Risk Intelligence")
        st.caption("Experimental environmental susceptibility index; not ignition probability or incident confirmation.")
        if st.button("Assess validated Nilgiris sample grid", key="assess_module12"):
            try:
                sample_path = PROJECT_ROOT / "data" / "nilgiris_sample" / "nilgiris_environmental_grid_sample.csv"
                sample_grid = pd.read_csv(sample_path)
                store = ObservationStore(PROJECT_ROOT / "data" / "firms_observations.sqlite3")
                try:
                    assessment = RiskIntelligenceEngine(output_dir=PROJECT_ROOT / "outputs").assess(
                        sample_grid, store.list_recent()
                    )
                finally:
                    store.close()
                st.session_state["module12_cells"] = assessment.cells
                st.session_state["module12_analysis"] = assessment.analysis
            except Exception as exc:
                st.error(f"Module 12 assessment failed: {exc}")
        if "module12_cells" in st.session_state:
            risk_cells = st.session_state["module12_cells"]
            analysis = st.session_state["module12_analysis"]
            st.json({"cell_count": analysis["cell_count"], "high_risk_cell_count": analysis["high_risk_cell_count"],
                     "data_provenance": analysis["data_provenance"], "freshness": analysis["freshness"]})
            heat = risk_cells.pivot(index="grid_row", columns="grid_col", values="risk_index_0_100")
            risk_fig = go.Figure(go.Heatmap(z=heat.to_numpy(), colorscale="YlOrRd", zmin=0, zmax=100, colorbar_title="0–100"))
            risk_fig.update_layout(height=420, title="Environmental relative risk by grid cell")
            apply_plotly_theme(risk_fig, theme)
            st.plotly_chart(risk_fig, width="stretch")
            st.dataframe(risk_cells[["grid_row", "grid_col", "risk_index_0_100", "risk_classification",
                                    "dominant_risk_factor", "data_quality", "detection_status"]],
                         width="stretch", hide_index=True)

    with tab_m16:
        from module16 import get_module16_engine

        m16 = get_module16_engine()
        st.caption(
            "Module 16 Predictive Risk Intelligence: Multi-factor susceptibility, 24h/48h/72h horizons, "
            "high-risk zones, and spatial/temporal holdout backtesting."
        )
        mc1, mc2, mc3, mc4 = st.columns(4)
        m16_temp = mc1.slider("Temp delta (C)", -5.0, 10.0, 0.0, 0.5, key="m16_temp")
        m16_hum = mc2.slider("Humidity delta (%)", -25.0, 20.0, 0.0, 1.0, key="m16_hum")
        m16_wind = mc3.slider("Wind multiplier", 0.5, 2.5, 1.0, 0.1, key="m16_wind")
        m16_horizon = mc4.select_slider("Forecast playback", ["Current", "24h", "48h", "72h"], value="Current", key="m16_horizon")

        assess = m16.assess_risk(temp_offset_c=m16_temp, humidity_offset_pct=m16_hum, wind_multiplier=m16_wind)
        fc = m16.forecast_horizons(temp_offset_c=m16_temp, humidity_offset_pct=m16_hum, wind_multiplier=m16_wind)

        if m16_horizon == "Current":
            z_risk = assess["susceptibility_grid"]
            z_unc = assess["uncertainty_grid"]
            dist_map = assess["risk_class_distribution"]
            mean_r, max_r, mean_u = assess["mean_risk_score"], assess["max_risk_score"], assess["mean_uncertainty"]
        else:
            h_obj = fc["horizons"][m16_horizon]
            z_risk = h_obj["risk_grid"]
            z_unc = h_obj["uncertainty_grid"]
            dist_map = h_obj["risk_class_distribution"]
            mean_r, max_r, mean_u = h_obj["mean_risk"], h_obj["max_risk"], h_obj["mean_uncertainty"]

        mk1, mk2, mk3, mk4 = st.columns(4)
        mk1.metric("Mean Risk Score", f"{mean_r:.3f}")
        mk2.metric("Max Risk Score", f"{max_r:.3f}")
        mk3.metric("Mean Uncertainty", f"{mean_u:.3f}")
        mk4.metric("Historical FIRMS", assess["provenance"]["historical_firms"])

        g1, g2 = st.columns(2)
        fig_r = go.Figure(go.Heatmap(z=z_risk, colorscale="YlOrRd", zmin=0.0, zmax=1.0))
        fig_r.update_layout(title=f"Wildfire Risk Map ({m16_horizon})", height=340)
        apply_plotly_theme(fig_r, theme)
        g1.plotly_chart(fig_r, width="stretch")

        fig_u = go.Figure(go.Heatmap(z=z_unc, colorscale="Viridis", zmin=0.0, zmax=1.0))
        fig_u.update_layout(title=f"Prediction Uncertainty ({m16_horizon})", height=340)
        apply_plotly_theme(fig_u, theme)
        g2.plotly_chart(fig_u, width="stretch")

        fig_dist = go.Figure(go.Bar(x=list(dist_map.keys()), y=list(dist_map.values()), marker_color="#f0883e"))
        fig_dist.update_layout(title=f"Risk Class Distribution ({m16_horizon})", height=280)
        apply_plotly_theme(fig_dist, theme)
        st.plotly_chart(fig_dist, width="stretch")

        st.subheader("Top High-Risk Zones & Recommendations")
        st.dataframe(pd.DataFrame(assess["high_risk_zones"]), width="stretch", hide_index=True)
        for rec in assess["monitoring_recommendations"]:
            st.info(rec)

        if st.button("Run Spatial & Temporal Backtest Validation", key="m16_val_btn"):
            st.session_state["m16_val_res"] = m16.run_backtest_validation()
        if "m16_val_res" in st.session_state:
            st.json(st.session_state["m16_val_res"])

    with tab_m17:
        from emergency_response import get_emergency_response_manager
        from module17 import get_module17_coordinator

        st.caption(
            "Module 17 Multi-Agent Disaster Intelligence: Parallel DAG execution across 8 specialized agents, "
            "contradiction detection, confidence propagation, and human-authorized synthesis."
        )
        m17_c1, m17_c2, m17_c3 = st.columns(3)
        m17_scen = m17_c1.selectbox("Scenario", ["CAL01", "BLIND01", "BLIND02"], key="m17_scen")
        m17_step = m17_c2.slider("Checkpoint T", 0, 12, 6, key="m17_step")
        if m17_c3.button("Run Multi-Agent Intelligence DAG", type="primary", key="m17_run_btn"):
            st.session_state["m17_state"] = get_module17_coordinator().run(
                {
                    "scenario_id": m17_scen,
                    "checkpoint_step": int(m17_step),
                    "emergency_manager": get_emergency_response_manager(),
                }
            )

        if "m17_state" in st.session_state:
            m17_st = st.session_state["m17_state"]
            cons = m17_st.consensus
            st.warning(f"Human Approval Required: {m17_st.requires_human_approval} | Real Dispatch Authorized: {m17_st.real_dispatch_authorized}")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Overall Confidence", f"{cons['overall_confidence']:.2f}")
            k2.metric("Propagated Uncertainty", f"{cons['propagated_uncertainty']:.2f}")
            k3.metric("Contradictions", cons["contradiction_count"])
            k4.metric("Total Runtime", f"{m17_st.total_duration_ms:.1f} ms")

            agent_rows = [
                {
                    "agent_id": o.agent_id,
                    "agent_name": o.agent_name,
                    "wave": o.wave,
                    "status": o.status.value,
                    "confidence": o.confidence,
                    "uncertainty": o.uncertainty,
                    "provenance": o.provenance,
                    "duration_ms": o.duration_ms,
                }
                for o in m17_st.agent_outputs.values()
            ]
            df_ag = pd.DataFrame(agent_rows)
            p1, p2 = st.columns(2)
            fig_conf = go.Figure(go.Bar(x=df_ag["agent_id"], y=df_ag["confidence"], marker_color="#58a6ff", name="Confidence"))
            fig_conf.update_layout(title="Agent Confidence Comparison", yaxis_range=[0, 1], height=300)
            apply_plotly_theme(fig_conf, theme)
            p1.plotly_chart(fig_conf, width="stretch")

            fig_time = go.Figure(go.Bar(x=df_ag["duration_ms"], y=df_ag["agent_id"], orientation="h", marker_color="#3fb950", name="Duration (ms)"))
            fig_time.update_layout(title="Agent Execution Timeline (ms)", height=300)
            apply_plotly_theme(fig_time, theme)
            p2.plotly_chart(fig_time, width="stretch")

            st.subheader("Agent Health, Dependencies & Provenance")
            st.dataframe(df_ag, width="stretch", hide_index=True)

            if m17_st.contradictions:
                st.subheader("Conflicting Evidence & Resolution")
                st.dataframe(pd.DataFrame([c.__dict__ for c in m17_st.contradictions]), width="stretch", hide_index=True)

            with st.expander("Inter-Agent Communications & Audit Trail", expanded=False):
                st.dataframe(pd.DataFrame(m17_st.communications), width="stretch", hide_index=True)
                st.dataframe(pd.DataFrame(m17_st.audit_trail), width="stretch", hide_index=True)

    with tab_m18:
        from module18 import get_module18_twin, query_elevation_cell

        twin = get_module18_twin()
        st.caption(
            "Module 18 3D Digital Twin: DEM terrain reconstruction (EPSG:32643), vegetation/weather layers, "
            "authoritative Member 2 fire-front timeline, and infrastructure overlays."
        )
        c1, c2, c3, c4 = st.columns(4)
        m18_mode = c1.radio("View Mode", ["3D Surface", "2D Contour"], horizontal=True, key="m18_mode")
        m18_exag = c2.slider("Terrain Exaggeration", 1.0, 5.0, 2.0, 0.5, key="m18_exag")
        m18_stride = c3.selectbox("LOD Stride", [1, 2, 4], index=1, key="m18_stride")
        m18_layer = c4.selectbox("Surface Layer", ["Elevation", "Hillshade", "Slope", "Fuel Load", "Temperature", "Humidity"], key="m18_layer")

        l1, l2, l3 = st.columns(3)
        show_fire_3d = l1.checkbox("Show Fire Front Timeline", value=True, key="m18_show_fire")
        show_infra_3d = l2.checkbox("Show Infrastructure & Water", value=True, key="m18_show_infra")
        m18_step = l3.slider("Simulation Step (10-min)", 0, 6, 3, key="m18_step")

        terrain = twin.get_terrain(stride=int(m18_stride), exaggeration=float(m18_exag))
        veg = twin.get_vegetation_layer(stride=int(m18_stride))
        wx = twin.get_weather_layer(stride=int(m18_stride))
        surface_map = {
            "Elevation": (terrain["elevation_m"], "Earth"),
            "Hillshade": (terrain["hillshade"], "Greys"),
            "Slope": (terrain["slope_deg"], "Inferno"),
            "Fuel Load": (veg["fuel_load_kg_m2"], "YlGn"),
            "Temperature": (wx["temperature_c"], "Hot"),
            "Humidity": (wx["humidity_pct"], "Blues"),
        }
        color_arr, cscale = surface_map[m18_layer]

        if m18_mode == "3D Surface":
            fig_3d = go.Figure(
                go.Surface(
                    x=terrain["lon_grid"],
                    y=terrain["lat_grid"],
                    z=terrain["z_exaggerated"],
                    surfacecolor=color_arr,
                    colorscale=cscale,
                    name=m18_layer,
                )
            )
            if show_fire_3d:
                if "m18_sim_cache" not in st.session_state or st.session_state.get("m18_sim_exag") != float(m18_exag):
                    st.session_state["m18_sim_cache"] = twin.simulate_fire_timeline(steps=6, exaggeration=float(m18_exag))
                    st.session_state["m18_sim_exag"] = float(m18_exag)
                frame = st.session_state["m18_sim_cache"]["frames"][int(m18_step)]
                pts = frame["burning_points_3d"]
                if pts:
                    fig_3d.add_trace(
                        go.Scatter3d(
                            x=[p["longitude"] for p in pts],
                            y=[p["latitude"] for p in pts],
                            z=[p["z_m"] for p in pts],
                            mode="markers",
                            marker=dict(size=4, color="#f85149"),
                            name=f"Active Fire (T={frame['time_minutes']}m)",
                        )
                    )
            if show_infra_3d:
                infra = twin.get_infrastructure_layer()
                ws = infra["water_sources"]
                z_base = float(terrain["max_elevation_m"])
                fig_3d.add_trace(
                    go.Scatter3d(
                        x=[w["longitude"] for w in ws],
                        y=[w["latitude"] for w in ws],
                        z=[z_base + 50.0] * len(ws),
                        mode="markers+text",
                        text=[w["source_id"] for w in ws],
                        marker=dict(size=5, color="#38bdf8", symbol="diamond"),
                        name="Water Sources",
                    )
                )
            fig_3d.update_layout(
                title=f"Nilgiris 3D Digital Twin — {m18_layer} (Exag {m18_exag}x, Stride {m18_stride})",
                scene=dict(xaxis_title="Longitude", yaxis_title="Latitude", zaxis_title="Elevation (m)"),
                height=520,
            )
            apply_plotly_theme(fig_3d, theme)
            st.plotly_chart(fig_3d, width="stretch")
        else:
            fig_2d = go.Figure(go.Contour(z=color_arr, colorscale=cscale))
            fig_2d.update_layout(title=f"2D Terrain & {m18_layer} Contour", height=440)
            apply_plotly_theme(fig_2d, theme)
            st.plotly_chart(fig_2d, width="stretch")

        with st.expander("Terrain Elevation & Landform Inspector", expanded=False):
            ic1, ic2 = st.columns(2)
            ir = ic1.number_input("Grid Row (0-63)", min_value=0, max_value=63, value=30, key="m18_insp_r")
            ic = ic2.number_input("Grid Col (0-63)", min_value=0, max_value=63, value=30, key="m18_insp_c")
            st.json(query_elevation_cell(int(ir), int(ic)))

    with tab_m19:
        from module19 import (
            analyze_burned_area_and_vegetation_change,
            get_module19_engine,
            get_satellite_provider_statuses,
            make_demo_spectral_pair,
        )

        m19 = get_module19_engine()
        st.caption(
            "Module 19 Advanced Satellite Intelligence & Earth Observation: Multi-provider status, "
            "MODIS/VIIRS fusion, historical export, and dNBR/NDVI burned-area & vegetation change analysis."
        )
        st.subheader("1. Satellite Provider Availability")
        st.dataframe(pd.DataFrame(get_satellite_provider_statuses()), width="stretch", hide_index=True)

        st.subheader("2. Historical Satellite Observations & Multi-Sensor Fusion")
        hist = m19.query_history(limit=1000)
        fusion = m19.fuse_observations(hist["observations"])
        f1, f2, f3 = st.columns(3)
        f1.metric("History Status", hist["status"])
        f2.metric("Cached Observations", hist["count"])
        f3.metric("Fused Event Clusters", len(fusion["fused_events"]))
        if fusion["conflicts"]:
            st.warning(f"Cross-sensor conflicts detected: {len(fusion['conflicts'])}")

        st.subheader("3. Burned Area & Vegetation Change (dNBR / dNDVI — Synthetic Demo Spectral Pair)")
        if st.button("Analyze Burned Area (dNBR / Cloud Mask)", key="m19_dnbr_btn"):
            pair = make_demo_spectral_pair()
            st.session_state["m19_ba"] = analyze_burned_area_and_vegetation_change(**pair, pixel_resolution_m=100.0)
        if "m19_ba" in st.session_state:
            ba = st.session_state["m19_ba"]
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Estimated Burned Area", f"{ba['estimated_burned_area_ha']} ha")
            b2.metric("Cloud Cover", f"{ba['cloud_cover_pct']}%")
            b3.metric("Wildfire Veg Loss", f"{ba['vegetation_change_ha']['wildfire_related_loss_ha']} ha")
            b4.metric("Provenance", ba["data_provenance"])
            fig_ba = go.Figure(go.Heatmap(z=ba["dnbr_grid"], colorscale="Inferno", zmin=-0.2, zmax=0.9))
            fig_ba.update_layout(title="dNBR Burn Severity Heatmap (Cloud Masked)", height=340)
            apply_plotly_theme(fig_ba, theme)
            st.plotly_chart(fig_ba, width="stretch")

    with tab_m20:
        from emergency_response import get_emergency_response_manager
        from module20 import CRITICAL_INFRASTRUCTURE_CATALOG, get_module20_engine

        m20 = get_module20_engine()
        er_m20 = get_emergency_response_manager()
        st.caption(
            "Module 20 Population & Critical Infrastructure Protection: Census 2011 settlement baseline, "
            "hospital/power/water facility threat scoring, vulnerability analytics, and human-authorized evacuation intelligence."
        )
        pop_data = m20.get_population_grid()
        c_p1, c_p2 = st.columns(2)
        fig_pop = go.Figure(go.Heatmap(z=pop_data["population_density_proxy_grid"], colorscale="Viridis"))
        fig_pop.update_layout(title="Estimated Population Density Proxy (64×64, Non-Census Proxy)", height=330)
        apply_plotly_theme(fig_pop, theme)
        c_p1.plotly_chart(fig_pop, width="stretch")

        # Critical infrastructure & settlements scatter map
        fig_inf = go.Figure()
        fig_inf.add_trace(
            go.Scatter(
                x=[s["longitude"] for s in pop_data["settlements"]],
                y=[s["latitude"] for s in pop_data["settlements"]],
                mode="markers+text",
                text=[s["name"] for s in pop_data["settlements"]],
                textposition="top center",
                marker=dict(size=11, color="#58a6ff"),
                name="Settlements",
            )
        )
        fig_inf.add_trace(
            go.Scatter(
                x=[f["longitude"] for f in CRITICAL_INFRASTRUCTURE_CATALOG],
                y=[f["latitude"] for f in CRITICAL_INFRASTRUCTURE_CATALOG],
                mode="markers",
                text=[f"{f['name']} ({f['category']})" for f in CRITICAL_INFRASTRUCTURE_CATALOG],
                marker=dict(size=9, color="#3fb950", symbol="diamond"),
                name="Critical Infrastructure",
            )
        )
        fig_inf.update_layout(title="Settlements & Critical Infrastructure Map", xaxis_title="Longitude", yaxis_title="Latitude", height=330)
        apply_plotly_theme(fig_inf, theme)
        c_p2.plotly_chart(fig_inf, width="stretch")

        incs_m20 = er_m20.list_incidents()
        if incs_m20:
            horizon_m20 = st.select_slider("Threat Time Horizon (min)", [0, 30, 60], value=60, key="m20_horizon")
            exp_m20 = m20.analyze_fire_exposure(incs_m20[-1]["incident_id"], time_horizon_min=int(horizon_m20))
            vuln_m20 = m20.assess_vulnerability(incs_m20[-1]["incident_id"])
            mk1, mk2, mk3 = st.columns(3)
            mk1.metric("Exposed Population (Est.)", exp_m20["estimated_total_exposed_population"])
            mk2.metric("Horizon Spread Buffer", f"{exp_m20['horizon_buffer_km']} km")
            mk3.metric("Facilities Tracked", len(exp_m20["facility_exposures"]))
            st.subheader("Settlement Vulnerability Ranking")
            st.dataframe(pd.DataFrame(vuln_m20["settlement_vulnerabilities"])[["name", "vulnerability_score", "vulnerability_tier", "nearest_hospital_km", "nearest_emergency_facility_km"]], width="stretch", hide_index=True)
            st.subheader("Critical Infrastructure Threat Status")
            st.dataframe(pd.DataFrame(exp_m20["facility_exposures"])[["name", "category", "distance_km", "threat_classification", "capacity_status"]], width="stretch", hide_index=True)
        else:
            st.info("Register or trigger an incident in 'Emergency Response' or 'Multi-Agent Intelligence (M17)' to compute live fire exposure & vulnerability.")

    with tab_m21:
        from module21 import ScenarioConfig, get_module21_lab

        lab = get_module21_lab()
        st.caption(
            "Module 21 Autonomous Scenario Laboratory: Reproducible Member 2 experiments, bounded-parallel Monte Carlo, "
            "parameter sensitivity, and multi-strategy Pareto trade-off analysis."
        )
        sc1, sc2, sc3, sc4 = st.columns(4)
        m21_wind = sc1.slider("Wind Speed (m/s)", 0.5, 18.0, 5.5, 0.5, key="m21_wind")
        m21_temp = sc2.slider("Temperature (C)", 18.0, 44.0, 31.0, 0.5, key="m21_temp")
        m21_hum = sc3.slider("Humidity (%)", 10.0, 85.0, 35.0, 1.0, key="m21_hum")
        m21_seed = sc4.number_input("Seed", min_value=1, max_value=99999, value=42, key="m21_seed")

        b1, b2, b3 = st.columns(3)
        if b1.button("Run Custom Scenario", key="m21_run_single_btn"):
            st.session_state["m21_single"] = lab.run_single_scenario(
                ScenarioConfig(
                    name="Interactive Lab Scenario",
                    wind_speed_m_s=float(m21_wind),
                    temperature_c=float(m21_temp),
                    humidity_pct=float(m21_hum),
                    seed=int(m21_seed),
                )
            )
        if b2.button("Run Monte Carlo (8 Trials)", key="m21_mc_btn"):
            st.session_state["m21_mc"] = lab.run_monte_carlo(
                n_runs=8,
                base_seed=int(m21_seed),
                base_wind_m_s=float(m21_wind),
                base_temp_c=float(m21_temp),
                base_humidity_pct=float(m21_hum),
            )
        if b3.button("Run Pareto Strategy Comparison", type="primary", key="m21_pareto_btn"):
            st.session_state["m21_pareto"] = lab.compare_strategies_pareto(seed=int(m21_seed))

        if "m21_single" in st.session_state:
            s_res = st.session_state["m21_single"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Burned Area", f"{s_res['burned_area_ha']} ha")
            k2.metric("Resource Cost", s_res["estimated_resource_cost"])
            k3.metric("Pop Exposure (Est.)", s_res["estimated_population_exposure"])
            k4.metric("Runtime", f"{s_res['duration_ms']} ms")

        if "m21_mc" in st.session_state:
            mc = st.session_state["m21_mc"]
            st.info(mc["scientific_disclaimer"])
            mc_df = pd.DataFrame(mc["trials"])
            fig_mc = go.Figure(go.Histogram(x=mc_df["burned_area_ha"], marker_color="#58a6ff"))
            fig_mc.update_layout(title=f"Monte Carlo Burned Area Distribution (Mean {mc['burned_area_ha_stats']['mean']} ha ± {mc['burned_area_ha_stats']['ci95']} CI95)", height=300)
            apply_plotly_theme(fig_mc, theme)
            st.plotly_chart(fig_mc, width="stretch")

        if "m21_pareto" in st.session_state:
            par = st.session_state["m21_pareto"]
            p_df = pd.DataFrame(par["strategies"])
            fig_par = go.Figure(
                go.Scatter(
                    x=p_df["estimated_resource_cost"],
                    y=p_df["burned_area_ha"],
                    mode="markers+text",
                    text=p_df["strategy"],
                    textposition="top center",
                    marker=dict(size=12, color=["#3fb950" if ok else "#8b949e" for ok in p_df["pareto_optimal"]]),
                )
            )
            fig_par.update_layout(title="Pareto Trade-off: Resource Cost vs Burned Area (Green = Pareto Optimal)", xaxis_title="Estimated Resource Cost", yaxis_title="Burned Area (ha)", height=330)
            apply_plotly_theme(fig_par, theme)
            st.plotly_chart(fig_par, width="stretch")
            st.dataframe(p_df[["strategy", "burned_area_ha", "estimated_resource_cost", "estimated_population_exposure", "pareto_optimal"]], width="stretch", hide_index=True)
            md_rep = lab.export_report_markdown(par["experiment_id"])
            st.download_button("Export Experiment Report (.md)", data=md_rep, file_name=f"{par['experiment_id']}.md", mime="text/markdown", key="m21_dl_btn")

    with tab_m22:
        from module22 import get_module22_engine, list_registered_models

        m22 = get_module22_engine()
        st.caption(
            "Module 22 Explainable AI, Scientific Validation & Model Intelligence: Unified model registry, "
            "leak-free temporal holdout, Platt calibration, permutation XAI, and PSI drift monitoring."
        )
        st.subheader("1. Unified Model Registry")
        st.dataframe(pd.DataFrame(list_registered_models())[["model_id", "version", "model_type", "validation_status", "evaluation_dataset"]], width="stretch", hide_index=True)

        m22_seed = st.number_input("Validation Seed", min_value=1, max_value=99999, value=42, key="m22_seed")
        if st.button("Run Scientific Evaluation, Calibration & XAI", type="primary", key="m22_eval_btn"):
            st.session_state["m22_report"] = m22.generate_scientific_report(seed=int(m22_seed))

        if "m22_report" in st.session_state:
            rep = st.session_state["m22_report"]
            ev = rep["evaluation"]
            xai = rep["explainability"]
            if ev.get("available"):
                comp_rows = []
                for label, key_m in [("Uncalibrated RF", "uncalibrated_rf"), ("Calibrated RF", "calibrated_rf"), ("Baseline Heuristic", "baseline_heuristic")]:
                    m_d = ev[key_m]
                    comp_rows.append({"model": label, "roc_auc": m_d["roc_auc"], "pr_auc": m_d["pr_auc"], "brier_score": m_d["brier_score"], "ece": m_d["calibration_error"], "f1": m_d["f1"]})
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

                c_roc, c_cal = st.columns(2)
                fig_roc = go.Figure()
                for label, key_m, col_c in [("Uncalibrated RF", "uncalibrated_rf", "#58a6ff"), ("Calibrated RF", "calibrated_rf", "#3fb950"), ("Baseline", "baseline_heuristic", "#f0883e")]:
                    rc = ev[key_m]["roc_curve"]
                    fig_roc.add_trace(go.Scatter(x=rc["fpr"], y=rc["tpr"], mode="lines", name=label, line=dict(color=col_c)))
                fig_roc.update_layout(title="ROC Curve (CAL01 Temporal Holdout)", xaxis_title="FPR", yaxis_title="TPR", height=320)
                apply_plotly_theme(fig_roc, theme)
                c_roc.plotly_chart(fig_roc, width="stretch")

                fig_rel = go.Figure()
                for label, key_m, col_c in [("Uncalibrated RF", "uncalibrated_rf", "#58a6ff"), ("Calibrated RF", "calibrated_rf", "#3fb950")]:
                    rd = ev[key_m]["reliability_diagram"]
                    fig_rel.add_trace(go.Scatter(x=rd["mean_predicted"], y=rd["fraction_positive"], mode="lines+markers", name=label, line=dict(color=col_c)))
                fig_rel.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect Calibration", line=dict(dash="dash", color="#8b949e")))
                fig_rel.update_layout(title="Reliability / Calibration Diagram", xaxis_title="Mean Predicted Prob", yaxis_title="Observed Positive Fraction", height=320)
                apply_plotly_theme(fig_rel, theme)
                c_cal.plotly_chart(fig_rel, width="stretch")

                if xai.get("available"):
                    st.subheader("Explainable AI — Permutation Feature Importance")
                    st.caption(xai["causation_disclaimer"])
                    df_imp = pd.DataFrame(xai["global_permutation_importance"])
                    fig_imp = go.Figure(go.Bar(x=df_imp["feature"], y=df_imp["importance_mean"], marker_color="#a371f7"))
                    fig_imp.update_layout(title="Global Permutation Importance (Held-Out Fold)", height=280)
                    apply_plotly_theme(fig_imp, theme)
                    st.plotly_chart(fig_imp, width="stretch")

                st.download_button("Download Scientific Report (.md)", data=rep["markdown"], file_name=f"fireline_m22_report_seed{m22_seed}.md", mime="text/markdown", key="m22_dl_btn")

        with st.expander("Model Drift Monitor (PSI)", expanded=False):
            dc1, dc2, dc3 = st.columns(3)
            dt = dc1.slider("Temp Shift (C)", -5.0, 10.0, 0.0, 0.5, key="m22_dt")
            dh = dc2.slider("Humidity Shift (%)", -25.0, 20.0, 0.0, 1.0, key="m22_dh")
            dw = dc3.slider("Wind Multiplier", 0.5, 2.5, 1.0, 0.1, key="m22_dw")
            st.json(m22.detect_feature_drift(temp_offset_c=dt, humidity_offset_pct=dh, wind_multiplier=dw))

    with tab_m23:
        from module23 import get_api_metrics, get_backup_manager, get_security_manager, get_system_health

        sec = get_security_manager()
        bkp = get_backup_manager()
        health = get_system_health(metrics=get_api_metrics())
        sec_stats = sec.summary_stats()

        st.caption(
            "Module 23 System Operations & Security Center: Application/DB health, RBAC authentication, "
            "security audit explorer, and transaction-safe backup management."
        )
        st.subheader("A. System Overview & D. Service Monitoring")
        h1, h2, h3, h4 = st.columns(4)
        h1.metric("App Status", health["application_status"])
        h2.metric("Database", health["database_status"])
        h3.metric("External FIRMS", health["external_firms_status"])
        h4.metric("Benchmark Data", health["benchmark_dataset_status"])

        st.subheader("B. Security Dashboard & F. User/Permission Management")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Registered Users", sec_stats["total_users"])
        s2.metric("Active Sessions", sec_stats["active_sessions"])
        s3.metric("Failed Logins", sec_stats["failed_logins"])
        s4.metric("Permission Denials", sec_stats["permission_denials"])

        with st.expander("Operator Sign-In / Session Control", expanded=False):
            u_in = st.text_input("Username", value="admin", key="m23_user")
            p_in = st.text_input("Password", type="password", value="", key="m23_pass")
            lc1, lc2 = st.columns(2)
            if lc1.button("Sign In", key="m23_login_btn"):
                try:
                    tok = sec.authenticate(u_in, p_in)
                    st.session_state["m23_session"] = tok
                    st.success(f"Authenticated as {tok['username']} ({tok['role']})")
                except PermissionError as exc:
                    st.error(str(exc))
            if lc2.button("Sign Out", key="m23_logout_btn"):
                cur_s = st.session_state.pop("m23_session", None)
                if cur_s:
                    sec.logout(cur_s["access_token"])
                st.info("Signed out.")

        st.dataframe(pd.DataFrame(sec.list_users())[["username", "role", "active", "created_at_utc"]], width="stretch", hide_index=True)

        st.subheader("C. Audit Explorer")
        audit_res_filter = st.selectbox("Filter Audit Result", ["ALL", "SUCCESS", "FAILURE", "DENIED"], key="m23_aud_res")
        aud_rows = sec.query_audit_logs(result_filter=None if audit_res_filter == "ALL" else audit_res_filter)
        if aud_rows:
            st.dataframe(pd.DataFrame(aud_rows), width="stretch", hide_index=True)
        else:
            st.info("No matching audit records.")

        st.subheader("E. Backup Management")
        bc1, bc2 = st.columns(2)
        if bc1.button("Create Backup Snapshot", key="m23_bkp_btn"):
            mf = bkp.create_backup(actor="dashboard_operator")
            st.success(f"Created backup {mf['backup_id']}")
        backups = bkp.list_backups()
        if backups:
            st.dataframe(pd.DataFrame(backups)[["backup_id", "created_at_utc", "created_by", "status"]], width="stretch", hide_index=True)
            sel_bkp = bc2.selectbox("Verify Backup Integrity", [b["backup_id"] for b in backups], key="m23_bkp_sel")
            if bc2.button("Verify Checksums", key="m23_bkp_ver_btn"):
                st.json(bkp.verify_backup(sel_bkp))

    with tab_module13:
        st.subheader("Module 13 — Unified Physics Simulation")
        st.caption("Controlled ignition and experimental propagation using the validated Nilgiris grid; no automatic ignition from risk.")
        m13_scenario = st.selectbox("Scenario", ["baseline", "high_wind", "low_humidity", "high_temperature", "drought", "combined_extreme"], key="m13_scenario")
        m13_duration = st.select_slider("Duration (s)", options=[60, 120, 300, 600], value=300, key="m13_duration")
        if st.button("Run controlled Module 13 simulation", key="run_module13"):
            try:
                sample_path = PROJECT_ROOT / "data" / "nilgiris_sample" / "nilgiris_environmental_grid_sample.csv"
                run_scenario_comparison(
                    EnvironmentalGrid.from_csv(sample_path),
                    [{"cell_id": "NG_05_05"}],
                    config=UnifiedSimulationConfig(duration_seconds=float(m13_duration), output_dir=str(PROJECT_ROOT / "outputs" / "module13")),
                    output_dir=PROJECT_ROOT / "outputs" / "module13",
                )
                st.session_state["module13_output_dir"] = PROJECT_ROOT / "outputs" / "module13" / f"scenario_{m13_scenario}"
                st.success("All six Module 13 scenarios completed and comparison outputs were written.")
            except Exception as exc:
                st.error(f"Module 13 simulation failed: {exc}")
        m13_output_dir = st.session_state.get("module13_output_dir", PROJECT_ROOT / "outputs" / "module13" / f"scenario_{m13_scenario}")
        m13_outputs = _load_module13_outputs(m13_output_dir)
        if m13_outputs is not None:
            m13_summary = m13_outputs["summary"]
            m13_timeline = m13_outputs["timeline"]
            m13_state_grid = m13_outputs["state_grid"]
            m13_snapshot = m13_summary.get("final_snapshot", {})
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Simulation time", f"{m13_snapshot['simulation_time']:.0f} s")
            m2.metric("Burned area", f"{m13_snapshot['burned_area_ha']:.4f} ha")
            m3.metric("Burning cells", m13_snapshot["active_fire_count"])
            m4.metric("Perimeter", f"{m13_snapshot['perimeter_length_m']:.1f} m")
            fire_state_grid = m13_state_grid.pivot(index="grid_row", columns="grid_col", values="fire_state")
            state_fig = go.Figure(go.Heatmap(z=fire_state_grid.to_numpy(), colorscale=[[0, "#233044"], [0.33, "#ff4b2b"], [0.66, "#30363d"], [1, "#111111"]], zmin=0, zmax=3, colorbar_title="State"))
            state_fig.update_layout(height=420, title="Module 13 fire state")
            apply_plotly_theme(state_fig, theme)
            st.plotly_chart(state_fig, width="stretch")
            st.line_chart(m13_timeline.set_index("simulation_time")[["burned_area_ha", "spread_rate_m2_s"]])
            st.dataframe(m13_timeline, width="stretch", hide_index=True)
            if m13_outputs["comparison"] is not None:
                st.json(m13_outputs["comparison"])
        else:
            st.info("No complete persisted Module 13 output set is available yet. Run a controlled simulation to generate it.")

    with tab_module14:
        st.subheader("Module 14 — Predictive Intelligence & Emergency Decision Support")
        st.caption("Evidence-based screening over Modules 11–13. Exposure is not confirmed damage; route status requires current field validation.")
        if st.button("Analyze current Modules 11–13 outputs", key="run_module14"):
            try:
                result = Module14Engine(Module14Config(project_root=PROJECT_ROOT)).analyze()
                st.session_state["module14_result"] = result
                st.success("Module 14 analysis completed with provenance-preserving outputs.")
            except Exception as exc:
                st.error(f"Module 14 analysis failed: {exc}")
        if "module14_result" in st.session_state:
            module14_result = st.session_state["module14_result"]
            overview = module14_result.overview
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Exposed infrastructure", overview["total_exposed_infrastructure"])
            q2.metric("Potentially exposed settlements", overview["potentially_affected_settlements"])
            q3.metric("Active alerts", overview["active_alerts"])
            q4.metric("Simulated burned cells", overview["maximum_simulated_burned_cells"])
            forecast = pd.DataFrame(module14_result.impact_forecast)
            if not forecast.empty:
                st.plotly_chart(go.Figure(go.Scatter(x=forecast["horizon_seconds"], y=forecast["burned_area_ha"], mode="lines+markers")), width="stretch")
                st.dataframe(forecast, width="stretch", hide_index=True)
            st.write("Alerts")
            st.dataframe(pd.DataFrame(module14_result.alerts), width="stretch", hide_index=True)
            st.json(module14_result.decisions)

    with tab_mission01:
        st.subheader("Mission 01 — 64×64 (100m, 10-min) Autonomous Simulation & Strategy Comparison")
        st.caption("Compares BASELINE, STATIC, OPTIMIZED (HiGHS MILP), and ADAPTIVE interventions over identical initial terrain, fuel, weather, ignitions, and random seeds.")
        m01_c1, m01_c2 = st.columns(2)
        m01_steps = m01_c1.slider("Simulation steps (10 min each)", 4, 18, 10, key="m01_steps")
        m01_seeds_raw = m01_c2.text_input("Seeds (comma-separated)", "42,101", key="m01_seeds")
        if st.button("Run 4-Scenario Mission 01 Benchmark", type="primary", key="run_m01"):
            try:
                parsed_seeds = [int(s.strip()) for s in m01_seeds_raw.split(",") if s.strip()]
                st.session_state["mission01_eval"] = run_mission01_eval(
                    data_dir=str(PROJECT_ROOT / "output"),
                    seeds=parsed_seeds or (42,),
                    steps=int(m01_steps),
                )
            except Exception as exc:
                st.error(f"Mission 01 run failed: {exc}")
        if "mission01_eval" in st.session_state:
            m01_res = st.session_state["mission01_eval"]
            st.json(m01_res["specification"])
            df_m01 = pd.DataFrame(m01_res["summary"])
            st.dataframe(df_m01, width="stretch", hide_index=True)
            fig_m01 = go.Figure()
            fig_m01.add_trace(go.Bar(x=df_m01["strategy"], y=df_m01["total_burned_area_ha_mean"], name="Burned Area (ha)", marker_color="#f0883e"))
            fig_m01.add_trace(go.Bar(x=df_m01["strategy"], y=df_m01["total_resource_consumed_mean"], name="Resource Consumed", marker_color="#58a6ff"))
            fig_m01.update_layout(barmode="group", title="Mission 01 Strategy Comparison (Mean across seeds)", height=360)
            apply_plotly_theme(fig_m01, theme)
            st.plotly_chart(fig_m01, width="stretch")

    with tab_synthetic_firms:
        from synthetic_firms import (
            PROVENANCE_LABEL,
            BlackoutIntelligencePipeline,
            BlindEvaluationManager,
            SCENARIO_SPECS,
            SyntheticDatasetValidator,
        )

        st.warning(PROVENANCE_LABEL)
        st.caption(
            "64×64 grid (100 m cells, 10-min steps, 375 m VIIRS-inspired footprint). "
            "Strict temporal gate: checkpoint T only ingests packets with available_step <= T. "
            "BLIND01 & BLIND02 ground truth remain isolated under evaluator_only/."
        )
        s_col1, s_col2 = st.columns(2)
        syn_scenario = s_col1.selectbox(
            "Synthetic scenario",
            list(SCENARIO_SPECS.keys()),
            index=0,
            key="syn_firms_scenario",
        )
        max_steps = SCENARIO_SPECS[syn_scenario].steps
        syn_step = s_col2.slider(
            "Checkpoint step T (10-min interval)",
            min_value=0,
            max_value=max_steps,
            value=min(6, max_steps),
            key="syn_firms_step",
        )
        if st.button("Run BLACKOUT Reconstruction & Forecast", type="primary", key="run_syn_firms_btn"):
            try:
                pipeline = BlackoutIntelligencePipeline()
                out = pipeline.run_checkpoint(syn_scenario, int(syn_step))
                eval_res = BlindEvaluationManager().evaluate_checkpoint(out)
                val_res = SyntheticDatasetValidator().validate_all()
                st.session_state["syn_firms_result"] = {
                    "out": out,
                    "eval": eval_res,
                    "val": val_res,
                }
            except Exception as exc:
                st.error(f"Synthetic BLACKOUT run failed: {exc}")

        if "syn_firms_result" in st.session_state:
            res = st.session_state["syn_firms_result"]
            out = res["out"]
            ev = res["eval"]
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Available packets (<= T)", out["available_packet_count"])
            m2.metric("Mean uncertainty", f"{float(out['uncertainty_grid'].mean()):.3f}")
            m3.metric("Max 30m spread prob", f"{float(out['new_spread_30m_prob'].max()):.2f}")
            m4.metric("Dataset valid", "PASS" if res["val"]["valid"] else "FAIL")

            c1, c2, c3 = st.columns(3)
            for col_ui, title, z_arr, cs in [
                (c1, f"Observed ({syn_scenario} T={syn_step})", out["observed_grid"], "YlOrRd"),
                (c2, "Reconstructed Active Prob", out["reconstructed_prob_grid"], "Inferno"),
                (c3, "30-min Forecast Prob", out["forecast_30m_prob"], "Hot"),
            ]:
                fig_s = go.Figure(go.Heatmap(z=z_arr, colorscale=cs, zmin=0.0, zmax=1.0))
                fig_s.update_layout(title=f"{title}<br><sup>{PROVENANCE_LABEL}</sup>", height=320)
                apply_plotly_theme(fig_s, theme)
                col_ui.plotly_chart(fig_s, width="stretch")

            st.subheader("Dynamic Sensor Reliability & Evaluation")
            st.json({
                "reliability_by_source": out["reliability_by_source"],
                "containment_assignments": len(out["containment_recommendations"].get("assignments", [])),
                "evaluation_metrics": ev,
            })

    with tab_emergency:
        from emergency_response import NILGIRIS_WATER_SOURCES, get_emergency_response_manager

        er_mgr = get_emergency_response_manager()
        st.caption(
            "Phase 9 Autonomous Emergency Response & Vehicle Dispatch. "
            "Simulated fleet & telemetry (SIMULATED_DISPATCH); human verification and explicit operator approval are mandatory before any dispatch."
        )
        ec1, ec2, ec3 = st.columns(3)
        if ec1.button("Trigger Detection from BLACKOUT / Sim", key="er_trigger_btn"):
            res = er_mgr.register_detection(
                latitude=11.4250,
                longitude=76.7100,
                detection_source="RECONSTRUCTED_FIRE_STATE",
                observation_confidence=0.82,
                fire_probability=0.84,
                estimated_affected_area_ha=7.5,
                estimated_perimeter_m=1200.0,
                fire_intensity=68.0,
                is_synthetic=True,
                notes="Triggered from BLACKOUT / Synthetic Satellite Lab",
            )
            st.session_state["er_last_msg"] = f"Detection: {res['incident']['incident_id']} (created={res['created']})"
        er_operator = ec2.text_input("Operator ID", value="commander_01", key="er_operator_id")
        if ec3.button("Generate Dispatch Plan", key="er_recommend_btn"):
            incs = er_mgr.list_incidents()
            if incs:
                try:
                    dsp = er_mgr.recommend_dispatch(incs[-1]["incident_id"])
                    st.session_state["er_last_msg"] = f"Recommended {dsp['dispatch_id']} -> {dsp['vehicle_id']}"
                except Exception as exc:
                    st.error(str(exc))
            else:
                st.warning("No incidents registered yet.")

        if st.session_state.get("er_last_msg"):
            st.info(st.session_state["er_last_msg"])

        incidents = er_mgr.list_incidents()
        dispatches = er_mgr.list_dispatches()
        vehicles = er_mgr.list_vehicles()

        st.subheader("A. Incident Command Center")
        if incidents:
            st.dataframe(pd.DataFrame(incidents)[["incident_id", "detection_source", "incident_severity", "observation_confidence", "estimated_affected_area_ha", "verification_status", "is_synthetic"]], width="stretch", hide_index=True)
            sel_inc = st.selectbox("Select Incident", [i["incident_id"] for i in incidents], key="er_sel_inc")
            if st.button("Verify Selected Incident (Human Confirmation)", key="er_verify_btn"):
                er_mgr.verify_incident(sel_inc, operator_id=er_operator, verified=True)
                st.success(f"{sel_inc} marked VERIFIED by {er_operator}")
        else:
            st.info("No active emergency incidents. Click 'Trigger Detection from BLACKOUT / Sim' to register one.")

        st.subheader("B. Vehicle Fleet & C. Resource Allocation")
        st.dataframe(pd.DataFrame(vehicles)[["agent_id", "name", "agent_type", "availability", "remaining_water", "water_capacity", "remaining_fuel", "is_simulated_vehicle"]], width="stretch", hide_index=True)
        res_avail = er_mgr.get_resources_availability()
        st.dataframe(pd.DataFrame(res_avail["inventory"]), width="stretch", hide_index=True)

        if dispatches:
            st.subheader("D. Dispatch Approval & E. Live Response Map")
            sel_dsp_id = st.selectbox("Active Dispatch", [d["dispatch_id"] for d in dispatches], key="er_sel_dsp")
            dsp = er_mgr.get_dispatch(sel_dsp_id)
            st.json({
                "dispatch_id": dsp["dispatch_id"],
                "incident_id": dsp["incident_id"],
                "status": dsp["status"],
                "execution_mode": dsp["execution_mode"],
                "vehicle": f"{dsp['vehicle_id']} ({dsp['vehicle_name']})",
                "water_plan": dsp["water_plan"],
                "operational_risks": dsp["operational_risks"],
            })

            b1, b2, b3, b4 = st.columns(4)
            if b1.button("APPROVE DISPATCH", type="primary", key="er_approve_btn"):
                try:
                    er_mgr.approve_dispatch(sel_dsp_id, operator_id=er_operator)
                    er_mgr.execute_dispatch(sel_dsp_id, operator_id=er_operator)
                    st.success(f"{sel_dsp_id} approved & executed (SIMULATED_DISPATCH).")
                except Exception as exc:
                    st.error(str(exc))
            if b2.button("REJECT DISPATCH", key="er_reject_btn"):
                er_mgr.reject_dispatch(sel_dsp_id, operator_id=er_operator, reason="Operator rejected")
                st.warning(f"{sel_dsp_id} rejected.")
            if b3.button("Advance Telemetry Step", key="er_advance_btn"):
                try:
                    er_mgr.advance_dispatch(sel_dsp_id, step_fraction=0.5)
                except Exception as exc:
                    st.warning(str(exc))
            if b4.button("Cancel Dispatch", key="er_cancel_btn"):
                try:
                    er_mgr.cancel_dispatch(sel_dsp_id, operator_id=er_operator, reason="Operator cancelled")
                except Exception as exc:
                    st.warning(str(exc))

            # Route & Staging Map
            inc_obj = er_mgr.get_incident(dsp["incident_id"])
            fig_er = go.Figure()
            fig_er.add_trace(go.Scatter(x=[inc_obj["longitude"]], y=[inc_obj["latitude"]], mode="markers", marker=dict(size=14, color="#f85149"), name="Fire Incident"))
            fig_er.add_trace(go.Scatter(x=[dsp["destination"]["longitude"]], y=[dsp["destination"]["latitude"]], mode="markers", marker=dict(size=12, color="#3fb950", symbol="diamond"), name="Safe Staging"))
            if dsp.get("routes"):
                pr = dsp["routes"]["primary_route"]["waypoints"]
                ar = dsp["routes"]["alternative_route"]["waypoints"]
                fig_er.add_trace(go.Scatter(x=[w["longitude"] for w in pr], y=[w["latitude"] for w in pr], mode="lines+markers", line=dict(color="#58a6ff", width=3), name="Primary Route (Est.)"))
                fig_er.add_trace(go.Scatter(x=[w["longitude"] for w in ar], y=[w["latitude"] for w in ar], mode="lines", line=dict(color="#d29922", dash="dash"), name="Alternative Route"))
            fig_er.add_trace(go.Scatter(x=[w["longitude"] for w in NILGIRIS_WATER_SOURCES], y=[w["latitude"] for w in NILGIRIS_WATER_SOURCES], mode="markers", marker=dict(size=9, color="#38bdf8", symbol="square"), name="Water Sources"))
            fig_er.update_layout(title="Emergency Response Staging & Route Map (Estimated)", xaxis_title="Longitude", yaxis_title="Latitude", height=380)
            apply_plotly_theme(fig_er, theme)
            st.plotly_chart(fig_er, width="stretch")

        with st.expander("F. Audit Log", expanded=False):
            st.dataframe(pd.DataFrame(er_mgr.get_audit_log()), width="stretch", hide_index=True)

        if incidents:
            from module15 import get_module15_engine

            m15 = get_module15_engine()
            st.subheader("G. Module 15 — Evacuation Corridors & Multi-Scenario Optimization")
            target_inc = incidents[-1]["incident_id"]
            evac = m15.plan_evacuation_corridors(target_inc)
            if evac["corridors"]:
                st.dataframe(
                    pd.DataFrame(evac["corridors"])[["zone_name", "evacuation_priority", "distance_from_fire_km", "route_status", "estimated_route_km", "confidence", "data_provenance"]],
                    width="stretch",
                    hide_index=True,
                )
            if st.button("Run Module 15 Multi-Scenario Optimization", key="m15_opt_btn"):
                try:
                    st.session_state["m15_scenarios"] = m15.optimize_multi_scenario([i["incident_id"] for i in incidents])
                except Exception as exc:
                    st.error(str(exc))
            if "m15_scenarios" in st.session_state:
                sc_df = pd.DataFrame(st.session_state["m15_scenarios"]["scenarios"])
                st.dataframe(sc_df[["scenario", "reason", "expected_benefit", "confidence"]], width="stretch", hide_index=True)

    with tab_prediction:
        if prediction is None:
            st.info("No prediction generated.")
        else:
            st.write({"simulation_id": prediction.scenario_id, "window_origin": prediction.window_origin,
                      "data_status": prediction.data_status, "warnings": prediction.warnings})
            uncertainty = go.Figure(go.Heatmap(z=prediction.uncertainty_map, colorscale="Viridis"))
            uncertainty.update_layout(title="Prediction uncertainty")
            apply_plotly_theme(uncertainty, theme)
            st.plotly_chart(uncertainty, width="stretch")
            risk = prediction.risk_map[np.isfinite(prediction.risk_map)]
            st.metric("Mean risk score", f"{float(np.mean(risk)):.3f}" if risk.size else "n/a")
            st.dataframe(pd.DataFrame({"risk_class": prediction.risk_class.reshape(-1)}).value_counts().reset_index(),
                         width="stretch", hide_index=True)

    with tab_coordination:
        st.caption("missing_fields and haversine_approximation remain visible in Member 4 outputs.")
        st.dataframe(pd.DataFrame(coordination.get("agents", [])), width="stretch", hide_index=True)
        st.json({"decisions": coordination.get("decisions", []),
                 "pending_decisions": coordination.get("pending_decisions", [])})

    with tab_resources:
        st.json(state["resources"])
        alerts = coordination.get("alerts", []) if coordination else []
        st.warning(f"{len(alerts)} resource alert(s) active") if alerts else st.success("No active resource alerts")

    with tab_commander:
        pending = coordination.get("pending_decisions", []) if coordination else []
        if pending:
            mission_id = st.selectbox("Pending mission", [d["decision_id"] for d in pending])
            note = st.text_input("Commander note", "Dashboard approval")
            approve, reject = st.columns(2)
            if approve.button("Approve mission", type="primary"):
                try:
                    orchestrator.approve_mission(mission_id, note)
                    orchestrator.predict()
                    st.rerun()
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))
            if reject.button("Reject mission"):
                try:
                    orchestrator.reject_mission(mission_id, note or "Rejected by commander")
                    st.rerun()
                except (RuntimeError, ValueError) as exc:
                    st.error(str(exc))
        else:
            st.info("No pending missions. Advance or refresh to reassess.")
        st.subheader("Commander history")
        if orchestrator.commander_history:
            st.dataframe(pd.DataFrame(orchestrator.commander_history), width="stretch", hide_index=True)
        else:
            st.info("No commander decisions recorded yet.")
        st.subheader("Intervention history")
        if orchestrator.intervention_history:
            st.dataframe(pd.DataFrame(orchestrator.intervention_history), width="stretch", hide_index=True)
        else:
            st.info("No suppression interventions applied yet.")
