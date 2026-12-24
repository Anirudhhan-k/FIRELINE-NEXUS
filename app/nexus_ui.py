"""Module 25 — FIRELINE NEXUS: Next-Generation Unified Wildfire Intelligence Interface."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from api_client import get_api_client
from emergency_response import NILGIRIS_WATER_SOURCES, get_emergency_response_manager
from firms.geography import NILGIRIS_BOUNDS, REGION_BOUNDS
from firms.global_monitoring import MonitoringAreaStore, cluster_hotspots_to_incidents
from firms.multi_source import OBSERVATION_WINDOWS_DAYS, SUPPORTED_LIVE_SOURCES
from firms.storage import ObservationStore
from maplibre_fire_map_v4 import render_maplibre_fire_map
from module15 import get_module15_engine
from module16 import get_module16_engine
from module17 import get_module17_coordinator
from module18 import get_module18_twin, query_elevation_cell
from module19 import analyze_burned_area_and_vegetation_change, get_module19_engine, get_satellite_provider_statuses, make_demo_spectral_pair
from module20 import CRITICAL_INFRASTRUCTURE_CATALOG, get_module20_engine
from module21 import ScenarioConfig, get_module21_lab
from module22 import get_module22_engine, list_registered_models
from module23 import get_api_metrics, get_backup_manager, get_security_manager, get_system_health
from module24 import get_module24_command_center
from module25 import MODULE_DEPENDENCY_EDGES, NEXUS_NAVIGATION_GROUPS, global_nexus_search
from module26 import ALL_GLOBAL_REGIONS, get_module26_global
from module27 import SCENARIO_PRESETS, SUPPORTED_HORIZONS, get_module27_engine
from module28 import get_module28_engine
from module29 import get_module29_engine
from module30 import get_module30_engine
from module31 import get_module31_engine
from module32 import ObservationCategory, get_module32_engine
from module33 import get_module33_engine
from module34 import get_module34_engine
from module35 import get_module35_engine
from module36 import get_module36_engine
from module37 import get_module37_engine
from module38 import get_module38_engine
from module39 import get_module39_engine
from module40 import build_module_inventory, get_module40_engine
from fire_glass import apply_fire_glass
from liquid_glass import liquid_glass_card, render_liquid_glass_runtime
from nexus_theme import build_nexus_css
from synthetic_firms import PROVENANCE_LABEL, BlackoutIntelligencePipeline, BlindEvaluationManager, SCENARIO_SPECS
from theme import apply_nexus_plotly_theme as apply_plotly_theme

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _format_utc_timestamp(raw_ts: Any) -> str:
    val = str(raw_ts or "").strip()
    if not val or val.lower() in {"none", "never", "unavailable"}:
        return "No sync yet"
    try:
        from datetime import datetime

        dt = datetime.fromisoformat(val.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M UTC")
    except ValueError:
        return val


def _load_firms_cache(region_name: str) -> tuple[list[dict[str, Any]], str]:
    db_path = PROJECT_ROOT / "data" / "firms_observations.sqlite3"
    if not db_path.is_file():
        return [], "UNAVAILABLE"
    store = ObservationStore(db_path)
    try:
        rows = store.list_recent(limit=1500)
        status = store.last_ingestion_status()
    finally:
        store.close()
    last_ts = _format_utc_timestamp(status.get("last_fetched_at_utc"))
    return rows, last_ts


def _render_top_command_bar(st, region_name: str, window_label: str, last_ts: str, active_page: str, api_transport: str = "IN_PROCESS_FASTAPI") -> str:
    sync_cls = "nexus-pill--safe" if last_ts not in ("No sync yet", "never", "UNAVAILABLE") else "nexus-pill--danger"
    sync_icon = "✓" if last_ts not in ("No sync yet", "never", "UNAVAILABLE") else "▲"
    api_cls = "nexus-pill--safe" if api_transport == "LIVE_FASTAPI_HTTP" else ("nexus-pill--cyan" if api_transport == "IN_PROCESS_FASTAPI" else "nexus-pill--danger")
    api_icon = "✓" if api_transport == "LIVE_FASTAPI_HTTP" else ("◆" if api_transport == "IN_PROCESS_FASTAPI" else "▲")
    st.markdown(
        f"""
        <div class="liquid-glass liquid-glass--fire nexus-topbar" data-lg-id="lg-topbar" data-lg-edge="28" data-lg-scale="70" style="--lg-filter: url(#lg-topbar);">
            <div><span class="nexus-brand">FIRELINE NEXUS</span> &nbsp; <span class="nexus-pill nexus-pill--fire">● {active_page}</span></div>
            <div>
                <span class="nexus-pill">● REGION: {region_name}</span>
                <span class="nexus-pill nexus-pill--cyan">◆ WINDOW: {window_label}</span>
                <span class="nexus-pill {sync_cls}">{sync_icon} SYNC: {last_ts}</span>
                <span class="nexus-pill {api_cls}">{api_icon} API: {api_transport}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    q = st.text_input("Global Nexus Search (incidents, regions, settlements, models, modules...)", value="", key="nexus_global_search")
    if q.strip():
        res = global_nexus_search(q)
        if res["results"]:
            df_s = pd.DataFrame(res["results"])
            st.dataframe(df_s[["category", "title", "detail", "target_page"]], width="stretch", hide_index=True)
        else:
            st.caption(f"No matches for '{q}'.")
    return q


def _render_structured_panel(st, title: str, data: Any, *, raw_label: str = "Advanced Data / Raw JSON") -> None:
    """Render structured operational summary tables/metrics with raw JSON tucked into an expander."""
    if title:
        st.markdown(f"**{title}**")
    if isinstance(data, dict):
        rows = []
        for k, v in data.items():
            if isinstance(v, (dict, list)):
                summary = f"{len(v)} items" if isinstance(v, list) else f"{len(v)} fields"
            else:
                summary = str(v)
            rows.append({"Field": str(k).replace("_", " ").title(), "Value": summary})
        if rows:
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    elif isinstance(data, list) and data:
        st.dataframe(pd.DataFrame(data), width="stretch", hide_index=True)
    with st.expander(raw_label, expanded=False):
        st.json(data)


def _render_source_transparency_table(st, source_labels: dict[str, Any], last_ts: str) -> None:
    rows = []
    for src, status in source_labels.items():
        st_str = str(status)
        cls = "Synthetic / Simulated" if ("SIM" in st_str.upper() or "SYNTH" in st_str.upper()) else ("Cached" if "CACHED" in st_str.upper() else "Operational / Reference")
        rows.append({
            "Data Source": str(src).replace("_", " ").title(),
            "Source Status": st_str,
            "Last Updated (UTC)": last_ts,
            "Classification": cls,
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    with st.expander("Advanced Data / Raw JSON", expanded=False):
        st.json(source_labels)


def _render_cell_inspector(st, cell: dict[str, Any]) -> None:
    m1, m2, m3 = st.columns(3)
    m1.metric("Elevation (m)", f"{cell.get('elevation_m', 'N/A')}")
    m2.metric("Slope (deg)", f"{cell.get('slope_deg', 'N/A')}")
    m3.metric("Aspect (deg)", f"{cell.get('aspect_deg', 'N/A')}")
    m4, m5, m6 = st.columns(3)
    m4.metric("Fuel Load (kg/m2)", f"{cell.get('fuel_load_kg_m2', 'N/A')}")
    m5.metric("Temp (C)", f"{cell.get('temperature_c', 'N/A')}")
    m6.metric("Wind (m/s)", f"{cell.get('wind_speed_m_s', 'N/A')}")
    detail_rows = [
        {"Attribute": "Grid Cell (Row, Col)", "Value": f"({cell.get('row')}, {cell.get('col')})"},
        {"Attribute": "Coordinates (Lat, Lon)", "Value": f"{cell.get('latitude')}, {cell.get('longitude')}"},
        {"Attribute": "Vegetation / Burnable", "Value": f"Type {cell.get('vegetation_type', cell.get('veg_code', 'N/A'))} | Burnable: {cell.get('is_burnable', 'N/A')}"},
        {"Attribute": "Fuel Moisture / Humidity", "Value": f"{cell.get('fuel_moisture', 'N/A')} | {cell.get('humidity_pct', 'N/A')}%"},
        {"Attribute": "Data Provenance", "Value": str(cell.get('data_provenance', 'CACHED'))},
    ]
    st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)
    with st.expander("Advanced Data / Raw JSON", expanded=False):
        st.json(cell)


def run_nexus_app() -> None:
    import streamlit as st

    st.set_page_config(page_title="FIRELINE NEXUS", page_icon="🔥", layout="wide", initial_sidebar_state="expanded")

    # Left Navigation Rail
    st.sidebar.markdown("### FIRELINE NEXUS")
    st.sidebar.caption("NEXT-GEN WILDFIRE INTELLIGENCE OS")

    group_names = list(NEXUS_NAVIGATION_GROUPS.keys())
    selected_group = st.sidebar.selectbox("Navigation Group", group_names, index=0, key="nexus_nav_group")
    pages = NEXUS_NAVIGATION_GROUPS[selected_group]
    page_labels = [p["label"] for p in pages]
    selected_label = st.sidebar.radio("Destination", page_labels, index=0, key="nexus_nav_page")
    active_page = next(p for p in pages if p["label"] == selected_label)

    # Legacy Module 24 Dashboard handoff
    if active_page["id"] == "legacy_dashboard":
        from integrated_dashboard import main as legacy_main

        legacy_main()
        return

    st.markdown(build_nexus_css(), unsafe_allow_html=True)
    render_liquid_glass_runtime(st)
    apply_fire_glass(st)

    # Sidebar Operator Session (M23 SecurityManager integration; never exposes secrets)
    sec_mgr = get_security_manager()
    with st.sidebar.expander("Operator Session (RBAC)", expanded=False):
        auth_sess = st.session_state.get("nexus_auth_session")
        if auth_sess:
            st.caption(f"Signed in: **{auth_sess['username']}** ({auth_sess['role']})")
            if st.button("Sign Out", key="nx_logout_btn"):
                sec_mgr.logout(auth_sess.get("access_token", ""))
                st.session_state.pop("nexus_auth_session", None)
                if callable(getattr(st, "toast", None)):
                    st.toast("Operator session closed.")
        else:
            u_in = st.text_input("Username", value="", key="nx_login_user")
            p_in = st.text_input("Password", value="", type="password", key="nx_login_pass")
            if st.button("Authenticate", key="nx_login_btn"):
                try:
                    sess = sec_mgr.authenticate(u_in, p_in)
                    st.session_state["nexus_auth_session"] = {
                        "username": sess["username"],
                        "role": sess["role"],
                        "access_token": sess["access_token"],
                    }
                    st.success(f"Authenticated as {sess['username']} ({sess['role']}).")
                    if callable(getattr(st, "toast", None)):
                        st.toast(f"Signed in as {sess['role']}")
                except PermissionError as exc:
                    st.error(str(exc))

    region_name = st.sidebar.selectbox("Global Region", list(REGION_BOUNDS.keys()), index=0, key="nexus_region")
    window_label = st.sidebar.selectbox("Time Window", list(OBSERVATION_WINDOWS_DAYS.keys()), index=3, key="nexus_window")

    # Sidebar Notification Centre (connected via FastAPI client -> Module 28)
    api = get_api_client()
    api_transport = api.get_transport_mode()
    with st.sidebar.expander("Notification Centre", expanded=False):
        st.caption(f"API Transport: `{api_transport}`")
        al_res = api.get_alerts()
        m28_alerts = (al_res.data or {}).get("alerts", []) if al_res.ok else []
        if not al_res.ok:
            st.error(f"Alert API unavailable: {al_res.error}")
        elif m28_alerts:
            for al in m28_alerts[:5]:
                sev = str(al.get("severity", "UNKNOWN")).upper()
                st_lbl = str(al.get("status", "OPEN")).upper()
                icon = "▲" if sev in ("CRITICAL", "HIGH", "EXTREME") else "●"
                st.caption(f"{icon} **{sev}** · {al.get('title', al.get('alert_id', 'Alert'))} [{st_lbl}]")
        else:
            st.caption("✓ No active alerts in queue (empty state).")

    rows, last_ts = _load_firms_cache(region_name)

    _render_top_command_bar(st, region_name, window_label, last_ts, f"{active_page['label']} [{active_page['modules']}]", api_transport=api_transport)

    pid = active_page["id"]
    cc = get_module24_command_center()
    er_mgr = get_emergency_response_manager()

    if pid in {"mission_control", "live_map"}:
        ov_res = api.get_command_overview()
        if not ov_res.ok:
            st.error(f"Command Overview API error: {ov_res.error}")
            ov = cc.get_operational_overview()
        else:
            ov = ov_res.data
        op = ov["operational_overview"]
        g1, g2 = st.columns(2)
        with g1:
            liquid_glass_card(
                st,
                title=f"Wildfire Intelligence — {region_name}",
                eyebrow="INTELLIGENCE · LIVE / CACHED",
                body_html=(
                    f"Active Incidents: <strong>{op['active_incidents']}</strong> · "
                    f"Cached FIRMS: <strong>{op['cached_satellite_detections']}</strong> · "
                    f"Last Sync (UTC): <code>{last_ts}</code>"
                ),
                variant="fire",
            )
        with g2:
            liquid_glass_card(
                st,
                title="Prediction & Containment Readiness",
                eyebrow="PREDICTION · RESPONSE",
                body_html=(
                    f"High-Risk Grid Cells: <strong>{op['high_risk_grid_cells']}</strong> · "
                    f"Sim Vehicles Avail: <strong>{op['available_simulated_vehicles']}</strong> · "
                    f"Health: <strong>{ov['system_health']['application_status']}</strong>"
                ),
                variant="prediction",
            )
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Active Incidents", op["active_incidents"])
        k2.metric("Cached FIRMS", op["cached_satellite_detections"])
        k3.metric("High-Risk Cells", op["high_risk_grid_cells"])
        k4.metric("Sim Vehicles Avail", op["available_simulated_vehicles"])
        k5.metric("App Health", ov["system_health"]["application_status"])

        bounds = REGION_BOUNDS.get(region_name, NILGIRIS_BOUNDS)
        center = ((bounds["west"] + bounds["east"]) / 2.0, (bounds["south"] + bounds["north"]) / 2.0)
        zoom = 1.5 if region_name == "Global Earth" else (9.0 if region_name == "Nilgiris" else 4.2)
        state_lbl = "CACHED_DATA_AVAILABLE" if rows else "NO_ACTIVE_DETECTIONS"
        diag = None if rows else f"State {state_lbl} — 0 cached detections for {region_name}. Empty cache does not prove zero fire."

        al_res_mc = api.get_alerts()
        m28_alerts = (al_res_mc.data or {}).get("alerts", []) if al_res_mc.ok else []
        weather_layer = get_module18_twin().get_weather_layer()
        has_weather = isinstance(weather_layer, dict) and weather_layer.get("mean_temperature_c") is not None

        if m28_alerts or has_weather:
            map_col, right_col = st.columns([2.6, 1.0])
            with map_col:
                render_maplibre_fire_map(
                    rows,
                    height=560,
                    diagnostic=diag,
                    center=center,
                    zoom=zoom,
                    bounds=bounds,
                    state_label=state_lbl,
                    theme="light",
                    region_name=region_name,
                    window_label=window_label,
                    active_sources=list(SUPPORTED_LIVE_SOURCES.keys()),
                    last_refresh_utc=last_ts,
                )
            with right_col:
                if m28_alerts:
                    alert_lines = "<br>".join(
                        f"▲ <strong>{str(a.get('severity', 'UNKNOWN')).upper()}</strong> · {a.get('title', a.get('alert_id', 'Alert'))}"
                        for a in m28_alerts[:4]
                    )
                    liquid_glass_card(
                        st,
                        title=f"Live Alerts ({len(m28_alerts)})",
                        eyebrow="EARLY WARNING · M28",
                        body_html=alert_lines,
                        variant="danger",
                    )
                else:
                    liquid_glass_card(
                        st,
                        title="Live Alerts (0)",
                        eyebrow="EARLY WARNING · M28",
                        body_html="✓ No active alerts in queue.",
                        variant="default",
                    )
                if has_weather:
                    w_temp = round(float(weather_layer["mean_temperature_c"]), 1)
                    w_hum = round(float(weather_layer["mean_humidity_pct"]), 1)
                    w_wind = round(float(weather_layer["mean_wind_speed_m_s"]), 1)
                    w_prov = str(weather_layer.get("provenance", "CACHED"))
                    liquid_glass_card(
                        st,
                        title="Environmental Conditions",
                        eyebrow=f"WEATHER · {w_prov}",
                        body_html=(
                            f"Temp: <strong>{w_temp} °C</strong><br>"
                            f"Humidity: <strong>{w_hum}%</strong><br>"
                            f"Wind Speed: <strong>{w_wind} m/s</strong>"
                        ),
                        variant="prediction",
                    )
        else:
            render_maplibre_fire_map(
                rows,
                height=560,
                diagnostic=diag,
                center=center,
                zoom=zoom,
                bounds=bounds,
                state_label=state_lbl,
                theme="light",
                region_name=region_name,
                window_label=window_label,
                active_sources=list(SUPPORTED_LIVE_SOURCES.keys()),
                last_refresh_utc=last_ts,
            )
        if st.button("Run 10-Step Nilgiris Hackathon Demo (Simulated)", type="primary", key="nx_mc_hack_demo_btn"):
            st.session_state["nx_mc_hack_demo"] = get_module40_engine().run_end_to_end_workflow(is_synthetic=True)
        if "nx_mc_hack_demo" in st.session_state:
            hd = st.session_state["nx_mc_hack_demo"]
            st.info(f"Demonstration Run {hd['run_id']} | Incident {hd['incident_id']} | Provenance: {hd['data_provenance']} | Human Supervision Enforced")
            st.dataframe(pd.DataFrame(hd["stages"]), width="stretch", hide_index=True)
        c_left, c_right = st.columns(2)
        c_left.subheader("Source Transparency")
        with c_left:
            _render_source_transparency_table(st, ov["source_status_labels"], last_ts)
        c_right.subheader("Nilgiris 64×64×100m Cell Inspector")
        ir = c_right.number_input("Row (0-63)", 0, 63, 30, key="nx_mc_r")
        ic = c_right.number_input("Col (0-63)", 0, 63, 30, key="nx_mc_c")
        with c_right:
            _render_cell_inspector(st, cc.inspect_grid_cell(int(ir), int(ic))["cell"])

    elif pid == "global_overview":
        g26 = get_module26_global()
        st.subheader("FIRELINE GLOBAL — 3D Earth Intelligence & Multi-Region Monitor")
        globe_data = g26.get_earth_globe_data()
        areas = globe_data["saved_monitoring_areas"]
        fig_globe = go.Figure()
        fig_globe.add_trace(
            go.Scattergeo(
                lon=[a["longitude"] for a in areas],
                lat=[a["latitude"] for a in areas],
                text=[a["name"] for a in areas],
                mode="markers+text",
                textposition="top center",
                marker=dict(size=10, color="#00E5FF"),
                name="Monitoring Zones",
            )
        )
        if globe_data["hotspot_sample"]:
            hs = globe_data["hotspot_sample"]
            fig_globe.add_trace(
                go.Scattergeo(
                    lon=[h["longitude"] for h in hs],
                    lat=[h["latitude"] for h in hs],
                    mode="markers",
                    marker=dict(size=5, color="#FB923C"),
                    name="Cached FIRMS Detections",
                )
            )
        fig_globe.update_geos(
            projection_type="orthographic",
            showland=True,
            landcolor="#131B29",
            showocean=True,
            oceancolor="#06090F",
            showcountries=True,
            countrycolor="#2F81F7",
            bgcolor="#06090F",
        )
        fig_globe.update_layout(title="3D Earth Wildfire Monitoring Globe", height=460, paper_bgcolor="#06090F", font=dict(color="#F1F5F9"))
        st.plotly_chart(fig_globe, width="stretch")

        st.subheader("Multi-Region Comparison & 64×64×100m Compatibility")
        reg_names = list(ALL_GLOBAL_REGIONS.keys())
        rc1, rc2 = st.columns(2)
        reg_a = rc1.selectbox("Region A", reg_names, index=reg_names.index("Nilgiris") if "Nilgiris" in reg_names else 0, key="nx_m26_a")
        reg_b = rc2.selectbox("Region B", reg_names, index=reg_names.index("California") if "California" in reg_names else 1, key="nx_m26_b")
        if st.button("Compare Regions & Run Compatible Demo", type="primary", key="nx_m26_cmp_btn"):
            st.session_state["nx_m26_demo"] = g26.run_global_e2e_demo(region_a=reg_a, region_b=reg_b)
        if "nx_m26_demo" in st.session_state:
            demo = st.session_state["nx_m26_demo"]
            st.dataframe(pd.DataFrame(demo["comparison"]["regions"])[["region_name", "scale", "cached_observations", "clustered_incidents", "cataloged_water_sources", "grid_64x64_100m_compatible", "resolution_note"]], width="stretch", hide_index=True)
            if demo["compatible_local_simulation"]:
                _render_structured_panel(st, "Operational Output", demo["compatible_local_simulation"])

    elif pid == "early_warning":
        ew = get_module28_engine()
        st.subheader("FIRELINE Early Warning & Alert Intelligence (Module 28)")
        ec1, ec2 = st.columns(2)
        if ec1.button("Evaluate Threat & Generate Candidate (Nilgiris)", type="primary", key="nx_m28_gen_btn"):
            res = ew.evaluate_and_generate_alert(latitude=11.412, longitude=76.698, risk_score=0.72, detection_confidence=0.81, corroborated_sources=2, is_synthetic=True)
            st.session_state["nx_m28_last"] = res
        if ec2.button("Run Nilgiris E2E Warning Demo", key="nx_m28_demo_btn"):
            st.session_state["nx_m28_demo"] = ew.run_nilgiris_warning_demo()

        an = ew.get_alert_analytics()
        ak1, ak2, ak3 = st.columns(3)
        ak1.metric("Total Alerts", an["total_alerts"])
        ak2.metric("Active / Escalated", an["by_status"]["ACTIVE"] + an["by_status"]["ESCALATED"])
        ak3.metric("Notifications Logged", an["total_notifications"])

        alerts = ew.list_alerts()
        if alerts:
            st.dataframe(pd.DataFrame(alerts)[["alert_id", "zone_name", "warning_level", "status", "risk_score", "detection_confidence", "is_confirmed_wildfire", "data_provenance"]], width="stretch", hide_index=True)
            sel_aid = st.selectbox("Select Alert for Operator Action", [a["alert_id"] for a in alerts], key="nx_m28_sel")
            op_c1, op_c2, op_c3 = st.columns(3)
            if op_c1.button("Acknowledge Alert", key="nx_m28_ack"):
                ew.transition_alert(sel_aid, action="acknowledge", operator_id="nexus_operator")
            if op_c2.button("Escalate Alert", key="nx_m28_esc"):
                try:
                    ew.transition_alert(sel_aid, action="escalate", operator_id="nexus_operator", reason="Operator review")
                except ValueError as exc:
                    st.warning(str(exc))
            if op_c3.button("Resolve Alert", key="nx_m28_res"):
                ew.transition_alert(sel_aid, action="resolve", operator_id="nexus_operator", reason="Resolved")

        if "nx_m28_demo" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m28_demo"])

    elif pid == "evacuation_safety":
        ev29 = get_module29_engine()
        st.subheader("FIRELINE Evacuation & Community Safety Intelligence (Module 29)")
        ov29 = ev29.get_overview_and_analytics()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Evacuation Zones", ov29["zones_count"])
        m2.metric("Registered Shelters", ov29["shelters_count"])
        m3.metric("Evacuation Plans", ov29["plans_count"])
        m4.metric("Scenarios Run", ov29["scenarios_count"])

        if st.button("Run Nilgiris E2E Evacuation Demo", type="primary", key="nx_m29_demo_btn"):
            st.session_state["nx_m29_demo"] = ev29.run_nilgiris_evacuation_demo()

        st.subheader("Shelter Registry (Unverified Capacities Remain Unknown)")
        st.dataframe(pd.DataFrame(ev29.list_shelters())[["shelter_id", "name", "shelter_type", "operating_status", "verified_capacity", "data_provenance"]], width="stretch", hide_index=True)

        if ev29.list_zones():
            st.subheader("Evacuation Zones")
            st.dataframe(pd.DataFrame(ev29.list_zones())[["zone_id", "name", "status", "is_government_order", "created_at_utc"]], width="stretch", hide_index=True)

        if "nx_m29_demo" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m29_demo"])

    elif pid == "resource_deployment":
        m30 = get_module30_engine()
        st.subheader("FIRELINE Resource Deployment & Emergency Response (Module 30)")
        an30 = m30.get_analytics()
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Total Resources", an30["total_resources"])
        r2.metric("Available", an30["available_resources"])
        r3.metric("Known Capacity", an30["known_capacity_resources"])
        r4.metric("Unknown Capacity", an30["unknown_capacity_resources"])

        if st.button("Run Nilgiris E2E Resource Deployment Demo", type="primary", key="nx_m30_demo_btn"):
            st.session_state["nx_m30_demo"] = m30.run_nilgiris_resource_demo()

        cat_f = st.selectbox("Filter Category", ["All", "fire_vehicle", "water_source", "equipment"], key="nx_m30_cat")
        res_rows = m30.search_resources(category=None if cat_f == "All" else cat_f)
        st.dataframe(pd.DataFrame(res_rows)[["resource_id", "name", "category", "status", "location_provenance", "water_capacity_known", "capacity", "data_provenance"]], width="stretch", hide_index=True)

        if "nx_m30_demo" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m30_demo"])

    elif pid == "command_control":
        c2 = get_module31_engine()
        st.subheader("FIRELINE Command & Control Intelligence (Module 31)")
        ov31 = c2.get_command_overview()
        c1, c2c, c3, c4, c5 = st.columns(5)
        c1.metric("Suspected Incidents", ov31["suspected_or_detected_incidents"])
        c2c.metric("Confirmed Incidents", ov31["human_confirmed_incidents"])
        c3.metric("Active Alerts", ov31["active_alerts"])
        c4.metric("Pending Decisions", ov31["pending_decisions"])
        c5.metric("Timeline Events", ov31["timeline_events"])

        if st.button("Run Nilgiris E2E Command & Control Demo", type="primary", key="nx_m31_demo_btn"):
            st.session_state["nx_m31_demo"] = c2.run_nilgiris_command_demo()

        if c2.list_incidents():
            st.subheader("Command Incidents")
            st.dataframe(pd.DataFrame(c2.list_incidents())[["incident_id", "title", "status", "is_confirmed", "assigned_commander", "data_provenance"]], width="stretch", hide_index=True)
        if c2.list_decisions():
            st.subheader("Operational Decision Registry")
            st.dataframe(pd.DataFrame(c2.list_decisions())[["decision_id", "incident_id", "category", "status", "author", "approver"]], width="stretch", hide_index=True)
        if c2.get_timeline():
            st.subheader("Unified Event Timeline")
            st.dataframe(pd.DataFrame(c2.get_timeline()), width="stretch", hide_index=True)
        if "nx_m31_demo" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m31_demo"]["analytics"])

        st.divider()
        st.subheader("Adaptive Response Operations & Strategy Comparison")
        ad_cmp_csv = PROJECT_ROOT / "reports" / "adaptive_strategy_comparison.csv"
        ad_hist_csv = PROJECT_ROOT / "reports" / "resource_reassignment_history.csv"
        if st.button("Run Multi-Event Adaptive Stress Suite", key="nx_m31_adaptive_btn"):
            from mission01.scenario_evaluator import evaluate_adaptive_stress_suite

            st.session_state["nx_m31_adaptive"] = evaluate_adaptive_stress_suite()
        if "nx_m31_adaptive" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["nx_m31_adaptive"]["summary"]), width="stretch", hide_index=True)
        elif ad_cmp_csv.is_file():
            df_ad = pd.read_csv(ad_cmp_csv)
            st.dataframe(df_ad, width="stretch", hide_index=True)
            fig_ad = go.Figure(go.Bar(x=df_ad["scenario_name"] + " | " + df_ad["strategy"], y=df_ad["mean_burned_area_ha"], name="Burned Area (ha)"))
            fig_ad.update_layout(title="BASELINE vs OPTIMIZED vs ADAPTIVE Burned Area (ha)", height=300)
            apply_plotly_theme(fig_ad, "dark")
            st.plotly_chart(fig_ad, width="stretch")
        if ad_hist_csv.is_file():
            st.markdown("**Event-Driven Reassessment & Reassignment Audit**")
            st.dataframe(pd.read_csv(ad_hist_csv), width="stretch", hide_index=True)

        st.divider()
        st.subheader("Operational Realism & Strategy Sensitivity (2-Min Resolution)")
        oc1, oc2, oc3 = st.columns(3)
        d_scale = oc1.slider("Dispatch Delay Scale (Assumed)", 0.0, 2.0, 1.0, 0.5, key="nx_op_dscale")
        s_scale = oc2.slider("Setup Delay Scale (Assumed)", 0.0, 2.0, 1.0, 0.5, key="nx_op_sscale")
        m_units = oc3.slider("Fleet Size (Units)", 2, 5, 5, 1, key="nx_op_units")
        if st.button("Run Operational Realism Comparison", type="primary", key="nx_op_run_btn"):
            from mission01.scenario_evaluator import evaluate_operational_realism_suite

            st.session_state["nx_op_res"] = evaluate_operational_realism_suite(
                dispatch_scale=float(d_scale), setup_scale=float(s_scale), max_units=int(m_units)
            )
        if "nx_op_res" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["nx_op_res"]["summary"]), width="stretch", hide_index=True)
            st.dataframe(pd.DataFrame(st.session_state["nx_op_res"]["event_timeline"]), width="stretch", hide_index=True)
        else:
            op_val_csv = PROJECT_ROOT / "reports" / "ADAPTIVE_STRATEGY_VALIDATION.csv"
            if op_val_csv.is_file():
                st.dataframe(pd.read_csv(op_val_csv), width="stretch", hide_index=True)
            op_sens_csv = PROJECT_ROOT / "reports" / "OPERATIONAL_SENSITIVITY_RESULTS.csv"
            if op_sens_csv.is_file():
                st.markdown("**Sensitivity Matrix (Fleet Size, Dispatch Delay & Wind-Shift Timing)**")
                st.dataframe(pd.read_csv(op_sens_csv), width="stretch", hide_index=True)

        rob_csv = PROJECT_ROOT / "reports" / "STRATEGY_ROBUSTNESS_RESULTS.csv"
        ws_csv = PROJECT_ROOT / "reports" / "WIND_SHIFT_COMMITMENT_VALIDATION.csv"
        if rob_csv.is_file():
            st.markdown("**5-Seed Statistical Robustness & Road Tortuosity (1.35x Ground)**")
            st.dataframe(pd.read_csv(rob_csv), width="stretch", hide_index=True)
        if ws_csv.is_file():
            st.markdown("**Wind-Shift Commitment Validation**")
            st.dataframe(pd.read_csv(ws_csv), width="stretch", hide_index=True)

    elif pid == "field_intelligence":
        f32 = get_module32_engine()
        st.subheader("FIRELINE Real-Time Field Intelligence & Situational Awareness (Module 32)")
        sa = f32.get_situational_awareness()
        sc = sa["summary_counts"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Field Observations", sc["total_field_observations"])
        k2.metric("Verified Reports", sc["verified_field_observations"])
        k3.metric("Pending Review", sc["pending_verification"])
        k4.metric("Evidence Files", sc["evidence_files"])
        k5.metric("Tracked Teams", sc["field_teams_tracked"])
        st.caption(f"Last Synchronization (UTC): {sa['last_sync_utc']} | Note: Reporting activity is tracked separately from verified wildfire incidents.")

        if st.button("Run Nilgiris E2E Field Intelligence Demo", type="primary", key="nx_m32_demo_btn"):
            st.session_state["nx_m32_demo"] = f32.run_nilgiris_field_demo()

        tab_sa, tab_rep, tab_ver, tab_ops = st.tabs([
            "Command Center & Geospatial SA",
            "Field Reporting & Evidence",
            "Verification & Satellite Correlation",
            "Field Teams, Event Feed & Analytics",
        ])

        with tab_sa:
            st.markdown("**Multi-Source Situational Awareness & Freshness**")
            st.dataframe(pd.DataFrame(sa["sources"]), width="stretch", hide_index=True)
            obs_rows = f32.list_observations(role="Incident Commander")
            if obs_rows:
                df_obs = pd.DataFrame(obs_rows)
                st.dataframe(df_obs[["observation_id", "category", "status", "latitude", "longitude", "observed_at_utc", "data_provenance"]], width="stretch", hide_index=True)
                geo_obs = df_obs.dropna(subset=["latitude", "longitude"])
                if not geo_obs.empty:
                    st.map(geo_obs[["latitude", "longitude"]])
            else:
                st.info("No field observations recorded yet. Submit one in 'Field Reporting & Evidence' or run the Nilgiris Demo.")

        with tab_rep:
            with st.form("nx_m32_report_form"):
                c_cat = st.selectbox("Category", [c.value for c in ObservationCategory], key="nx_m32_cat")
                c_desc = st.text_area("Observation Description", value="", key="nx_m32_desc")
                fc1, fc2, fc3 = st.columns(3)
                c_lat = fc1.number_input("Latitude", value=11.410, format="%.5f", key="nx_m32_lat")
                c_lon = fc2.number_input("Longitude", value=76.696, format="%.5f", key="nx_m32_lon")
                c_draft = fc3.checkbox("Save as Draft", value=False, key="nx_m32_draft")
                c_file = st.file_uploader("Optional Photographic Evidence (PNG/JPG/WEBP)", type=["png", "jpg", "jpeg", "webp"], key="nx_m32_file")
                submitted = st.form_submit_button("Submit Field Observation")
                if submitted:
                    try:
                        new_obs = f32.create_observation(
                            category=c_cat,
                            description=c_desc,
                            latitude=float(c_lat),
                            longitude=float(c_lon),
                            as_draft=bool(c_draft),
                            reporting_source="NEXUS Field Workspace",
                            reporter_id="nexus_field_user",
                        )
                        if c_file is not None:
                            f32.attach_evidence(
                                filename=c_file.name,
                                raw_bytes=c_file.getvalue(),
                                uploaded_by="nexus_field_user",
                                observation_id=new_obs["observation_id"],
                            )
                        st.success(f"Recorded {new_obs['observation_id']} ({new_obs['status']})")
                    except Exception as exc:
                        st.error(str(exc))

            ev_list = f32.list_evidence(role="Incident Commander")
            if ev_list:
                st.markdown("**Evidence Intelligence Center**")
                st.dataframe(pd.DataFrame(ev_list)[["evidence_id", "original_filename", "observation_id", "review_status", "duplicate_of_evidence_id", "uploaded_at_utc"]], width="stretch", hide_index=True)

        with tab_ver:
            obs_all = f32.list_observations(role="Incident Commander")
            if obs_all:
                sel_oid = st.selectbox("Select Observation", [o["observation_id"] for o in obs_all], key="nx_m32_sel_oid")
                vc1, vc2, vc3 = st.columns(3)
                if vc1.button("Verify Observation", key="nx_m32_verify"):
                    _render_structured_panel(st, "Operational Output", f32.review_observation(sel_oid, action="verify", operator_id="nexus_cmd", role="Incident Commander", notes="Verified in NEXUS"))
                if vc2.button("Reject Observation", key="nx_m32_reject"):
                    _render_structured_panel(st, "Operational Output", f32.review_observation(sel_oid, action="reject", operator_id="nexus_cmd", role="Incident Commander", notes="Rejected in NEXUS"))
                if vc3.button("Correlate with Satellite", key="nx_m32_corr"):
                    st.session_state["nx_m32_corr_res"] = f32.correlate_with_satellite(sel_oid)
                if "nx_m32_corr_res" in st.session_state:
                    _render_structured_panel(st, "Operational Output", st.session_state["nx_m32_corr_res"])
            else:
                st.info("No observations available for review or correlation.")

        with tab_ops:
            st.markdown("**Field Team Monitoring**")
            st.dataframe(pd.DataFrame(f32.list_field_teams(role="Incident Commander"))[["team_id", "name", "operational_status", "location_status", "is_stale", "position_timestamp_utc"]], width="stretch", hide_index=True)
            st.markdown("**Live Operational Event Feed**")
            ev_feed = f32.list_events(limit=50)
            if ev_feed["events"]:
                st.dataframe(pd.DataFrame(ev_feed["events"])[["seq", "event_type", "entity_id", "summary", "event_timestamp_utc", "server_received_utc"]], width="stretch", hide_index=True)
            st.markdown("**Field Intelligence Analytics**")
            _render_structured_panel(st, "Operational Output", f32.get_analytics())

        if "nx_m32_demo" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m32_demo"]["satellite_correlation"])

    elif pid == "satellite_intel":
        m19 = get_module19_engine()
        st.subheader("Satellite Provider Availability (M11 / M19)")
        st.dataframe(pd.DataFrame(get_satellite_provider_statuses()), width="stretch", hide_index=True)
        hist = m19.query_history(limit=1000)
        fused = m19.fuse_observations(hist["observations"])
        st.metric("Fused Event Clusters", len(fused["fused_events"]))
        if st.button("Analyze Burned Area (dNBR / Cloud Mask)", type="primary", key="nx_m19_btn"):
            st.session_state["nx_ba"] = analyze_burned_area_and_vegetation_change(**make_demo_spectral_pair())
        if "nx_ba" in st.session_state:
            ba = st.session_state["nx_ba"]
            fig_ba = go.Figure(go.Heatmap(z=ba["dnbr_grid"], colorscale="Inferno"))
            fig_ba.update_layout(title=f"dNBR Burn Severity ({ba['estimated_burned_area_ha']} ha, {ba['data_provenance']})", height=360)
            apply_plotly_theme(fig_ba, "dark")
            st.plotly_chart(fig_ba, width="stretch")

    elif pid == "aerial_sat_center":
        m34 = get_module34_engine()
        st.subheader("Module 34 — Satellite Observation Center & Thermal Anomaly Explorer")
        src_f = st.selectbox("Satellite Source", ["All", "MODIS_NRT", "VIIRS_SNPP_NRT", "VIIRS_NOAA20_NRT", "VIIRS_NOAA21_NRT"], key="nx_m34_src")
        min_frp = st.slider("Min FRP (MW)", 0.0, 100.0, 0.0, 5.0, key="nx_m34_frp")
        anom = m34.list_thermal_anomalies(source=src_f, min_frp=float(min_frp), limit=300)
        st.caption(f"Status: {anom['status']} | Count: {anom['count']} | {anom['disclaimer']}")
        if anom["anomalies"]:
            st.dataframe(pd.DataFrame(anom["anomalies"])[["observation_id", "satellite", "latitude", "longitude", "frp_mw", "candidate_class", "observed_at_utc"]], width="stretch", hide_index=True)
        else:
            st.info("No cached thermal anomalies match the current filter. Empty dataset does not prove zero wildfires.")

    elif pid == "aerial_drone_ai":
        m34 = get_module34_engine()
        st.subheader("Module 34 — Drone Intelligence Center & AI Detection Analysis")
        dc1, dc2 = st.columns(2)
        if dc1.button("Load Simulated Drone Demo Mission", type="primary", key="nx_m34_drone_demo"):
            st.session_state["nx_m34_demo_img"] = m34.load_demo_drone_dataset()
        up_file = dc2.file_uploader("Upload Authorized Drone Imagery", type=["png", "jpg", "jpeg", "webp"], key="nx_m34_uav_up")
        if up_file is not None:
            ing = m34.ingest_drone_imagery(filename=up_file.name, raw_bytes=up_file.getvalue(), is_synthetic=False)
            st.success(f"Ingested {ing['drone_image_id']}")

        imgs = m34.list_drone_imagery()
        if imgs:
            st.dataframe(pd.DataFrame(imgs)[["drone_image_id", "original_filename", "flight_id", "sensor_type", "latitude", "longitude", "data_provenance"]], width="stretch", hide_index=True)
            sel_img = st.selectbox("Select Drone Image for AI Candidate Analysis", [i["drone_image_id"] for i in imgs], key="nx_m34_sel_img")
            if st.button("Run AI Fire Candidate Detection", key="nx_m34_ai_btn"):
                st.session_state["nx_m34_det"] = m34.run_ai_detection(sel_img)
            if "nx_m34_det" in st.session_state:
                _render_structured_panel(st, "Operational Output", st.session_state["nx_m34_det"])
        else:
            st.info("No drone imagery ingested yet. Load the simulated demo or upload an image.")

    elif pid == "aerial_change_perim":
        m34 = get_module34_engine()
        st.subheader("Module 34 — Historical Imagery Change Detection & Fire Perimeter Extraction")
        if st.button("Run Burn-Scar & Vegetation Change Detection", key="nx_m34_chg_btn"):
            st.session_state["nx_m34_chg"] = m34.run_change_detection()
        if "nx_m34_chg" in st.session_state:
            chg = st.session_state["nx_m34_chg"]
            st.metric("Estimated Burned Area (ha)", chg["estimated_burned_area_ha"])
        ptype = st.selectbox("Perimeter Type", ["AI_ESTIMATED", "OBSERVED", "MANUALLY_VERIFIED", "SIMULATED"], key="nx_m34_ptype")
        prad = st.slider("Perimeter Radius (km)", 0.3, 5.0, 1.2, 0.1, key="nx_m34_prad")
        if st.button("Extract GeoJSON Fire Perimeter", type="primary", key="nx_m34_per_btn"):
            st.session_state["nx_m34_perim"] = m34.extract_fire_perimeter(perimeter_type=ptype, radius_km=float(prad))
        if "nx_m34_perim" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m34_perim"])

    elif pid == "aerial_fusion_health":
        m34 = get_module34_engine()
        st.subheader("Module 34 — Multi-Source Sensor Fusion & Satellite Data Health")
        st.dataframe(pd.DataFrame(m34.get_provider_health()), width="stretch", hide_index=True)
        if st.button("Run Multi-Source Sensor Fusion", type="primary", key="nx_m34_fus_btn"):
            st.session_state["nx_m34_fus"] = m34.run_multi_source_fusion()
        if "nx_m34_fus" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m34_fus"])

    elif pid in {"env_terrain", "digital_twin_3d"}:
        twin = get_module18_twin()
        c1, c2, c3 = st.columns(3)
        exag = c1.slider("Terrain Exaggeration", 1.0, 5.0, 2.0, 0.5, key="nx_exag")
        stride = c2.selectbox("LOD Stride", [1, 2, 4], index=1, key="nx_stride")
        step_t = c3.slider("Member 2 Fire Step (10-min)", 0, 6, 3, key="nx_m18_step")
        terr = twin.get_terrain(stride=int(stride), exaggeration=float(exag))
        sim = twin.simulate_fire_timeline(steps=6, exaggeration=float(exag))
        frame = sim["frames"][int(step_t)]
        fig_3d = go.Figure(go.Surface(x=terr["lon_grid"], y=terr["lat_grid"], z=terr["z_exaggerated"], surfacecolor=terr["elevation_m"], colorscale="Earth"))
        if frame["burning_points_3d"]:
            pts = frame["burning_points_3d"]
            fig_3d.add_trace(go.Scatter3d(x=[p["longitude"] for p in pts], y=[p["latitude"] for p in pts], z=[p["z_m"] for p in pts], mode="markers", marker=dict(size=4, color="#EF4444"), name="Fire Front"))
        fig_3d.update_layout(title=f"3D Digital Twin — Step {step_t} ({frame['burned_area_ha']} ha)", height=520)
        apply_plotly_theme(fig_3d, "dark")
        st.plotly_chart(fig_3d, width="stretch")

    elif pid == "twin_3d_explorer":
        m33 = get_module33_engine()
        st.subheader("Module 33 — 3D Terrain Explorer & Wildfire Digital Twin")
        tc1, tc2, tc3 = st.columns(3)
        exag33 = tc1.slider("Terrain Exaggeration", 1.0, 5.0, 2.0, 0.5, key="nx_m33_exag")
        stride33 = tc2.selectbox("LOD Stride", [1, 2, 4], index=1, key="nx_m33_stride")
        step33 = tc3.slider("Playback Step (10-min)", 0, 6, 3, key="nx_m33_step")
        state33 = m33.get_digital_twin_state(steps=6, stride=int(stride33), exaggeration=float(exag33))
        ts33 = state33["terrain_summary"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Min Elev (m)", ts33["min_elevation_m"])
        k2.metric("Max Elev (m)", ts33["max_elevation_m"])
        k3.metric("Mean Slope (deg)", ts33["mean_slope_deg"])
        k4.metric("Exposed Assets", state33["infrastructure_exposure"]["exposed_count"])

        terr33 = m33.m18.get_terrain(stride=int(stride33), exaggeration=float(exag33))
        frame33 = state33["simulated_fire"]["frames"][int(step33)]
        fig33 = go.Figure(go.Surface(x=terr33["lon_grid"], y=terr33["lat_grid"], z=terr33["z_exaggerated"], surfacecolor=terr33["elevation_m"], colorscale="Earth"))
        if frame33["burning_points_3d"]:
            pts = frame33["burning_points_3d"]
            fig33.add_trace(go.Scatter3d(x=[p["longitude"] for p in pts], y=[p["latitude"] for p in pts], z=[p["z_m"] for p in pts], mode="markers", marker=dict(size=4, color="#EF4444"), name="Simulated Fire Front"))
        fig33.update_layout(title=f"Wildfire Digital Twin — Step {step33} ({frame33['burned_area_ha']} ha) [{state33['simulated_fire']['provenance']}]", height=500)
        apply_plotly_theme(fig33, "dark")
        st.plotly_chart(fig33, width="stretch")
        st.caption(state33["simulated_fire"]["notice"])

    elif pid == "twin_geo_intel":
        m33 = get_module33_engine()
        st.subheader("Module 33 — Geospatial Intelligence, Vegetation & Fuel Map")
        layer_choice = st.selectbox("Select Geospatial Layer", ["Elevation (m)", "Slope (deg)", "Hillshade", "Fuel Load (kg/m2)", "Fuel Continuity Index", "Spatial Fuel Risk"], key="nx_m33_layer")
        terr_ov = m33.get_terrain_overview(stride=2, exaggeration=1.0)
        veg_ov = m33.get_vegetation_and_fuel(stride=2)
        layer_map = {
            "Elevation (m)": (terr_ov["elevation_m"], "Earth"),
            "Slope (deg)": (terr_ov["slope_deg"], "YlOrRd"),
            "Hillshade": (terr_ov["hillshade"], "Greys"),
            "Fuel Load (kg/m2)": (veg_ov["fuel_load_kg_m2"], "YlGn"),
            "Fuel Continuity Index": (veg_ov["fuel_continuity_index"], "Viridis"),
            "Spatial Fuel Risk": (veg_ov["spatial_fuel_risk"], "Inferno"),
        }
        z_mat, cscale = layer_map[layer_choice]
        fig_l = go.Figure(go.Heatmap(z=z_mat, colorscale=cscale))
        fig_l.update_layout(title=f"{layer_choice} ({terr_ov['crs']}, {terr_ov['resolution_m']}m)", height=420)
        apply_plotly_theme(fig_l, "dark")
        st.plotly_chart(fig_l, width="stretch")
        st.caption(veg_ov["assumptions_note"])

    elif pid == "twin_infra_exposure":
        m33 = get_module33_engine()
        st.subheader("Module 33 — Infrastructure Exposure & Terrain Risk Analysis")
        ic1, ic2, ic3 = st.columns(3)
        ilat = ic1.number_input("Reference Latitude", value=11.410, format="%.4f", key="nx_m33_ilat")
        ilon = ic2.number_input("Reference Longitude", value=76.696, format="%.4f", key="nx_m33_ilon")
        irad = ic3.slider("Exposure Radius (km)", 1.0, 20.0, 5.0, 0.5, key="nx_m33_irad")
        exp33 = m33.get_infrastructure_exposure(fire_lat=float(ilat), fire_lon=float(ilon), radius_km=float(irad))
        st.metric("Exposed Assets Within Radius", f"{exp33['exposed_count']} / {exp33['total_assets']}")
        st.dataframe(pd.DataFrame(exp33["assets"]), width="stretch", hide_index=True)
        st.info(exp33["unavailable_layers"]["note"])

        risk33 = m33.compute_spatial_risk_grid(stride=2)
        fig_rk = go.Figure(go.Heatmap(z=risk33["risk_grid"], colorscale="YlOrRd", zmin=0.0, zmax=1.0))
        fig_rk.update_layout(title=f"Combined Terrain + Fuel Spatial Risk (Mean: {risk33['mean_risk']}, Max: {risk33['max_risk']})", height=360)
        apply_plotly_theme(fig_rk, "dark")
        st.plotly_chart(fig_rk, width="stretch")

    elif pid == "twin_profile_history":
        m33 = get_module33_engine()
        st.subheader("Module 33 — Elevation Profile Explorer & GeoJSON Export")
        pc1, pc2, pc3, pc4 = st.columns(4)
        sr = pc1.number_input("Start Row", 0, 63, 10, key="nx_m33_sr")
        sc = pc2.number_input("Start Col", 0, 63, 10, key="nx_m33_sc")
        er = pc3.number_input("End Row", 0, 63, 54, key="nx_m33_er")
        ec = pc4.number_input("End Col", 0, 63, 54, key="nx_m33_ec")
        prof = m33.generate_elevation_profile(start_row=int(sr), start_col=int(sc), end_row=int(er), end_col=int(ec), samples=25)
        df_p = pd.DataFrame(prof["profile"])
        fig_p = go.Figure(go.Scatter(x=df_p["distance_km"], y=df_p["elevation_m"], mode="lines+markers", name="Elevation (m)"))
        fig_p.update_layout(title=f"Elevation Transect ({prof['total_distance_km']} km, Gain {prof['elevation_gain_m']} m)", xaxis_title="Distance (km)", yaxis_title="Elevation (m)", height=360)
        apply_plotly_theme(fig_p, "dark")
        st.plotly_chart(fig_p, width="stretch")
        if st.button("Export Digital Twin GeoJSON", key="nx_m33_export_btn"):
            gj = m33.export_geojson(steps=4)
            _render_structured_panel(st, "Operational Output", {"type": gj["type"], "feature_count": len(gj["features"]), "sample": gj["features"][:3]})

    elif pid == "risk_forecast":
        m27 = get_module27_engine()
        rc1, rc2, rc3 = st.columns(3)
        hor = rc1.select_slider("Forecast Horizon", list(SUPPORTED_HORIZONS), value="24h", key="nx_hor")
        preset = rc2.selectbox("Scenario Preset", list(SCENARIO_PRESETS.keys()), index=0, key="nx_m27_preset")
        ckpt = rc3.slider("BLACKOUT Checkpoint (30m/60m)", 0, 12, 6, key="nx_m27_ckpt")

        pred = m27.run_unified_prediction(horizon=str(hor), scenario_preset=str(preset), checkpoint_step=int(ckpt))
        pk1, pk2, pk3, pk4 = st.columns(4)
        pk1.metric("Mean Risk Prob", f"{pred['mean_risk_probability']:.3f}")
        pk2.metric("Max Risk Prob", f"{pred['max_risk_probability']:.3f}")
        pk3.metric("Mean Uncertainty", f"{pred['mean_uncertainty']:.3f}")
        pk4.metric("Provenance", pred["data_provenance"])

        g1, g2 = st.columns(2)
        fig_r = go.Figure(go.Heatmap(z=pred["probability_grid"], colorscale="YlOrRd", zmin=0.0, zmax=1.0))
        fig_r.update_layout(title=f"Predictive Risk / Spread ({hor}, {preset})", height=360)
        apply_plotly_theme(fig_r, "dark")
        g1.plotly_chart(fig_r, width="stretch")

        fig_u = go.Figure(go.Heatmap(z=pred["uncertainty_grid"], colorscale="Viridis", zmin=0.0, zmax=1.0))
        fig_u.update_layout(title=f"Prediction Uncertainty ({hor})", height=360)
        apply_plotly_theme(fig_u, "dark")
        g2.plotly_chart(fig_u, width="stretch")

        if st.button("Compare All Prediction Scenarios", type="primary", key="nx_m27_cmp_btn"):
            st.session_state["nx_m27_cmp"] = m27.compare_prediction_scenarios(horizon=str(hor))
        if "nx_m27_cmp" in st.session_state:
            df_sc = pd.DataFrame(st.session_state["nx_m27_cmp"]["scenarios"])
            st.dataframe(df_sc, width="stretch", hide_index=True)

        st.subheader("High-Risk Zones & Prediction History")
        st.dataframe(pd.DataFrame(pred["high_risk_zones"]), width="stretch", hide_index=True)

    elif pid == "sim_lab":
        lab = get_module21_lab()
        sc1, sc2, sc3 = st.columns(3)
        wind_v = sc1.slider("Wind (m/s)", 0.5, 18.0, 5.5, 0.5, key="nx_m21_w")
        temp_v = sc2.slider("Temp (C)", 18.0, 44.0, 31.0, 0.5, key="nx_m21_t")
        seed_v = sc3.number_input("Seed", 1, 99999, 42, key="nx_m21_s")
        if st.button("Run Pareto Strategy Comparison", type="primary", key="nx_m21_btn"):
            st.session_state["nx_par"] = lab.compare_strategies_pareto(seed=int(seed_v))
        if st.button("Run Monte Carlo (6 Trials)", key="nx_m21_mc"):
            st.session_state["nx_mc"] = lab.run_monte_carlo(n_runs=6, base_seed=int(seed_v), base_wind_m_s=wind_v, base_temp_c=temp_v)
        if "nx_par" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["nx_par"]["strategies"])[["strategy", "burned_area_ha", "estimated_resource_cost", "estimated_population_exposure", "pareto_optimal"]], width="stretch", hide_index=True)
        if "nx_mc" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_mc"]["burned_area_ha_stats"])

    elif pid == "blackout_lab":
        st.warning(PROVENANCE_LABEL)
        bc1, bc2 = st.columns(2)
        scen = bc1.selectbox("Scenario", list(SCENARIO_SPECS.keys()), key="nx_bo_s")
        step = bc2.slider("Checkpoint T", 0, 12, 6, key="nx_bo_t")
        if st.button("Run BLACKOUT Reconstruction & Forecast", type="primary", key="nx_bo_btn"):
            out = BlackoutIntelligencePipeline().run_checkpoint(scen, int(step))
            ev = BlindEvaluationManager().evaluate_checkpoint(out)
            st.session_state["nx_bo"] = (out, ev)
        if "nx_bo" in st.session_state:
            out, ev = st.session_state["nx_bo"]
            fig_bo = go.Figure(go.Heatmap(z=out["reconstructed_prob_grid"], colorscale="Inferno", zmin=0, zmax=1))
            fig_bo.update_layout(title=f"BLACKOUT Reconstructed Prob ({scen} T={step})", height=360)
            apply_plotly_theme(fig_bo, "dark")
            st.plotly_chart(fig_bo, width="stretch")
            _render_structured_panel(st, "Operational Output", ev)

    elif pid in {"incident_center", "emergency_ops", "population_infra"}:
        if st.button("Register Sample BLACKOUT Incident (Simulated)", key="nx_er_trig"):
            er_mgr.register_detection(latitude=11.410, longitude=76.696, detection_source="RECONSTRUCTED_FIRE_STATE", observation_confidence=0.84, fire_probability=0.86, is_synthetic=True)
        incs = er_mgr.list_incidents()
        if incs:
            inc_id = incs[-1]["incident_id"]
            st.dataframe(pd.DataFrame(incs)[["incident_id", "incident_severity", "verification_status", "is_synthetic"]], width="stretch", hide_index=True)
            if pid == "population_infra":
                prot = get_module20_engine().get_protection_summary(inc_id)
                st.metric("Exposed Population (Est.)", prot["estimated_total_exposed_population"])
                st.dataframe(pd.DataFrame(prot["critical_facilities_at_risk"]), width="stretch", hide_index=True)
            else:
                plan = er_mgr.build_response_plan(inc_id)
                _render_structured_panel(st, "Operational Output", {"selected_vehicle": plan["selected_vehicle"]["agent_id"] if plan["selected_vehicle"] else None, "water_plan": plan["water_plan"], "staging": plan["staging_location"]})
                st.dataframe(pd.DataFrame(get_module15_engine().plan_evacuation_corridors(inc_id)["corridors"]), width="stretch", hide_index=True)
        else:
            st.info("No active incidents registered yet. Click 'Register Sample BLACKOUT Incident (Simulated)' above.")

    elif pid == "validation_xai":
        m22 = get_module22_engine()
        st.dataframe(pd.DataFrame(list_registered_models())[["model_id", "version", "validation_status", "evaluation_dataset"]], width="stretch", hide_index=True)
        if st.button("Run Scientific Validation & XAI", type="primary", key="nx_m22_btn"):
            st.session_state["nx_m22"] = m22.generate_scientific_report(seed=42)
        if "nx_m22" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m22"]["evaluation"])
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m22"]["explainability"])

        st.divider()
        st.subheader("Internal Evaluation & Performance Report (Verified Benchmarks)")
        eval_json = PROJECT_ROOT / "reports" / "evaluation_summary.json"
        weak_csv = PROJECT_ROOT / "reports" / "weakness_priority.csv"
        bench_csv = PROJECT_ROOT / "reports" / "benchmark_metrics.csv"
        if eval_json.is_file():
            import json as _json

            ev_data = _json.loads(eval_json.read_text(encoding="utf-8"))
            st.caption(f"Official Hackathon Report: {ev_data.get('official_hackathon_report_status')} | Generated: {ev_data.get('generated_at_utc')}")
            if bench_csv.is_file():
                st.markdown("**BLACKOUT (CAL01) & Mission 01 Benchmark Metrics**")
                st.dataframe(pd.read_csv(bench_csv), width="stretch", hide_index=True)
            if weak_csv.is_file():
                st.markdown("**Ranked Weaknesses & Recovery Status**")
                st.dataframe(pd.read_csv(weak_csv), width="stretch", hide_index=True)
        else:
            st.info("Internal evaluation artifacts not generated yet.")

        st.divider()
        st.subheader("Predictive Intelligence — Threshold Optimization & Class Imbalance")
        ai_cmp_csv = PROJECT_ROOT / "reports" / "core_ai_model_comparison.csv"
        ai_thr_csv = PROJECT_ROOT / "reports" / "core_ai_threshold_comparison.csv"
        if ai_cmp_csv.is_file():
            df_cmp = pd.read_csv(ai_cmp_csv)
            st.dataframe(df_cmp, width="stretch", hide_index=True)
            if ai_thr_csv.is_file():
                df_thr = pd.read_csv(ai_thr_csv)
                sel_mod = st.selectbox("Inspect Model Threshold Curve", df_thr["model"].unique().tolist(), key="nx_ai_thr_mod")
                sub_thr = df_thr[df_thr["model"] == sel_mod]
                fig_thr = go.Figure()
                fig_thr.add_trace(go.Scatter(x=sub_thr["threshold"], y=sub_thr["val_f1"], mode="lines+markers", name="Val F1"))
                fig_thr.add_trace(go.Scatter(x=sub_thr["threshold"], y=sub_thr["val_precision"], mode="lines", name="Val Precision"))
                fig_thr.add_trace(go.Scatter(x=sub_thr["threshold"], y=sub_thr["val_recall"], mode="lines", name="Val Recall"))
                fig_thr.update_layout(title=f"Validation Threshold Sensitivity — {sel_mod}", xaxis_title="Threshold", yaxis_title="Score", height=320)
                apply_plotly_theme(fig_thr, "dark")
                st.plotly_chart(fig_thr, width="stretch")

        st.subheader("Adaptive Stress Testing — Delayed-Ignition Wind-Shift Comparison")
        m01_cmp_csv = PROJECT_ROOT / "reports" / "mission01_strategy_comparison.csv"
        if m01_cmp_csv.is_file():
            df_m01 = pd.read_csv(m01_cmp_csv)
            st.dataframe(df_m01, width="stretch", hide_index=True)
            fig_m01 = go.Figure(go.Bar(x=df_m01["strategy"], y=df_m01["mean_burned_area_ha"], name="Mean Burned Area (ha)"))
            fig_m01.update_layout(title="Delayed-Ignition Wind-Shift Burned Area (ha)", height=300)
            apply_plotly_theme(fig_m01, "dark")
            st.plotly_chart(fig_m01, width="stretch")

        st.divider()
        st.subheader("Real-World NASA FIRMS & Historical Wildfire Benchmarking")
        rw_acc_csv = PROJECT_ROOT / "reports" / "FIRE_SPREAD_ACCURACY_RESULTS.csv"
        rw_hist_csv = PROJECT_ROOT / "reports" / "HISTORICAL_FIRE_RECONSTRUCTION.csv"
        rw_blind_csv = PROJECT_ROOT / "reports" / "BLIND_EVALUATION_RESULTS.csv"
        if rw_acc_csv.is_file():
            df_rw = pd.read_csv(rw_acc_csv)
            st.dataframe(df_rw, width="stretch", hide_index=True)
            fig_rw = go.Figure()
            fig_rw.add_trace(go.Bar(x=df_rw["cluster_id"], y=df_rw["observed_area_ha"], name="Observed FIRMS Footprint (ha)"))
            fig_rw.add_trace(go.Bar(x=df_rw["cluster_id"], y=df_rw["predicted_area_ha"], name="Simulated Member 2 CA (ha)"))
            fig_rw.update_layout(barmode="group", title="Actual vs. Predicted Burned Area (Real FIRMS Clusters)", height=320)
            apply_plotly_theme(fig_rw, "dark")
            st.plotly_chart(fig_rw, width="stretch")
        if rw_hist_csv.is_file():
            st.markdown("**Documented 2019 Nilgiris / Bandipur-Mudumalai Historical Reconstructions**")
            st.dataframe(pd.read_csv(rw_hist_csv), width="stretch", hide_index=True)
        if rw_blind_csv.is_file():
            st.markdown("**Blind Evaluation Results (Never Tuned Against)**")
            st.dataframe(pd.read_csv(rw_blind_csv), width="stretch", hide_index=True)

    elif pid == "uq_ensemble_lab":
        m35 = get_module35_engine()
        st.subheader("Module 35 — Ensemble Simulation Laboratory & Spatial Uncertainty")
        uc1, uc2, uc3 = st.columns(3)
        n_runs = uc1.slider("Ensemble Members", 2, 12, 6, key="nx_m35_runs")
        seed35 = uc2.number_input("Random Seed", 1, 99999, 42, key="nx_m35_seed")
        steps35 = uc3.slider("Steps (10-min)", 2, 10, 6, key="nx_m35_steps")
        if st.button("Run Reproducible Ensemble UQ", type="primary", key="nx_m35_ens_btn"):
            st.session_state["nx_m35_ens"] = m35.run_ensemble_simulation(n_runs=int(n_runs), base_seed=int(seed35), steps=int(steps35))
        if "nx_m35_ens" in st.session_state:
            ens = st.session_state["nx_m35_ens"]
            bs = ens["burned_area_summary"]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Baseline (ha)", bs["baseline_ha"])
            k2.metric("Mean (ha)", bs["mean_ha"])
            k3.metric("Std Dev (ha)", bs["std_ha"])
            k4.metric("90% Interval (ha)", f"{bs['interval_90_ha'][0]} – {bs['interval_90_ha'][1]}")
            st.caption(ens["scientific_disclaimer"])
            g1, g2 = st.columns(2)
            fig_f = go.Figure(go.Heatmap(z=ens["burn_frequency_grid"], colorscale="YlOrRd", zmin=0, zmax=1))
            fig_f.update_layout(title="Ensemble Burn Frequency (Uncalibrated)", height=340)
            apply_plotly_theme(fig_f, "dark")
            g1.plotly_chart(fig_f, width="stretch")
            fig_v = go.Figure(go.Heatmap(z=ens["spatial_uncertainty_grid"], colorscale="Viridis", zmin=0, zmax=0.25))
            fig_v.update_layout(title="Spatial Uncertainty (Bernoulli Variance)", height=340)
            apply_plotly_theme(fig_v, "dark")
            g2.plotly_chart(fig_v, width="stretch")

    elif pid == "uq_sensitivity_bench":
        m35 = get_module35_engine()
        st.subheader("Module 35 — Sensitivity Analysis, Historical Benchmarks & Explainability")
        if st.button("Run OAT Sensitivity & Benchmark", type="primary", key="nx_m35_sens_btn"):
            st.session_state["nx_m35_sens"] = m35.run_sensitivity_analysis()
            st.session_state["nx_m35_bench"] = m35.run_benchmark_and_explainability()
        if "nx_m35_sens" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["nx_m35_sens"]["oat_results"]), width="stretch", hide_index=True)
            st.caption(st.session_state["nx_m35_sens"]["disclaimer"])
        if "nx_m35_bench" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m35_bench"]["terrain_explainability"])

    elif pid == "infra_protection_center":
        m36 = get_module36_engine()
        st.subheader("Module 36 — Critical Infrastructure & Asset Protection Center")
        ic1, ic2, ic3 = st.columns(3)
        flat36 = ic1.number_input("Fire Reference Lat", value=11.410, format="%.4f", key="nx_m36_lat")
        flon36 = ic2.number_input("Fire Reference Lon", value=76.696, format="%.4f", key="nx_m36_lon")
        frad36 = ic3.slider("Exposure Radius (km)", 1.0, 20.0, 5.0, 0.5, key="nx_m36_rad")

        tab_reg, tab_pri, tab_svc, tab_pln = st.tabs([
            "Asset Registry & Map",
            "Exposure & Risk Prioritization",
            "Healthcare, Power, Water & Roads",
            "Protection Planning",
        ])

        with tab_reg:
            q36 = st.text_input("Search Assets", value="", key="nx_m36_q")
            assets36 = m36.search_assets(query=q36)
            df_a36 = pd.DataFrame(assets36)
            st.dataframe(df_a36[["asset_id", "name", "category", "latitude", "longitude", "verification_status", "data_provenance"]], width="stretch", hide_index=True)
            if not df_a36.empty:
                st.map(df_a36[["latitude", "longitude"]])

        with tab_pri:
            pri = m36.prioritize_assets(fire_lat=float(flat36), fire_lon=float(flon36), radius_km=float(frad36))
            st.caption(pri["methodology_disclaimer"])
            st.dataframe(pd.DataFrame(pri["ranked_assets"])[["asset_id", "name", "category", "distance_km", "exposed", "priority_score", "review_priority"]], width="stretch", hide_index=True)

        with tab_svc:
            svc = m36.analyze_critical_services(fire_lat=float(flat36), fire_lon=float(flon36), radius_km=float(frad36))
            _render_structured_panel(st, "Operational Output", svc["sectors"])
            st.info(svc["network_limitation"])

        with tab_pln:
            all_a = m36.search_assets()
            sel_aid = st.selectbox("Select Target Asset", [a["asset_id"] for a in all_a], key="nx_m36_sel_aid")
            if st.button("Generate Protection Plan (Pending Review)", type="primary", key="nx_m36_plan_btn"):
                st.session_state["nx_m36_plan"] = m36.create_protection_plan(
                    asset_id=sel_aid,
                    recommended_measures=["Inspect defensible space", "Verify emergency access route"],
                    rationale="NEXUS Module 36 prioritization workflow",
                )
            if "nx_m36_plan" in st.session_state:
                _render_structured_panel(st, "Operational Output", st.session_state["nx_m36_plan"])

    elif pid == "multi_agency_ops":
        m37 = get_module37_engine()
        st.subheader("Module 37 — Multi-Agency Collaboration & Emergency Communication")
        if st.button("Load Fictional Demo Agencies", type="primary", key="nx_m37_demo_btn"):
            st.session_state["nx_m37_agencies"] = m37.load_demo_agencies()

        tab_agy, tab_com, tab_tsk, tab_sit = st.tabs([
            "Agency Registry & Incident Assignment",
            "Emergency Communication Center",
            "Task & Resource Coordination",
            "Situation Report (SITREP) & Audit",
        ])

        with tab_agy:
            ags = m37.list_agencies()
            if ags:
                st.dataframe(pd.DataFrame(ags)[["agency_id", "name", "agency_type", "representative", "status", "data_provenance"]], width="stretch", hide_index=True)
            else:
                st.info("No agencies registered yet. Click 'Load Fictional Demo Agencies' above.")

        with tab_com:
            incs = m37.c2.list_incidents()
            if incs and ags:
                inc_id = st.selectbox("Incident", [i["incident_id"] for i in incs], key="nx_m37_inc")
                agy_id = st.selectbox("Sender Agency", [a["agency_id"] for a in ags], key="nx_m37_agy")
                msg_txt = st.text_input("Operational Message", value="Requesting perimeter status update.", key="nx_m37_msg")
                ch = st.selectbox("Channel", ["IN_APP_BOARD", "SMS", "EMAIL", "RADIO"], key="nx_m37_ch")
                if st.button("Send Message", key="nx_m37_send_btn"):
                    _render_structured_panel(st, "Operational Output", m37.send_message(incident_id=inc_id, sender_agency_id=agy_id, message=msg_txt, channel=ch))
            else:
                st.info("Requires at least one Command Incident (M31) and one registered Agency.")
            if m37.list_messages():
                st.dataframe(pd.DataFrame(m37.list_messages())[["message_id", "incident_id", "channel", "delivery_status", "priority", "sent_at_utc"]], width="stretch", hide_index=True)

        with tab_tsk:
            _render_structured_panel(st, "Operational Output", m37.get_resource_coordination())
            if m37.list_tasks():
                st.dataframe(pd.DataFrame(m37.list_tasks())[["task_id", "incident_id", "agency_id", "title", "priority", "status"]], width="stretch", hide_index=True)

        with tab_sit:
            incs = m37.c2.list_incidents()
            if incs:
                s_inc = st.selectbox("Select Incident for SITREP", [i["incident_id"] for i in incs], key="nx_m37_sinc")
                if st.button("Generate Consolidated SITREP", key="nx_m37_sitrep_btn"):
                    st.session_state["nx_m37_sitrep"] = m37.generate_sitrep(s_inc)
            if "nx_m37_sitrep" in st.session_state:
                _render_structured_panel(st, "Operational Output", st.session_state["nx_m37_sitrep"])
            if m37.list_audit_log():
                st.dataframe(pd.DataFrame(m37.list_audit_log()), width="stretch", hide_index=True)

    elif pid == "post_fire_recovery":
        m38 = get_module38_engine()
        st.subheader("Module 38 — Post-Fire Damage Assessment & Recovery Intelligence")
        if st.button("Run Burn-Scar, Soil, Watershed & Recovery Analysis", type="primary", key="nx_m38_run_btn"):
            st.session_state["nx_m38_bs"] = m38.run_burn_scar_ecological_soil_watershed()
            st.session_state["nx_m38_rec"] = m38.analyze_recovery_timeseries(months=6)
            st.session_state["nx_m38_pri"] = m38.prioritize_restoration()

        if "nx_m38_bs" in st.session_state:
            bs38 = st.session_state["nx_m38_bs"]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Burned Area (ha)", bs38["burn_scar"]["estimated_burned_area_ha"])
            c2.metric("Mean dNBR", bs38["burn_scar"]["mean_dnbr"])
            c3.metric("Soil Erosion Proxy", bs38["soil_erosion_proxy"]["high_susceptibility_fraction"])
            c4.metric("Water Assets (<5km)", bs38["watershed_exposure"]["water_assets_within_5km"])
            st.caption(bs38["soil_erosion_proxy"]["limitation"])

        if "nx_m38_rec" in st.session_state:
            df_r38 = pd.DataFrame(st.session_state["nx_m38_rec"]["series"])
            fig_r38 = go.Figure(go.Scatter(x=df_r38["month_offset"], y=df_r38["ndvi_proxy"], mode="lines+markers", name="NDVI Proxy"))
            fig_r38.update_layout(title="Post-Fire Vegetation Recovery Trajectory (Simulated)", xaxis_title="Months Post-Fire", yaxis_title="NDVI Proxy", height=320)
            apply_plotly_theme(fig_r38, "dark")
            st.plotly_chart(fig_r38, width="stretch")

        if "nx_m38_pri" in st.session_state:
            st.dataframe(pd.DataFrame(st.session_state["nx_m38_pri"]["recommendations"]), width="stretch", hide_index=True)

    elif pid == "multi_agent":
        if st.button("Run 8-Agent Parallel DAG (CAL01)", type="primary", key="nx_m17_btn"):
            st.session_state["nx_m17"] = get_module17_coordinator().run({"scenario_id": "CAL01", "checkpoint_step": 6, "emergency_manager": er_mgr})
        if "nx_m17" in st.session_state:
            st_m17 = st.session_state["nx_m17"]
            _render_structured_panel(st, "Operational Output", st_m17.consensus)
            st.dataframe(pd.DataFrame([{"agent_id": o.agent_id, "status": o.status.value, "wave": o.wave, "confidence": o.confidence, "duration_ms": o.duration_ms} for o in st_m17.agent_outputs.values()]), width="stretch", hide_index=True)

    elif pid == "module_explorer":
        st.subheader("Module Explorer (Modules 1–24)")
        st.dataframe(pd.DataFrame(cc.get_module_inventory()), width="stretch", hide_index=True)
        st.subheader("Module Data-Flow Dependency Graph")
        st.dataframe(pd.DataFrame(MODULE_DEPENDENCY_EDGES), width="stretch", hide_index=True)

    elif pid == "system_health":
        st.subheader("System Health, Security & Backups (M23)")
        sh_res = api.get_system_health()
        st.caption(f"API Transport: `{sh_res.transport}` (HTTP {sh_res.status_code})")
        if sh_res.ok:
            _render_structured_panel(st, "Operational Output", sh_res.data)
        else:
            st.error(f"System Health API error: {sh_res.error}")
        if st.button("Create SQLite Backup Snapshot", key="nx_bkp_btn"):
            bkp = get_backup_manager().create_backup(actor="nexus_operator")
            _render_structured_panel(st, "Operational Output", bkp)
            if callable(getattr(st, "toast", None)):
                st.toast("SQLite backup snapshot created.")

    elif pid == "security_readiness":
        m39 = get_module39_engine()
        st.subheader("Module 39 — Platform Security, Reliability & Production Readiness")
        sc1, sc2 = st.columns(2)
        if sc1.button("Run Static Security & Secret Scan", type="primary", key="nx_m39_scan_btn"):
            st.session_state["nx_m39_scan"] = m39.scan_repository_security()
        if sc2.button("Run Backup & SQLite Restore Test", key="nx_m39_dr_btn"):
            st.session_state["nx_m39_dr"] = m39.run_backup_and_restore_test(actor="nexus_admin")

        rd = m39.get_readiness_and_reliability()
        st.markdown("**Production Readiness Checks**")
        st.dataframe(pd.DataFrame(rd["readiness_checks"]), width="stretch", hide_index=True)
        st.markdown("**Documented Production Blockers**")
        for blk in rd["production_blockers"]:
            st.warning(blk)
        if "nx_m39_scan" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m39_scan"])
        if "nx_m39_dr" in st.session_state:
            _render_structured_panel(st, "Operational Output", st.session_state["nx_m39_dr"])

    elif pid == "ecosystem_hub":
        m40 = get_module40_engine()
        st.subheader("Module 40 — FIRELINE Autonomous Ecosystem Command Hub")
        ov40_res = api.get_ecosystem_overview()
        if not ov40_res.ok:
            st.error(f"Ecosystem API error: {ov40_res.error}")
            ov40 = m40.get_ecosystem_overview()
        else:
            ov40 = ov40_res.data
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Active Module Groups", ov40["modules_active"])
        k2.metric("Cached Hotspots", ov40["geospatial_twin"]["cached_hotspots"])
        k3.metric("Exposed Assets (<5km)", ov40["infrastructure_exposure"]["exposed_within_5km"])
        k4.metric("Field Observations", ov40["field_intelligence"]["total_field_observations"])

        c_run, c_exp = st.columns(2)
        if c_run.button("Run 14-Stage End-to-End Incident Workflow (Simulated)", type="primary", key="nx_m40_e2e_btn"):
            e2e_res = api.run_ecosystem_workflow(is_synthetic=True)
            if e2e_res.ok:
                st.session_state["nx_m40_e2e"] = e2e_res.data
                if callable(getattr(st, "toast", None)):
                    st.toast("14-stage workflow completed via FastAPI.")
            else:
                st.error(f"Workflow API error: {e2e_res.error}")
        if c_exp.button("Export Unified Ecosystem Report (CSV)", key="nx_m40_csv_btn"):
            st.session_state["nx_m40_csv"] = m40.export_unified_report(fmt="csv")

        if "nx_m40_e2e" in st.session_state:
            e2e = st.session_state["nx_m40_e2e"]
            st.success(f"Completed Run {e2e['run_id']} for Incident {e2e['incident_id']} (Human Supervision Enforced)")
            st.dataframe(pd.DataFrame(e2e["stages"]), width="stretch", hide_index=True)

        if "nx_m40_csv" in st.session_state:
            st.code(st.session_state["nx_m40_csv"]["content"], language="csv")

        st.markdown("**Modules 1–40 Evidence-Based Inventory**")
        st.dataframe(pd.DataFrame(build_module_inventory()), width="stretch", hide_index=True)

    else:
        liquid_glass_card(
            st,
            title="404 — Destination Not Found",
            eyebrow="NAVIGATION · 404",
            body_html=f"No FIRELINE NEXUS view is registered for destination <code>{pid}</code>. Select a valid module from the sidebar.",
            variant="danger",
        )
