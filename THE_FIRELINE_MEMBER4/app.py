"""THE FIRELINE - Member 4 Command-Centre Dashboard (Streamlit).

Interactive emergency-management interface showcasing:
    A. Overview KPIs & Priority Queue
    B. Interactive Tactical Fire Map (works offline AND with optional OSM map)
    C. Agent Management (all 5 agent types with live resources & status)
    D. Deployment Centre (Nearest / Optimized / Random + Explainable AI)
    E. Resource Monitoring (alerts, history, refill / refuel / recharge)
    F. Strategy Comparison (actual multi-seed simulations & Plotly charts)
    G. Simulation Control (step, auto-run, pause, resume, reset, event injection)
    H. Incident Commander (approve, reject, manual override, reallocation review)

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from agents import create_agents
from models import OptimizationWeights, SimulationConfig, fire_from_dict
from optimizer import calculate_fire_priority, get_deployment_results
from simulation_engine import WildfireCoordinationSimulator, build_scenario_fires
from strategy_comparison import (
    DEFAULT_OUTPUTS_DIR,
    build_containment_timeline_chart,
    build_resource_consumption_chart,
    build_response_time_chart,
    build_utilization_containment_chart,
    compare_strategies,
)

# ---------------------------------------------------------------------------
# Page Config & Emergency-Management Command-Centre Styling
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="THE FIRELINE | Member 4 Command Centre",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #08101e;
        color: #e2e8f0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0c1528;
        border-right: 1px solid #1e2d4a;
    }
    h1, h2, h3, h4 {
        color: #f8fafc !important;
        letter-spacing: -0.01em;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f1c36 0%, #162442 60%, #2a1721 100%);
        border: 1px solid #26395e;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 800;
        color: #f8fafc;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.88rem;
        color: #94a3b8;
        margin-top: 4px;
    }
    .kpi-card {
        background: #0f1a30;
        border: 1px solid #1e2f50;
        border-radius: 10px;
        padding: 12px 14px;
        text-align: left;
    }
    .kpi-label {
        font-size: 0.72rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94a3b8;
        margin-bottom: 4px;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        line-height: 1.1;
    }
    .kpi-red { color: #f87171; }
    .kpi-orange { color: #fb923c; }
    .kpi-green { color: #34d399; }
    .kpi-blue { color: #38bdf8; }
    .kpi-slate { color: #f1f5f9; }
    .decision-card {
        background: #0e192e;
        border-left: 4px solid #38bdf8;
        border-top: 1px solid #1e2f50;
        border-right: 1px solid #1e2f50;
        border-bottom: 1px solid #1e2f50;
        border-radius: 8px;
        padding: 12px 15px;
        margin-bottom: 10px;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        margin-right: 6px;
    }
    .badge-critical { background: rgba(239,68,68,0.22); color: #fca5a5; border: 1px solid #ef4444; }
    .badge-high { background: rgba(249,115,22,0.22); color: #fdba74; border: 1px solid #f97316; }
    .badge-moderate { background: rgba(234,179,8,0.20); color: #fde047; border: 1px solid #eab308; }
    .badge-low { background: rgba(34,197,94,0.20); color: #86efac; border: 1px solid #22c55e; }
    .sim-banner {
        background: rgba(245, 158, 11, 0.12);
        border: 1px solid rgba(245, 158, 11, 0.45);
        color: #fcd34d;
        border-radius: 8px;
        padding: 7px 12px;
        font-size: 0.80rem;
        margin-bottom: 10px;
    }
    div.stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        flex-wrap: wrap;
    }
    div.stTabs [data-baseweb="tab"] {
        background-color: #0f1a30;
        border: 1px solid #1e2f50;
        border-radius: 8px 8px 0 0;
        color: #cbd5e1;
        padding: 8px 13px;
        font-size: 0.84rem;
    }
    div.stTabs [aria-selected="true"] {
        background-color: #172747 !important;
        border-color: #38bdf8 !important;
        color: #f8fafc !important;
        font-weight: 700;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

SEVERITY_COLORS = {
    "critical": "#ef4444",
    "high": "#f97316",
    "moderate": "#eab308",
    "low": "#22c55e",
}
AGENT_COLORS = {
    "ground_crew": "#4ade80",
    "fire_engine": "#38bdf8",
    "helicopter": "#c084fc",
    "bulldozer": "#facc15",
    "drone": "#2dd4bf",
}
AGENT_SYMBOLS = {
    "ground_crew": "circle",
    "fire_engine": "square",
    "helicopter": "triangle-up",
    "bulldozer": "pentagon",
    "drone": "cross",
}
SCENARIO_OPTIONS = [
    "Standard Multi-Fire",
    "Extreme Wind Escalation",
    "Remote Terrain Surge",
]

# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------


def _init_state() -> None:
    if "simulator" not in st.session_state:
        st.session_state.simulator = WildfireCoordinationSimulator(
            fires=build_scenario_fires("Standard Multi-Fire"),
            agents=create_agents(),
            strategy="optimized",
            weights=OptimizationWeights(0.50, 0.30, 0.20),
            config=SimulationConfig(),
            auto_deploy=False,
            assign_support_roles=True,
            scenario_name="Standard Multi-Fire",
        )
    if "comparison_result" not in st.session_state:
        st.session_state.comparison_result = None
    if "last_feedback" not in st.session_state:
        st.session_state.last_feedback = None
    if "last_scenario" not in st.session_state:
        st.session_state.last_scenario = "Standard Multi-Fire"


_init_state()
sim: WildfireCoordinationSimulator = st.session_state.simulator


# ---------------------------------------------------------------------------
# Helper Renderers
# ---------------------------------------------------------------------------


def _kpi_card(label: str, value: Any, color_class: str = "kpi-slate", sub: str = "") -> str:
    sub_html = f"<div style='font-size:0.72rem;color:#64748b;margin-top:3px;'>{sub}</div>" if sub else ""
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value {color_class}'>{value}</div>"
        f"{sub_html}</div>"
    )


def _severity_badge(sev: str) -> str:
    s = sev.lower()
    cls = f"badge-{s}" if s in {"critical", "high", "moderate", "low"} else "badge-moderate"
    return f"<span class='badge {cls}'>{s.upper()}</span>"


def _build_tactical_map(simulator: WildfireCoordinationSimulator, use_osm_basemap: bool = False) -> go.Figure:
    """Build interactive tactical coordination map showing fires, agents, bases & links."""
    fig = go.Figure()
    fire_map = {f.fire_id: f for f in simulator.fires}

    if use_osm_basemap:
        # Compatible with Plotly 6/7 (Scattermap) and Plotly 5 (Scattermapbox)
        use_v6_map = hasattr(go, "Scattermap")
        TraceCls = go.Scattermap if use_v6_map else go.Scattermapbox
        layout_key = "map" if use_v6_map else "mapbox"

        # Assignment connector lines
        for agent in simulator.agents:
            if agent.assigned_fire_id and agent.assigned_fire_id in fire_map:
                f = fire_map[agent.assigned_fire_id]
                fig.add_trace(
                    TraceCls(
                        lat=[agent.position.latitude, f.latitude],
                        lon=[agent.position.longitude, f.longitude],
                        mode="lines",
                        line=dict(width=2, color="#60a5fa"),
                        name=f"Link {agent.agent_id}->{f.fire_id}",
                        showlegend=False,
                        hoverinfo="text",
                        text=f"{agent.agent_id} -> {f.fire_id} ({agent.mission_status})",
                    )
                )
        # Bases
        fig.add_trace(
            TraceCls(
                lat=[b.latitude for b in simulator.config.bases],
                lon=[b.longitude for b in simulator.config.bases],
                mode="markers+text",
                marker=dict(size=12, color="#f8fafc"),
                text=[b.base_id for b in simulator.config.bases],
                textposition="bottom center",
                name="Staging Bases",
            )
        )
        # Fires
        for sev in ("critical", "high", "moderate", "low"):
            sub = [f for f in simulator.fires if f.is_active and f.severity == sev]
            if not sub:
                continue
            fig.add_trace(
                TraceCls(
                    lat=[f.latitude for f in sub],
                    lon=[f.longitude for f in sub],
                    mode="markers+text",
                    marker=dict(
                        size=[max(14, min(38, 12 + f.fire_area * 0.65)) for f in sub],
                        color=SEVERITY_COLORS[sev],
                        opacity=0.82,
                    ),
                    text=[f"{f.fire_id}" for f in sub],
                    textposition="top center",
                    name=f"Fire ({sev.title()})",
                    hovertext=[
                        f"{f.fire_id} | {f.severity.upper()} | Int {f.fire_intensity:.0f} | "
                        f"Area {f.fire_area:.1f} ha | Access: {f.accessibility} | Contained: {f.containment_pct:.0f}%"
                        for f in sub
                    ],
                    hoverinfo="text",
                )
            )
        contained = [f for f in simulator.fires if not f.is_active]
        if contained:
            fig.add_trace(
                TraceCls(
                    lat=[f.latitude for f in contained],
                    lon=[f.longitude for f in contained],
                    mode="markers+text",
                    marker=dict(size=12, color="#64748b"),
                    text=[f"{f.fire_id} (OK)" for f in contained],
                    name="Contained Fires",
                )
            )
        # Agents
        for atype in ("ground_crew", "fire_engine", "helicopter", "bulldozer", "drone"):
            sub_a = [a for a in simulator.agents if a.agent_type.value == atype]
            if not sub_a:
                continue
            fig.add_trace(
                TraceCls(
                    lat=[a.position.latitude for a in sub_a],
                    lon=[a.position.longitude for a in sub_a],
                    mode="markers+text",
                    marker=dict(size=11, color=AGENT_COLORS[atype]),
                    text=[a.agent_id for a in sub_a],
                    textposition="bottom right",
                    name=atype.replace("_", " ").title(),
                    hovertext=[
                        f"{a.agent_id} ({a.name}) | {a.availability} | Fire: {a.assigned_fire_id or 'None'}"
                        for a in sub_a
                    ],
                    hoverinfo="text",
                )
            )
        center_lat = sum(f.latitude for f in simulator.fires) / max(1, len(simulator.fires))
        center_lon = sum(f.longitude for f in simulator.fires) / max(1, len(simulator.fires))
        fig.update_layout(
            **{
                layout_key: dict(
                    style="open-street-map",
                    center=dict(lat=center_lat, lon=center_lon),
                    zoom=11.0,
                )
            },
            paper_bgcolor="#08101e",
            font=dict(color="#e2e8f0"),
            margin=dict(l=0, r=0, t=28, b=0),
            height=540,
            legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
        )
        return fig

    # Offline-safe crisp tactical dark coordinate map (always renders cleanly!)
    for agent in simulator.agents:
        if agent.assigned_fire_id and agent.assigned_fire_id in fire_map:
            f = fire_map[agent.assigned_fire_id]
            line_color = "#2dd4bf" if agent.has_monitoring_capability else (
                "#facc15" if agent.has_firebreak_capability else "#38bdf8"
            )
            fig.add_trace(
                go.Scatter(
                    x=[agent.position.longitude, f.longitude],
                    y=[agent.position.latitude, f.latitude],
                    mode="lines",
                    line=dict(width=2, dash="dash", color=line_color),
                    showlegend=False,
                    hoverinfo="text",
                    text=f"{agent.agent_id} -> {f.fire_id} ({agent.assigned_role})",
                )
            )

    # Staging Bases
    fig.add_trace(
        go.Scatter(
            x=[b.longitude for b in simulator.config.bases],
            y=[b.latitude for b in simulator.config.bases],
            mode="markers+text",
            marker=dict(size=14, symbol="diamond", color="#f8fafc", line=dict(width=1.5, color="#38bdf8")),
            text=[b.base_id for b in simulator.config.bases],
            textposition="bottom center",
            textfont=dict(color="#e2e8f0", size=10),
            name="Staging Bases",
            hovertext=[f"{b.name} (Water/Fuel/Charge)" for b in simulator.config.bases],
            hoverinfo="text",
        )
    )

    # Active Fires by severity
    for sev in ("critical", "high", "moderate", "low"):
        sub = [f for f in simulator.fires if f.is_active and f.severity == sev]
        if not sub:
            continue
        fig.add_trace(
            go.Scatter(
                x=[f.longitude for f in sub],
                y=[f.latitude for f in sub],
                mode="markers+text",
                marker=dict(
                    size=[max(18, min(46, 15 + f.fire_area * 0.8)) for f in sub],
                    color=SEVERITY_COLORS[sev],
                    opacity=0.82,
                    line=dict(width=2, color="#ffffff"),
                ),
                text=[f"{f.fire_id}<br>{f.containment_pct:.0f}%" for f in sub],
                textposition="top center",
                textfont=dict(color="#f8fafc", size=10),
                name=f"Fire: {sev.title()}",
                hovertext=[
                    f"<b>{f.fire_id}</b> ({f.severity.upper()})<br>"
                    f"Intensity: {f.fire_intensity:.0f}/100 | Area: {f.fire_area:.1f} ha<br>"
                    f"Spread: {f.spread_rate:.1f} ha/hr | Wind: {f.wind_speed:.0f} km/h {f.wind_direction}<br>"
                    f"Access: {f.accessibility} | Terrain: {f.terrain_type}<br>"
                    f"Containment: {f.containment_pct:.1f}% | Firebreak: {f.firebreak_progress_pct:.0f}%"
                    for f in sub
                ],
                hoverinfo="text",
            )
        )

    contained = [f for f in simulator.fires if not f.is_active]
    if contained:
        fig.add_trace(
            go.Scatter(
                x=[f.longitude for f in contained],
                y=[f.latitude for f in contained],
                mode="markers+text",
                marker=dict(size=18, color="#22c55e", symbol="circle-open", line=dict(width=3, color="#22c55e")),
                text=[f"{f.fire_id} ✓" for f in contained],
                textposition="top center",
                textfont=dict(color="#86efac", size=10),
                name="Contained Fires",
            )
        )

    # All 5 agent types
    for atype in ("ground_crew", "fire_engine", "helicopter", "bulldozer", "drone"):
        sub_a = [a for a in simulator.agents if a.agent_type.value == atype]
        if not sub_a:
            continue
        fig.add_trace(
            go.Scatter(
                x=[a.position.longitude for a in sub_a],
                y=[a.position.latitude for a in sub_a],
                mode="markers+text",
                marker=dict(
                    size=13,
                    symbol=AGENT_SYMBOLS[atype],
                    color=AGENT_COLORS[atype],
                    line=dict(width=1.5, color="#0a1120"),
                ),
                text=[a.agent_id for a in sub_a],
                textposition="bottom right",
                textfont=dict(color=AGENT_COLORS[atype], size=10),
                name=atype.replace("_", " ").title(),
                hovertext=[
                    f"<b>{a.agent_id}</b> — {a.name}<br>"
                    f"Type: {a.agent_type.value} | Status: {a.availability}<br>"
                    f"Assigned: {a.assigned_fire_id or 'None'} ({a.assigned_role or '-'})<br>"
                    f"Water: {a.remaining_water:.0f}/{a.water_capacity:.0f} L | "
                    f"Fuel: {a.remaining_fuel:.1f}/{a.fuel_capacity:.0f} L | "
                    f"Battery: {a.remaining_battery:.0f}%"
                    for a in sub_a
                ],
                hoverinfo="text",
            )
        )

    fig.update_layout(
        title=dict(
            text="Tactical GPS Coordination Grid (Offline-Ready Simulated Coordinates)",
            font=dict(size=14, color="#f1f5f9"),
        ),
        paper_bgcolor="#08101e",
        plot_bgcolor="#0d172c",
        font=dict(color="#cbd5e1"),
        xaxis=dict(title="Longitude (°E)", gridcolor="#1c2c4d", zeroline=False, tickformat=".3f"),
        yaxis=dict(title="Latitude (°N)", gridcolor="#1c2c4d", zeroline=False, tickformat=".3f", scaleanchor="x", scaleratio=1),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=10)),
        margin=dict(l=55, r=20, t=65, b=45),
        height=540,
    )
    return fig


def _render_agent_table(simulator: WildfireCoordinationSimulator, type_filter: str = "all") -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for a in simulator.agents:
        if type_filter != "all" and a.agent_type.value != type_filter:
            continue
        res = a.get_remaining_resources()
        rows.append(
            {
                "Agent ID": a.agent_id,
                "Name": a.name,
                "Type": a.agent_type.value,
                "Status": a.availability,
                "Mission": a.mission_status,
                "Fire": a.assigned_fire_id or "-",
                "Role": a.assigned_role or "-",
                "Speed (km/h)": a.speed_kmh,
                "Water": f"{res['water']['remaining']:.0f}/{res['water']['capacity']:.0f} L ({res['water']['pct']:.0f}%)" if res["water"]["applicable"] else "N/A",
                "Fuel": f"{res['fuel']['remaining']:.1f}/{res['fuel']['capacity']:.0f} L ({res['fuel']['pct']:.0f}%)" if res["fuel"]["applicable"] else "N/A",
                "Battery": f"{res['battery']['remaining']:.1f}% " if res["battery"]["applicable"] else "N/A",
                "Lat": round(a.position.latitude, 4),
                "Lon": round(a.position.longitude, 4),
                "Progress": f"{a.mission_progress_pct:.0f}%",
            }
        )
    return pd.DataFrame(rows)


def _render_decision_card(dec: Any, show_approval_buttons: bool = False, key_prefix: str = "dec") -> None:
    d = dec.to_dict() if hasattr(dec, "to_dict") else dec
    border_color = "#22c55e" if d["selected_agent_id"] else "#ef4444"
    score_str = f"{d['optimization_score']:.3f}" if d["optimization_score"] is not None else "N/A"
    st.markdown(
        f"<div class='decision-card' style='border-left-color:{border_color};'>"
        f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;'>"
        f"<div><b>{d['decision_id']}</b> &nbsp; Fire <b>{d['fire_id']}</b> → "
        f"<b>{d['selected_agent_id'] or 'NO AGENT'}</b> ({d['selected_agent_type'] or '-'}) "
        f"&nbsp;<code>{d['role']}</code></div>"
        f"<div>{_severity_badge(d['fire_priority_label'])} "
        f"<span style='font-size:0.75rem;color:#94a3b8;'>Status: <b>{d['status']}</b></span></div>"
        f"</div>"
        f"<div style='font-size:0.86rem;color:#e2e8f0;margin-top:7px;'>{d['reason']}</div>"
        f"<div style='font-size:0.76rem;color:#94a3b8;margin-top:6px;'>"
        f"Priority: <b>{d['fire_priority']:.2f}</b> | "
        f"Distance: <b>{d['distance_km'] if d['distance_km'] is not None else 'N/A'} km</b> "
        f"(<code>{d['distance_source']}</code>) | "
        f"ETA: <b>{d['estimated_travel_time_min'] if d['estimated_travel_time_min'] is not None else 'N/A'} min</b> | "
        f"Score: <b>{score_str}</b>"
        f"</div></div>",
        unsafe_allow_html=True,
    )
    if d.get("data_warnings"):
        st.caption("⚠️ Data warning: " + "; ".join(d["data_warnings"]))
    if d.get("score_breakdown"):
        bd = d["score_breakdown"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Risk Priority", f"{bd['risk_priority']:.2f}")
        c2.metric("Accessibility", f"{bd['accessibility_suitability']:.2f}")
        c3.metric("Resource Fit", f"{bd['resource_suitability']:.2f}")
        c4.metric("Capability Match", f"{bd['capability_match']:.2f}")
    if d.get("rejected_candidates"):
        with st.expander(f"Rejected alternative agents for {d['fire_id']} ({len(d['rejected_candidates'])})"):
            st.dataframe(pd.DataFrame(d["rejected_candidates"]), width="stretch", hide_index=True)

    if show_approval_buttons and d["selected_agent_id"]:
        b1, b2, _ = st.columns([1.2, 1.2, 4])
        if b1.button(f"✅ Approve {d['decision_id']}", key=f"{key_prefix}_app_{d['decision_id']}"):
            ok, msg = sim.approve_decision(d["decision_id"])
            st.session_state.last_feedback = ("success" if ok else "error", msg)
            st.rerun()
        if b2.button(f"❌ Reject {d['decision_id']}", key=f"{key_prefix}_rej_{d['decision_id']}"):
            ok, msg = sim.reject_decision(d["decision_id"])
            st.session_state.last_feedback = ("info" if ok else "error", msg)
            st.rerun()


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("### 🔥 THE FIRELINE")
    st.caption("Member 4 · Multi-Agent Coordination")
    st.divider()

    selected_scenario = st.selectbox("Scenario", SCENARIO_OPTIONS, index=SCENARIO_OPTIONS.index(sim.scenario_name) if sim.scenario_name in SCENARIO_OPTIONS else 0)
    if selected_scenario != st.session_state.last_scenario:
        sim.reset(selected_scenario)
        st.session_state.last_scenario = selected_scenario
        st.session_state.last_feedback = ("info", f"Loaded scenario: {selected_scenario}")
        st.rerun()

    strategy_choice = st.selectbox(
        "Deployment Strategy",
        ["optimized", "nearest", "random"],
        format_func=lambda s: {"optimized": "Optimized (Weighted)", "nearest": "Nearest Eligible", "random": "Random Eligible"}[s],
        index=["optimized", "nearest", "random"].index(sim.strategy),
    )
    sim.strategy = strategy_choice
    sim.assign_support_roles = st.checkbox("Assign Bulldozers & Drones (Support Roles)", value=sim.assign_support_roles)

    st.markdown("#### Optimizer Weights")
    w_risk = st.slider("Risk Priority Weight", 0.0, 1.0, float(sim.weights.risk_weight), 0.05)
    w_acc = st.slider("Accessibility Weight", 0.0, 1.0, float(sim.weights.accessibility_weight), 0.05)
    w_res = st.slider("Resource Weight", 0.0, 1.0, float(sim.weights.resource_weight), 0.05)
    norm_w = OptimizationWeights(w_risk, w_acc, w_res).normalized()
    sim.weights = norm_w
    st.caption(
        f"Normalized: Risk **{norm_w.risk_weight:.2f}** · Access **{norm_w.accessibility_weight:.2f}** · Resource **{norm_w.resource_weight:.2f}**"
    )

    st.divider()
    st.markdown("#### Quick Controls")
    col_a, col_b = st.columns(2)
    if col_a.button("▶ Step (+5m)", width="stretch"):
        sim.step(5.0)
        st.rerun()
    if col_b.button("⏩ Run +30m", width="stretch"):
        sim.run_steps(6)
        st.rerun()

    col_c, col_d = st.columns(2)
    if sim.paused:
        if col_c.button("▶ Resume", width="stretch"):
            sim.resume()
            st.rerun()
    else:
        if col_c.button("⏸ Pause", width="stretch"):
            sim.pause()
            st.rerun()
    if col_d.button("🔄 Reset", width="stretch"):
        sim.reset(selected_scenario)
        st.session_state.last_feedback = ("info", "Simulation reset to initial state.")
        st.rerun()

    st.divider()
    st.markdown("#### External Fire CSV Adapter")
    uploaded = st.file_uploader("Upload Fire CSV (Member 1/2/3)", type=["csv"], help="Mandatory columns: fire_id, latitude, longitude")
    if uploaded is not None and st.button("Load Uploaded Fires", width="stretch"):
        try:
            df_up = pd.read_csv(uploaded)
            imported = [fire_from_dict(r, is_simulated=False) for r in df_up.to_dict(orient="records")]
            sim.load_external_fires(imported, label=f"External CSV ({uploaded.name})")
            st.session_state.last_feedback = ("success", f"Loaded {len(imported)} external fire(s) and reset fleet state. Missing optional fields flagged.")
            st.rerun()
        except Exception as exc:
            st.error(f"CSV import failed: {exc}")

    alerts_now = sim.resource_manager.check_low_resource_alerts(sim.agents)
    if alerts_now:
        st.warning(f"⚠️ {len(alerts_now)} active low-resource alert(s)")
    else:
        st.success("✅ All agent resources healthy")


# ---------------------------------------------------------------------------
# Header Banner
# ---------------------------------------------------------------------------

metrics = sim.get_metrics()
st.markdown(
    f"<div class='hero-banner'>"
    f"<div style='display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;'>"
    f"<div><p class='hero-title'>🔥 THE FIRELINE — Autonomous Firefighting Command Centre</p>"
    f"<p class='hero-sub'>Member 4: Multi-Agent System &amp; Intelligent Coordination &nbsp;|&nbsp; "
    f"Scenario: <b>{sim.scenario_name}</b> &nbsp;|&nbsp; Clock: <b>T+{metrics['elapsed_min']:.0f} min</b> &nbsp;|&nbsp; "
    f"Strategy: <b>{sim.strategy.upper()}</b></p></div>"
    f"<div style='text-align:right;font-size:0.80rem;color:{'#fbbf24' if sim.paused else '#34d399'};font-weight:700;'>"
    f"{'⏸ PAUSED' if sim.paused else '● OPERATIONAL'}</div></div></div>",
    unsafe_allow_html=True,
)
st.markdown(
    "<div class='sim-banner'>ℹ️ <b>Academic Prototype Notice:</b> Sample GPS coordinates, agent fleets, and rule-based fire spread/containment dynamics are explicitly <b>SIMULATED</b> for coordination testing — not a validated physical wildfire model.</div>",
    unsafe_allow_html=True,
)

if st.session_state.last_feedback:
    level, msg = st.session_state.last_feedback
    getattr(st, level)(msg)
    st.session_state.last_feedback = None

# ---------------------------------------------------------------------------
# Navigation Tabs (All 8 Required Sections)
# ---------------------------------------------------------------------------

tab_ov, tab_map, tab_agents, tab_deploy, tab_res, tab_comp, tab_sim, tab_cmd = st.tabs(
    [
        "📊 Overview",
        "🗺️ Interactive Map",
        "🚒 Agents",
        "🧠 Deployment Centre",
        "💧 Resources",
        "📈 Strategy Comparison",
        "⚙️ Simulation Control",
        "🛡️ Incident Commander",
    ]
)

# ---------------------------------------------------------------------------
# A. OVERVIEW
# ---------------------------------------------------------------------------

with tab_ov:
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.markdown(_kpi_card("Active Fires", metrics["active_fires"], "kpi-orange", f"of {metrics['total_fires']} total"), unsafe_allow_html=True)
    k2.markdown(_kpi_card("Critical Fires", metrics["critical_fires"], "kpi-red", "high-priority active"), unsafe_allow_html=True)
    k3.markdown(_kpi_card("Total Agents", metrics["total_agents"], "kpi-blue", "5 distinct types"), unsafe_allow_html=True)
    k4.markdown(_kpi_card("Available Agents", metrics["available_agents"], "kpi-green", "ready for dispatch"), unsafe_allow_html=True)
    k5.markdown(_kpi_card("Active Missions", metrics["active_missions"], "kpi-slate", "en route / on scene"), unsafe_allow_html=True)
    k6.markdown(_kpi_card("Contained Fires", metrics["contained_fires"], "kpi-green", f"{metrics['avg_containment_pct']:.0f}% avg containment"), unsafe_allow_html=True)

    st.markdown("#### Priority-Ranked Active & Historical Fires")
    fire_rows = []
    for f in sim.fires:
        p = calculate_fire_priority(f)
        assigned_list = [a.agent_id for a in sim.agents if a.assigned_fire_id == f.fire_id]
        fire_rows.append(
            {
                "Fire ID": f.fire_id,
                "Status": f.status.upper(),
                "Severity": f.severity.upper(),
                "Priority": p["priority_score"],
                "Label": p["priority_label"],
                "Intensity": round(f.fire_intensity, 1),
                "Area (ha)": round(f.fire_area, 1),
                "Spread (ha/hr)": f.spread_rate,
                "Wind": f"{f.wind_speed:.0f} km/h {f.wind_direction}",
                "Access": f.accessibility,
                "Terrain": f.terrain_type,
                "Containment %": round(f.containment_pct, 1),
                "Assigned Agents": ", ".join(assigned_list) if assigned_list else "Unassigned",
                "Missing Fields": ", ".join(f.missing_fields) if f.missing_fields else "None",
            }
        )
    fire_df = pd.DataFrame(fire_rows).sort_values("Priority", ascending=False)
    st.dataframe(fire_df, width="stretch", hide_index=True)

    c_left, c_right = st.columns([1.15, 1])
    with c_left:
        st.markdown("#### Quick Action Panel")
        qa1, qa2, qa3 = st.columns(3)
        if qa1.button("🚀 Deploy All (Auto)", width="stretch", key="ov_deploy"):
            decs = sim.dispatch_unserved_fires(strategy=sim.strategy, apply_immediately=True)
            assigned_n = sum(1 for d in decs if d.selected_agent_id)
            st.session_state.last_feedback = ("success", f"Deployed {assigned_n} agent(s) using {sim.strategy.upper()} strategy.")
            st.rerun()
        if qa2.button("📋 Generate Recommendations", width="stretch", key="ov_rec"):
            recs = sim.dispatch_unserved_fires(strategy=sim.strategy, apply_immediately=False)
            st.session_state.last_feedback = ("info", f"Queued {len(recs)} recommendation(s) in Deployment Centre & Incident Commander.")
            st.rerun()
        if qa3.button("⏩ Advance +20 min", width="stretch", key="ov_step"):
            sim.run_steps(4)
            st.rerun()

        if len(sim.timeline) > 1:
            tl_df = pd.DataFrame(sim.timeline)
            fig_tl = go.Figure()
            fig_tl.add_trace(go.Scatter(x=tl_df["elapsed_min"], y=tl_df["avg_containment_pct"], name="Avg Containment %", line=dict(color="#22c55e", width=3)))
            fig_tl.update_layout(
                title="Live Containment Progress",
                paper_bgcolor="#0f172a",
                plot_bgcolor="#111c33",
                font=dict(color="#cbd5e1"),
                xaxis_title="Minutes",
                yaxis_title="Containment (%)",
                margin=dict(l=40, r=15, t=42, b=35),
                height=260,
            )
            st.plotly_chart(fig_tl, width="stretch")
    with c_right:
        st.markdown("#### Recent Mission Log")
        recent = list(reversed(sim.mission_log[-10:]))
        if recent:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Time": f"T+{e.sim_time_min:.0f}m",
                            "Category": e.category,
                            "Event": e.message,
                        }
                        for e in recent
                    ]
                ),
                width="stretch",
                hide_index=True,
                height=275,
            )

# ---------------------------------------------------------------------------
# B. INTERACTIVE FIRE MAP
# ---------------------------------------------------------------------------

with tab_map:
    m_top1, m_top2 = st.columns([3, 1.2])
    with m_top1:
        st.markdown("#### Live Multi-Agent Fire & Deployment Map")
    with m_top2:
        use_osm = st.toggle("Use OpenStreetMap Tiles (Online)", value=False)
    st.plotly_chart(_build_tactical_map(sim, use_osm_basemap=use_osm), width="stretch")
    st.caption(
        "Dashed lines denote active assignments (cyan = suppression, yellow = firebreak dozer, teal = drone recon). "
        "Default tactical grid works fully offline without API keys."
    )

# ---------------------------------------------------------------------------
# C. AGENT MANAGEMENT
# ---------------------------------------------------------------------------

with tab_agents:
    st.markdown("#### Five Independent Agent Types — Fleet Status")
    counts = pd.Series([a.agent_type.value for a in sim.agents]).value_counts().to_dict()
    ac1, ac2, ac3, ac4, ac5 = st.columns(5)
    ac1.markdown(_kpi_card("Ground Crews", counts.get("ground_crew", 0), "kpi-green", "Water + Foot Access"), unsafe_allow_html=True)
    ac2.markdown(_kpi_card("Fire Engines", counts.get("fire_engine", 0), "kpi-blue", "Road-Only Tanker"), unsafe_allow_html=True)
    ac3.markdown(_kpi_card("Helicopters", counts.get("helicopter", 0), "kpi-orange", "Aerial Remote Drops"), unsafe_allow_html=True)
    ac4.markdown(_kpi_card("Bulldozers", counts.get("bulldozer", 0), "kpi-slate", "Firebreak Only (No Water)"), unsafe_allow_html=True)
    ac5.markdown(_kpi_card("Drones", counts.get("drone", 0), "kpi-green", "Recon Only (Battery)"), unsafe_allow_html=True)

    type_filter = st.selectbox(
        "Filter by Agent Type",
        ["all", "ground_crew", "fire_engine", "helicopter", "bulldozer", "drone"],
        format_func=lambda x: "All Agent Types" if x == "all" else x.replace("_", " ").title(),
    )
    st.dataframe(_render_agent_table(sim, type_filter=type_filter), width="stretch", hide_index=True)

    st.markdown("#### Agent Capability Matrix")
    cap_df = pd.DataFrame(
        [
            {"Agent Type": "Ground Crew", "Water Suppression": "✅", "Firebreak Clearing": "❌", "Monitoring": "❌", "Road Required": "No (blocks air-only)", "Tracked Resources": "Water + Crew Size"},
            {"Agent Type": "Fire Engine", "Water Suppression": "✅", "Firebreak Clearing": "❌", "Monitoring": "❌", "Road Required": "Yes (good/moderate)", "Tracked Resources": "Water + Diesel Fuel"},
            {"Agent Type": "Helicopter", "Water Suppression": "✅ (Aerial)", "Firebreak Clearing": "❌", "Monitoring": "❌", "Road Required": "No (aerial)", "Tracked Resources": "Water Bucket + Aviation Fuel"},
            {"Agent Type": "Bulldozer", "Water Suppression": "❌ (Never)", "Firebreak Clearing": "✅", "Monitoring": "❌", "Road Required": "Good/Moderate terrain", "Tracked Resources": "Diesel Fuel + Clearing Rate"},
            {"Agent Type": "Drone", "Water Suppression": "❌ (Never)", "Firebreak Clearing": "❌", "Monitoring": "✅ (Thermal/IR)", "Road Required": "No (aerial)", "Tracked Resources": "Battery + Sensor Payload"},
        ]
    )
    st.dataframe(cap_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# D. DEPLOYMENT CENTRE & EXPLAINABLE AI
# ---------------------------------------------------------------------------

with tab_deploy:
    st.markdown("#### Deployment Centre & Explainable AI Decisions")
    d1, d2, d3, d4 = st.columns(4)
    if d1.button("🎯 Recommend: Nearest Eligible", width="stretch"):
        recs = sim.dispatch_unserved_fires(strategy="nearest", apply_immediately=False)
        st.session_state.last_feedback = ("info", f"Generated {len(recs)} Nearest Eligible recommendation(s).")
        st.rerun()
    if d2.button("🧠 Recommend: Optimized", width="stretch"):
        recs = sim.dispatch_unserved_fires(strategy="optimized", apply_immediately=False)
        st.session_state.last_feedback = ("info", f"Generated {len(recs)} Optimized recommendation(s).")
        st.rerun()
    if d3.button("🚀 Execute: Nearest (Auto)", width="stretch"):
        decs = sim.dispatch_unserved_fires(strategy="nearest", apply_immediately=True)
        st.session_state.last_feedback = ("success", f"Executed {sum(1 for d in decs if d.selected_agent_id)} Nearest assignment(s).")
        st.rerun()
    if d4.button("⚡ Execute: Optimized (Auto)", width="stretch"):
        decs = sim.dispatch_unserved_fires(strategy="optimized", apply_immediately=True)
        st.session_state.last_feedback = ("success", f"Executed {sum(1 for d in decs if d.selected_agent_id)} Optimized assignment(s).")
        st.rerun()

    if sim.pending_decisions:
        st.markdown(f"##### Pending Recommendations Awaiting Approval ({len(sim.pending_decisions)})")
        for dec in list(sim.pending_decisions):
            _render_decision_card(dec, show_approval_buttons=True, key_prefix="deploy")

    st.markdown(f"##### Executed & Historical Decisions ({len(sim.decisions)})")
    if sim.decisions:
        export_json = json.dumps(get_deployment_results(sim.decisions), indent=2)
        st.download_button(
            "📥 Export Deployment Results JSON (Integration Format)",
            data=export_json,
            file_name="deployment_results.json",
            mime="application/json",
        )
        for dec in reversed(sim.decisions[-12:]):
            _render_decision_card(dec, show_approval_buttons=False, key_prefix="deploy_hist")
    else:
        st.info("No decisions executed yet. Click one of the deployment buttons above to generate explainable recommendations.")

# ---------------------------------------------------------------------------
# E. RESOURCE MONITORING
# ---------------------------------------------------------------------------

with tab_res:
    st.markdown("#### Resource Monitoring, Alerts & Replenishment")
    fleet_sum = sim.resource_manager.get_fleet_summary(sim.agents)
    r1, r2, r3, r4 = st.columns(4)
    r1.markdown(_kpi_card("Fleet Water", f"{fleet_sum['water_pct']:.1f}%", "kpi-blue", f"{fleet_sum['water_remaining_l']:.0f} / {fleet_sum['water_capacity_l']:.0f} L"), unsafe_allow_html=True)
    r2.markdown(_kpi_card("Fleet Fuel", f"{fleet_sum['fuel_pct']:.1f}%", "kpi-orange", f"{fleet_sum['fuel_remaining_l']:.1f} / {fleet_sum['fuel_capacity_l']:.0f} L"), unsafe_allow_html=True)
    r3.markdown(_kpi_card("Avg Drone Battery", f"{fleet_sum['avg_drone_battery_pct']:.1f}%", "kpi-green", "across UAV units"), unsafe_allow_html=True)
    r4.markdown(_kpi_card("Low-Resource Alerts", fleet_sum["alerts_count"], "kpi-red" if fleet_sum["alerts_count"] else "kpi-green", f"Warn <= {sim.config.low_resource_warning_pct:.0f}%"), unsafe_allow_html=True)

    # Interactive bar charts of Water / Fuel / Battery %
    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        w_agents = [a for a in sim.agents if a.uses_water]
        fig_w = go.Figure(go.Bar(
            x=[a.agent_id for a in w_agents],
            y=[a.resource_percentage("water") or 0 for a in w_agents],
            marker_color=["#ef4444" if (a.resource_percentage("water") or 0) <= 25 else "#38bdf8" for a in w_agents],
        ))
        fig_w.update_layout(title="Water Remaining (%)", yaxis_range=[0, 105], paper_bgcolor="#0f172a", plot_bgcolor="#111c33", font=dict(color="#cbd5e1"), height=280, margin=dict(l=35, r=10, t=42, b=35))
        st.plotly_chart(fig_w, width="stretch")
    with rc2:
        f_agents = [a for a in sim.agents if a.uses_fuel]
        fig_f = go.Figure(go.Bar(
            x=[a.agent_id for a in f_agents],
            y=[a.resource_percentage("fuel") or 0 for a in f_agents],
            marker_color=["#ef4444" if (a.resource_percentage("fuel") or 0) <= 25 else "#f59e0b" for a in f_agents],
        ))
        fig_f.update_layout(title="Fuel Remaining (%)", yaxis_range=[0, 105], paper_bgcolor="#0f172a", plot_bgcolor="#111c33", font=dict(color="#cbd5e1"), height=280, margin=dict(l=35, r=10, t=42, b=35))
        st.plotly_chart(fig_f, width="stretch")
    with rc3:
        b_agents = [a for a in sim.agents if a.uses_battery]
        fig_b = go.Figure(go.Bar(
            x=[a.agent_id for a in b_agents],
            y=[a.resource_percentage("battery") or 0 for a in b_agents],
            marker_color=["#ef4444" if (a.resource_percentage("battery") or 0) <= 25 else "#22c55e" for a in b_agents],
        ))
        fig_b.update_layout(title="Drone Battery (%)", yaxis_range=[0, 105], paper_bgcolor="#0f172a", plot_bgcolor="#111c33", font=dict(color="#cbd5e1"), height=280, margin=dict(l=35, r=10, t=42, b=35))
        st.plotly_chart(fig_b, width="stretch")

    st.markdown("#### Active Low-Resource Alerts")
    alerts = sim.resource_manager.check_low_resource_alerts(sim.agents)
    if alerts:
        for alt in alerts:
            if alt.level == "critical":
                st.error(f"🚨 {alt.message}")
            else:
                st.warning(f"⚠️ {alt.message}")
    else:
        st.success("✅ No low-resource alerts active.")

    st.markdown("#### Depot Replenishment Actions")
    rep1, rep2, rep3, rep4, rep5 = st.columns([2, 1, 1, 1, 1.2])
    target_agent_id = rep1.selectbox("Select Agent", [a.agent_id for a in sim.agents], key="res_agent_sel")
    target_agent = sim.get_agent(target_agent_id)
    if rep2.button("💧 Refill Water", width="stretch") and target_agent:
        added = sim.resource_manager.refill_water(target_agent)
        sim.log("resource", f"Manual refill: +{added:.0f} L water for {target_agent.agent_id}.", agent_id=target_agent.agent_id)
        st.session_state.last_feedback = ("success", f"Added {added:.0f} L water to {target_agent.agent_id}.")
        st.rerun()
    if rep3.button("⛽ Refuel", width="stretch") and target_agent:
        added = sim.resource_manager.refuel(target_agent)
        sim.log("resource", f"Manual refuel: +{added:.1f} L fuel for {target_agent.agent_id}.", agent_id=target_agent.agent_id)
        st.session_state.last_feedback = ("success", f"Added {added:.1f} L fuel to {target_agent.agent_id}.")
        st.rerun()
    if rep4.button("🔋 Recharge", width="stretch") and target_agent:
        added = sim.resource_manager.recharge_battery(target_agent)
        sim.log("resource", f"Manual recharge: +{added:.1f}% battery for {target_agent.agent_id}.", agent_id=target_agent.agent_id)
        st.session_state.last_feedback = ("success", f"Recharged {target_agent.agent_id} by {added:.1f}%.")
        st.rerun()
    if rep5.button("✨ Replenish All Fleet", width="stretch"):
        for ag in sim.agents:
            sim.resource_manager.replenish_all(ag, reason="commander_fleet_replenish")
        sim.log("resource", "Commander replenished all fleet water, fuel, and batteries.")
        st.session_state.last_feedback = ("success", "Entire fleet replenished to 100%.")
        st.rerun()

    st.markdown("#### Resource Transaction History")
    hist_df = sim.resource_manager.get_history_df()
    if not hist_df.empty:
        st.dataframe(hist_df.iloc[::-1].head(40), width="stretch", hide_index=True)
    else:
        st.caption("No resource consumption or replenishment events recorded yet.")

# ---------------------------------------------------------------------------
# F. STRATEGY COMPARISON
# ---------------------------------------------------------------------------

with tab_comp:
    st.markdown("#### Strategy Benchmark: Random vs Nearest vs Optimized")
    st.caption("Runs all three strategies on IDENTICAL initial fires, IDENTICAL agent resources, and reproducible seeds. All numbers come from actual simulation runs.")

    sc1, sc2, sc3, sc4 = st.columns([2, 1, 1, 1.3])
    comp_scenario = sc1.selectbox("Benchmark Scenario", SCENARIO_OPTIONS, key="comp_scen")
    comp_steps = sc2.number_input("Max Steps (5m each)", min_value=20, max_value=200, value=80, step=10)
    comp_seeds_n = sc3.selectbox("Reproducible Seeds", [1, 3, 5], index=1)
    save_artifacts = sc4.checkbox("Save charts/CSV to outputs/", value=True)
    comp_support = st.checkbox(
        "Include Bulldozers & Drones in Optimized strategy (uncheck for primary-suppression-only apples-to-apples comparison)",
        value=True,
        key="comp_support_roles",
    )

    if st.button("🏁 Run Strategy Comparison", type="primary"):
        seeds_tuple = tuple(42 + i * 7 for i in range(int(comp_seeds_n)))
        with st.spinner("Running actual simulations for Random, Nearest, and Optimized..."):
            comp_res = compare_strategies(
                scenario_name=comp_scenario,
                seeds=seeds_tuple,
                max_steps=int(comp_steps),
                step_minutes=5.0,
                weights=sim.weights,
                assign_support_roles=bool(comp_support),
                save_outputs=save_artifacts,
                output_dir=DEFAULT_OUTPUTS_DIR,
            )
            st.session_state.comparison_result = comp_res
            st.session_state.last_feedback = ("success", f"Completed {len(comp_res['runs_records'])} simulation runs across 3 strategies.")
            st.rerun()

    comp_res = st.session_state.comparison_result
    if comp_res is not None:
        summary_df = comp_res["summary_df"]
        timeline_df = comp_res["timeline_df"]
        st.dataframe(summary_df, width="stretch", hide_index=True)

        p1, p2 = st.columns(2)
        p1.plotly_chart(build_response_time_chart(summary_df), width="stretch")
        p2.plotly_chart(build_containment_timeline_chart(timeline_df), width="stretch")
        st.plotly_chart(build_resource_consumption_chart(summary_df), width="stretch")
        st.plotly_chart(build_utilization_containment_chart(summary_df), width="stretch")
        st.caption(f"Seeds: {comp_res['metadata']['seeds']} | Weights: {comp_res['metadata']['weights']} | {comp_res['metadata']['disclaimer']}")
    else:
        st.info("Click **Run Strategy Comparison** above to execute fair head-to-head simulations.")

# ---------------------------------------------------------------------------
# G. SIMULATION CONTROL & DYNAMIC EVENT INJECTION
# ---------------------------------------------------------------------------

with tab_sim:
    st.markdown("#### Simulation Control & Dynamic Reallocation Lab")
    s1, s2, s3, s4, s5 = st.columns(5)
    if s1.button("▶ Auto-Deploy & Start", width="stretch"):
        sim.resume()
        sim.auto_deploy = True
        sim.dispatch_unserved_fires(strategy=sim.strategy, apply_immediately=True)
        sim.step(5.0)
        st.rerun()
    if s2.button("⏭ Advance 1 Step", width="stretch"):
        sim.step(5.0)
        st.rerun()
    if s3.button("⏩ Advance 10 Steps", width="stretch"):
        sim.run_steps(10)
        st.rerun()
    if s4.button("⏸ Pause" if not sim.paused else "▶ Resume", width="stretch", key="sim_toggle"):
        if sim.paused:
            sim.resume()
        else:
            sim.pause()
        st.rerun()
    if s5.button("🔄 Reset Scenario", width="stretch", key="sim_reset"):
        sim.reset(selected_scenario)
        st.rerun()

    st.divider()
    st.markdown("#### Inject Dynamic Events (Triggers Reassessment)")
    e1, e2 = st.columns(2)
    with e1:
        with st.form("inject_fire_form"):
            st.markdown("**Spawn New Fire**")
            nf_id = st.text_input("Fire ID", value=f"F{len(sim.fires) + 1:02d}")
            c_lat, c_lon = st.columns(2)
            nf_lat = c_lat.number_input("Latitude", value=11.4420, format="%.4f")
            nf_lon = c_lon.number_input("Longitude", value=76.6720, format="%.4f")
            c_sev, c_acc = st.columns(2)
            nf_sev = c_sev.selectbox("Severity", ["critical", "high", "moderate", "low"])
            nf_acc = c_acc.selectbox("Accessibility", ["none", "poor", "moderate", "good"])
            nf_int = st.slider("Fire Intensity", 10.0, 100.0, 88.0)
            if st.form_submit_button("🔥 Inject Fire & Reassess"):
                sim.inject_new_fire(
                    {
                        "fire_id": nf_id,
                        "latitude": nf_lat,
                        "longitude": nf_lon,
                        "severity": nf_sev,
                        "fire_intensity": nf_int,
                        "fire_area": 22.0,
                        "spread_rate": 2.6,
                        "wind_speed": 30.0,
                        "wind_direction": "NE",
                        "accessibility": nf_acc,
                        "terrain_type": "air_only" if nf_acc == "none" else ("steep_ridge" if nf_acc == "poor" else "mixed_forest"),
                        "notes": "SIMULATED: Dynamically injected fire event",
                    }
                )
                st.session_state.last_feedback = ("warning", f"Injected fire {nf_id} and queued reassessment recommendations.")
                st.rerun()

    with e2:
        with st.form("wind_shift_form"):
            st.markdown("**Shift Wind Conditions**")
            w_spd = st.slider("New Wind Speed (km/h)", 0.0, 80.0, 42.0)
            w_dir = st.selectbox("Wind Direction", ["N", "NE", "E", "SE", "S", "SW", "W", "NW"], index=1)
            if st.form_submit_button("💨 Update Wind & Reassess"):
                sim.update_wind(w_spd, w_dir)
                st.session_state.last_feedback = ("warning", f"Wind updated to {w_spd:.0f} km/h {w_dir}.")
                st.rerun()

        with st.form("escalate_form"):
            st.markdown("**Escalate Fire / Fault Agent**")
            esc_fire = st.selectbox("Escalate Fire", [f.fire_id for f in sim.fires])
            if st.form_submit_button("⚠ Escalate Fire to CRITICAL"):
                ok, msg = sim.escalate_fire(esc_fire, "critical", 20.0)
                st.session_state.last_feedback = ("warning" if ok else "error", msg)
                st.rerun()

        off_agent = st.selectbox("Mark Agent Unavailable", [a.agent_id for a in sim.agents], key="fault_ag")
        if st.button("🛠️ Trigger Mechanical Fault", width="stretch"):
            ok, msg = sim.set_agent_unavailable(off_agent, "Simulated fault")
            st.session_state.last_feedback = ("warning" if ok else "error", msg)
            st.rerun()

# ---------------------------------------------------------------------------
# H. INCIDENT COMMANDER (HUMAN-IN-THE-LOOP)
# ---------------------------------------------------------------------------

with tab_cmd:
    st.markdown("#### Incident Commander Control Panel")
    hc1, hc2, hc3 = st.columns(3)
    if hc1.button("🔄 Request Optimizer Reassessment", width="stretch"):
        recs = sim.request_reassessment("commander_manual_check")
        st.session_state.last_feedback = ("info", f"Reassessment complete: {len(recs)} recommendation(s).")
        st.rerun()
    if hc2.button("⏸ Pause Operations" if not sim.paused else "▶ Resume Operations", width="stretch", key="cmd_pause"):
        if sim.paused:
            sim.resume()
        else:
            sim.pause()
        st.rerun()
    if hc3.button("✅ Approve All Pending", width="stretch"):
        ok_n = 0
        for d in list(sim.pending_decisions):
            ok, _ = sim.approve_decision(d.decision_id)
            if ok:
                ok_n += 1
        st.session_state.last_feedback = ("success", f"Approved {ok_n} pending decision(s).")
        st.rerun()

    if sim.pending_decisions:
        st.markdown(f"##### Pending Deployment Approvals ({len(sim.pending_decisions)})")
        for dec in list(sim.pending_decisions):
            _render_decision_card(dec, show_approval_buttons=True, key_prefix="cmd")

    st.markdown("##### Dynamic Reallocation Recommendations")
    if sim.reallocation_queue:
        for r in sim.reallocation_queue:
            col_txt, col_btn = st.columns([4, 1])
            badge_color = "#f97316" if r.should_interrupt else ("#38bdf8" if r.action == "dispatch_reserve" else "#22c55e")
            col_txt.markdown(
                f"<div class='decision-card' style='border-left-color:{badge_color};'>"
                f"<b>{r.recommendation_id}</b> · <code>{r.action.upper()}</code> · Agent <b>{r.agent_id}</b> "
                f"({r.current_fire_id or 'IDLE'} → {r.proposed_fire_id or 'BASE'}) · Trigger: <code>{r.trigger_reason}</code><br>"
                f"<span style='font-size:0.84rem;'>{r.explanation}</span></div>",
                unsafe_allow_html=True,
            )
            if r.status == "pending_approval":
                if col_btn.button("Apply", key=f"rea_{r.recommendation_id}", width="stretch"):
                    ok, msg = sim.apply_reallocation(r.recommendation_id)
                    st.session_state.last_feedback = ("success" if ok else "error", msg)
                    st.rerun()
            else:
                col_btn.caption(f"Status: {r.status}")
    else:
        st.caption("No reallocation recommendations queued. Inject an event or click **Request Optimizer Reassessment**.")

    st.markdown("##### Manual Agent Assignment (Safety-Checked Override)")
    with st.form("manual_assign_form"):
        mc1, mc2, mc3 = st.columns(3)
        m_agent = mc1.selectbox("Agent", [a.agent_id for a in sim.agents])
        m_fire = mc2.selectbox("Target Fire", [f.fire_id for f in sim.fires if f.is_active] or [f.fire_id for f in sim.fires])
        m_note = mc3.text_input("Commander Note", value="Manual tactical override")
        if st.form_submit_button("🛡️ Execute Manual Assignment"):
            ok, msg = sim.manual_assign(m_agent, m_fire, operator_note=m_note)
            st.session_state.last_feedback = ("success" if ok else "error", msg)
            st.rerun()

    st.markdown("##### Mission Audit History (Includes Manual Overrides)")
    if sim.mission_log:
        log_df = pd.DataFrame([e.to_dict() for e in reversed(sim.mission_log[-50:])])
        st.dataframe(
            log_df[["sim_time_min", "category", "fire_id", "agent_id", "is_manual_override", "message"]],
            width="stretch",
            hide_index=True,
        )
