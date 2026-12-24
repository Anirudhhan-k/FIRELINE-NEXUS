"""Strategy comparison benchmark & charting module for THE FIRELINE - Member 4.

Runs Random Eligible, Nearest Eligible, and Intelligent Optimized deployment
strategies on identical initial fire scenarios and identical agent fleets with
reproducible random seeds. No metrics are fabricated — every value comes from
actual discrete-time simulation runs.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from agents import BaseAgent, create_agents
from models import FireIncident, OptimizationWeights, SimulationConfig, fire_from_dict
from simulation_engine import WildfireCoordinationSimulator, build_scenario_fires

STRATEGIES = ("random", "nearest", "optimized")
STRATEGY_LABELS = {
    "random": "Random Eligible",
    "nearest": "Nearest Eligible",
    "optimized": "Optimized (Weighted)",
}
STRATEGY_COLORS = {
    "Random Eligible": "#94a3b8",
    "Nearest Eligible": "#f59e0b",
    "Optimized (Weighted)": "#22c55e",
}

DEFAULT_OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"


# ---------------------------------------------------------------------------
# Public Benchmark Entry Point
# ---------------------------------------------------------------------------


def compare_strategies(
    fires: Optional[Sequence[Union[FireIncident, Mapping[str, Any]]]] = None,
    agents: Optional[Sequence[BaseAgent]] = None,
    scenario_name: str = "Standard Multi-Fire",
    seeds: Sequence[int] = (42,),
    max_steps: int = 80,
    step_minutes: float = 5.0,
    weights: Optional[OptimizationWeights] = None,
    config: Optional[SimulationConfig] = None,
    assign_support_roles: bool = True,
    save_outputs: bool = False,
    output_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Compare Random, Nearest, and Optimized deployment on equivalent scenarios.

    Returns a dictionary containing:
        - ``summary_df``: aggregated metrics per strategy (Pandas DataFrame)
        - ``summary_records``: JSON-serializable list of dicts
        - ``runs_records``: every individual (strategy, seed) simulation result
        - ``timeline_df``: averaged per-step containment/resource curves
        - ``metadata``: seeds, scenario, weights, and explicit simulation disclaimer
    """
    base_cfg = copy.deepcopy(config) if config is not None else SimulationConfig()
    base_cfg.step_minutes = float(step_minutes)
    opt_weights = (weights or OptimizationWeights()).normalized()

    if fires is None:
        base_fires = build_scenario_fires(scenario_name)
    else:
        base_fires = [
            copy.deepcopy(f) if isinstance(f, FireIncident) else fire_from_dict(f, is_simulated=False)
            for f in fires
        ]

    base_agents = [a.clone() for a in agents] if agents is not None else create_agents()

    runs_records: List[Dict[str, Any]] = []
    timeline_rows: List[Dict[str, Any]] = []

    for strategy in STRATEGIES:
        for seed in seeds:
            sim = WildfireCoordinationSimulator(
                fires=[copy.deepcopy(f) for f in base_fires],
                agents=[a.clone() for a in base_agents],
                strategy=strategy,
                weights=opt_weights,
                config=copy.deepcopy(base_cfg),
                seed=int(seed),
                auto_deploy=True,
                assign_support_roles=(assign_support_roles if strategy == "optimized" else False),
                scenario_name=scenario_name,
            )
            sim.run_steps(max_steps)
            metrics = sim.get_metrics()
            metrics["seed"] = int(seed)
            metrics["strategy_label"] = STRATEGY_LABELS[strategy]
            metrics["unassigned_active_fires"] = sum(
                1
                for f in sim.fires
                if f.is_active and not any(a.assigned_fire_id == f.fire_id for a in sim.agents)
            )
            runs_records.append(metrics)

            for pt in sim.timeline:
                row = dict(pt)
                row["strategy"] = strategy
                row["strategy_label"] = STRATEGY_LABELS[strategy]
                row["seed"] = int(seed)
                timeline_rows.append(row)

    runs_df = pd.DataFrame(runs_records)
    raw_timeline_df = pd.DataFrame(timeline_rows)

    def _safe_mean(series: pd.Series) -> Optional[float]:
        valid = series.dropna()
        return round(float(valid.mean()), 2) if len(valid) > 0 else None

    summary_records: List[Dict[str, Any]] = []
    for strategy in STRATEGIES:
        sub = runs_df[runs_df["strategy"] == strategy]
        summary_records.append(
            {
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS[strategy],
                "avg_response_time_min": _safe_mean(sub["avg_response_time_min"]),
                "high_risk_avg_response_min": _safe_mean(sub["high_risk_avg_response_min"]),
                "avg_containment_time_min": _safe_mean(sub["avg_containment_time_min"]),
                "fires_contained": _safe_mean(sub["contained_fires"]),
                "total_fires": int(sub["total_fires"].iloc[0]),
                "containment_rate_pct": _safe_mean(sub["containment_rate_pct"]),
                "avg_containment_pct": _safe_mean(sub["avg_containment_pct"]),
                "high_risk_contained": _safe_mean(sub["high_risk_contained"]),
                "high_risk_total": int(sub["high_risk_total"].iloc[0]),
                "total_water_consumed_l": _safe_mean(sub["total_water_consumed_l"]),
                "total_fuel_consumed_l": _safe_mean(sub["total_fuel_consumed_l"]),
                "total_battery_consumed_pct": _safe_mean(sub["total_battery_consumed_pct"]),
                "resource_utilization_pct": _safe_mean(sub["resource_utilization_pct"]),
                "unassigned_active_fires": _safe_mean(sub["unassigned_active_fires"]),
            }
        )

    summary_df = pd.DataFrame(summary_records)
    timeline_df = (
        raw_timeline_df.groupby(["strategy", "strategy_label", "elapsed_min"], as_index=False)
        .agg(
            avg_containment_pct=("avg_containment_pct", "mean"),
            contained_fires=("contained_fires", "mean"),
            active_fires=("active_fires", "mean"),
            total_water_consumed_l=("total_water_consumed_l", "mean"),
            total_fuel_consumed_l=("total_fuel_consumed_l", "mean"),
            total_battery_consumed_pct=("total_battery_consumed_pct", "mean"),
        )
    )

    result = {
        "summary_df": summary_df,
        "summary_records": summary_records,
        "runs_records": runs_records,
        "timeline_df": timeline_df,
        "metadata": {
            "scenario_name": scenario_name,
            "seeds": [int(s) for s in seeds],
            "max_steps": int(max_steps),
            "step_minutes": float(step_minutes),
            "weights": opt_weights.to_dict(),
            "assign_support_roles_for_optimized": bool(assign_support_roles),
            "disclaimer": (
                "Results are computed from a simplified rule-based coordination simulation, "
                "not a validated physical wildfire model. No performance gains are fabricated."
            ),
        },
    }

    if save_outputs:
        target_dir = Path(output_dir) if output_dir is not None else DEFAULT_OUTPUTS_DIR
        target_dir.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(target_dir / "strategy_comparison_summary.csv", index=False)
        timeline_df.to_csv(target_dir / "strategy_comparison_timeline.csv", index=False)
        with (target_dir / "strategy_comparison_report.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "metadata": result["metadata"],
                    "summary": summary_records,
                    "runs": runs_records,
                },
                fh,
                indent=2,
            )
        save_matplotlib_comparison_figure(summary_df, target_dir / "strategy_comparison_chart.png")

    return result


# ---------------------------------------------------------------------------
# Plotly Interactive Charts (Dark Command-Centre Theme)
# ---------------------------------------------------------------------------


def _dark_layout(fig: go.Figure, title: str, yaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#f1f5f9")),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#111c33",
        font=dict(color="#cbd5e1", size=12),
        xaxis=dict(gridcolor="#1e293b", linecolor="#334155"),
        yaxis=dict(title=yaxis_title, gridcolor="#1e293b", linecolor="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        margin=dict(l=45, r=20, t=58, b=42),
    )
    return fig


def build_response_time_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing overall and high-risk average response times."""
    labels = summary_df["strategy_label"].tolist()
    overall = [v if v is not None else 0.0 for v in summary_df["avg_response_time_min"].tolist()]
    high_risk = [v if v is not None else 0.0 for v in summary_df["high_risk_avg_response_min"].tolist()]

    fig = go.Figure(
        data=[
            go.Bar(
                name="Overall Avg Response (min)",
                x=labels,
                y=overall,
                marker_color="#38bdf8",
                text=[f"{v:.1f} m" for v in overall],
                textposition="outside",
            ),
            go.Bar(
                name="High-Risk Avg Response (min)",
                x=labels,
                y=high_risk,
                marker_color="#f97316",
                text=[f"{v:.1f} m" for v in high_risk],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    return _dark_layout(fig, "Average Response Time (Lower Is Better)", "Minutes")


def build_containment_timeline_chart(timeline_df: pd.DataFrame) -> go.Figure:
    """Line chart tracking average fire containment % over simulation time."""
    fig = go.Figure()
    for label in STRATEGY_LABELS.values():
        sub = timeline_df[timeline_df["strategy_label"] == label]
        if sub.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=sub["elapsed_min"],
                y=sub["avg_containment_pct"],
                mode="lines",
                name=label,
                line=dict(width=3, color=STRATEGY_COLORS.get(label, "#60a5fa")),
            )
        )
    fig.update_layout(xaxis_title="Simulation Time (minutes)")
    return _dark_layout(fig, "Containment Progress Over Time", "Avg Containment (%)")


def build_resource_consumption_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Subplots showing actual water (L), fuel (L), and battery (%) consumed."""
    labels = summary_df["strategy_label"].tolist()
    colors = [STRATEGY_COLORS.get(lbl, "#60a5fa") for lbl in labels]

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Water Consumed (L)", "Fuel Consumed (L)", "Drone Battery Used (%)"),
    )
    fig.add_trace(
        go.Bar(x=labels, y=summary_df["total_water_consumed_l"].fillna(0), marker_color=colors, showlegend=False),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=labels, y=summary_df["total_fuel_consumed_l"].fillna(0), marker_color=colors, showlegend=False),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Bar(x=labels, y=summary_df["total_battery_consumed_pct"].fillna(0), marker_color=colors, showlegend=False),
        row=1,
        col=3,
    )
    fig.update_layout(
        title=dict(text="Total Resource Consumption by Strategy", font=dict(size=15, color="#f1f5f9")),
        paper_bgcolor="#0f172a",
        plot_bgcolor="#111c33",
        font=dict(color="#cbd5e1", size=11),
        margin=dict(l=40, r=20, t=65, b=45),
        height=370,
    )
    fig.update_xaxes(gridcolor="#1e293b")
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


def build_utilization_containment_chart(summary_df: pd.DataFrame) -> go.Figure:
    """Grouped bar comparing containment rate, high-risk fires contained %, and fleet utilization."""
    labels = summary_df["strategy_label"].tolist()
    hr_pct = [
        round((row["high_risk_contained"] / max(1, row["high_risk_total"])) * 100.0, 1)
        if row["high_risk_contained"] is not None
        else 0.0
        for _, row in summary_df.iterrows()
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Containment Rate (%)",
                x=labels,
                y=summary_df["containment_rate_pct"].fillna(0),
                marker_color="#22c55e",
            ),
            go.Bar(
                name="High-Risk Fires Contained (%)",
                x=labels,
                y=hr_pct,
                marker_color="#ef4444",
            ),
            go.Bar(
                name="Fleet Utilization (%)",
                x=labels,
                y=summary_df["resource_utilization_pct"].fillna(0),
                marker_color="#8b5cf6",
            ),
        ]
    )
    fig.update_layout(barmode="group")
    return _dark_layout(fig, "Containment & Fleet Utilization Comparison", "Percentage (%)")


# ---------------------------------------------------------------------------
# Matplotlib Static Summary Export (Academic Report / Documentation Ready)
# ---------------------------------------------------------------------------


def save_matplotlib_comparison_figure(summary_df: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """Save a crisp 2x2 Matplotlib summary figure for inclusion in project reports."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    labels = summary_df["strategy_label"].tolist()
    x = np.arange(len(labels))
    colors = ["#94a3b8", "#f59e0b", "#22c55e"][: len(labels)]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="#0a1120")
    for ax in axes.ravel():
        ax.set_facecolor("#111c33")
        ax.tick_params(colors="#cbd5e1", labelsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#334155")
        ax.spines["bottom"].set_color("#334155")
        ax.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.7)

    # Panel 1: Response time
    w = 0.35
    ov = summary_df["avg_response_time_min"].fillna(0).values
    hr = summary_df["high_risk_avg_response_min"].fillna(0).values
    axes[0, 0].bar(x - w / 2, ov, w, label="Overall", color="#38bdf8")
    axes[0, 0].bar(x + w / 2, hr, w, label="High-Risk", color="#f97316")
    axes[0, 0].set_title("Avg Response Time (min)", color="#f1f5f9", fontsize=11, fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(labels)
    axes[0, 0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Panel 2: Containment Rate
    axes[0, 1].bar(x, summary_df["containment_rate_pct"].fillna(0).values, color=colors)
    axes[0, 1].set_title("Containment Rate (%)", color="#f1f5f9", fontsize=11, fontweight="bold")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(labels)
    axes[0, 1].set_ylim(0, 108)

    # Panel 3: Water & Fuel
    axes[1, 0].bar(x - w / 2, summary_df["total_water_consumed_l"].fillna(0).values, w, label="Water (L)", color="#0ea5e9")
    axes[1, 0].bar(x + w / 2, summary_df["total_fuel_consumed_l"].fillna(0).values, w, label="Fuel (L)", color="#f59e0b")
    axes[1, 0].set_title("Water & Fuel Consumed", color="#f1f5f9", fontsize=11, fontweight="bold")
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(labels)
    axes[1, 0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Panel 4: Fleet Utilization
    axes[1, 1].bar(x, summary_df["resource_utilization_pct"].fillna(0).values, color=colors)
    axes[1, 1].set_title("Fleet Resource Utilization (%)", color="#f1f5f9", fontsize=11, fontweight="bold")
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_ylim(0, 108)

    fig.suptitle(
        "THE FIRELINE (Member 4) — Deployment Strategy Comparison (Simulated Runs)",
        color="#f8fafc",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
