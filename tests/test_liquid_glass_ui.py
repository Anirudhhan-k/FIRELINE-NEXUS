"""Tests for the LiquidGlass UI component, Nexus theme, and AppTest route smoke checks."""

from __future__ import annotations

from pathlib import Path
import sys

APP_DIR = Path(__file__).resolve().parents[1] / "app"
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from liquid_glass import (
    LiquidGlass,
    build_liquid_glass_css,
    build_liquid_glass_runtime_html,
    build_svg_filter_markup,
)
from nexus_theme import build_nexus_css


def test_liquid_glass_unique_ids_and_svg_filter_spec() -> None:
    a = LiquidGlass(title="Alpha", body_html="One", variant="fire")
    b = LiquidGlass(title="Beta", body_html="Two", variant="prediction", negate=True)
    assert a.filter_id != b.filter_id

    html_a = a.render_html()
    html_b = b.render_html()
    assert f'data-lg-id="{a.filter_id}"' in html_a
    assert f'data-lg-scale="70"' in html_a
    assert 'data-lg-edge="28"' in html_a
    assert 'lg-readability-scrim' in html_a
    assert f'data-lg-scale="-70"' in html_b

    svg = build_svg_filter_markup(a.filter_id, edge=28, scale=70)
    assert f'<filter id="{a.filter_id}"' in svg
    assert "<feImage" in svg
    assert "<feDisplacementMap" in svg
    assert 'scale="70"' in svg
    assert "%23808080" in svg


def test_liquid_glass_runtime_and_css_fallbacks() -> None:
    runtime = build_liquid_glass_runtime_html()
    assert "ResizeObserver" in runtime
    assert "#808080" in runtime
    assert "#000000" in runtime
    assert "feImage" in runtime
    assert "feDisplacementMap" in runtime

    css = build_nexus_css()
    assert "border-radius: 24px" in css
    assert "rgba(255, 255, 255, 0.22)" in css
    assert "blur(9px) saturate(165%) brightness(1.04)" in css
    assert "blur(9px) saturate(180%)" in css
    assert ".liquid-glass .liquid-glass" in css

    from fire_glass import build_fire_glass_html

    fg_html = build_fire_glass_html()
    assert 'class="fx"' in fg_html
    assert "isolation: isolate" in fg_html
    assert "pointer-events: none" in fg_html
    assert "rgba(255,255,255,.18)" in fg_html.replace(" ", "")
    assert "blur(7px) saturate(190%)" in fg_html
    assert "prefers-reduced-motion: reduce" in fg_html
    assert "prefers-reduced-transparency: reduce" in fg_html
    assert "backdrop-filter: none !important" in css
    assert "prefers-reduced-motion: reduce" in css
    assert "prefers-reduced-transparency: reduce" in css
    assert ":focus-visible" in css
    assert "padding: 4.5rem 1.5rem 2.5rem 1.5rem !important" in css
    for token in ("#FBF8F4", "#EAF4FE", "#0A1020", "#E8590C", "#D92D3A", "#087F9C"):
        assert token in css


def test_plotly_predicted_dashed_cyan_and_observed_solid() -> None:
    import plotly.graph_objects as go
    from theme import NEXUS_DESIGN_TOKENS, apply_nexus_plotly_theme

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[1, 2], y=[3, 4], name="Observed Area"))
    fig.add_trace(go.Scatter(x=[1, 2], y=[4, 6], name="Predicted Spread"))
    apply_nexus_plotly_theme(fig)

    assert fig.data[0].line.dash == "solid"
    assert fig.data[1].line.dash == "dash"
    assert fig.data[1].line.color == NEXUS_DESIGN_TOKENS["predict"]
