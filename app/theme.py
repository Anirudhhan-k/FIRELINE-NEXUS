"""Centralized System / Light / Dark design-token theme system for THE FIRELINE."""

from __future__ import annotations

from typing import Literal

ThemeMode = Literal["dark", "light"]
ThemeChoice = Literal["system", "light", "dark"]

NEXUS_DESIGN_TOKENS: dict[str, str] = {
    "base_warm": "#FBF8F4",
    "base_sky": "#EAF4FE",
    "surface_solid": "#F4F8FE",
    "text": "#0A1020",
    "muted": "#3E4C63",
    "fire": "#E8590C",
    "amber": "#D97706",
    "danger": "#D92D3A",
    "predict": "#087F9C",
    "safe": "#12805C",
}

THEME_TOKENS: dict[ThemeMode, dict[str, str]] = {
    "dark": {
        "bg_primary": "#080D14",
        "bg_secondary": "#0E1623",
        "bg_surface": "#121F30",
        "text_primary": "#F8FAFC",
        "text_secondary": "#CBD5E1",
        "text_muted": "#94A3B8",
        "nav_active": "#FFFFFF",
        "nav_inactive": "#CBD5E1",
        "accent_primary": "#22D3EE",
        "border_color": "#263D56",
        "card_background": "rgba(18, 31, 48, 0.90)",
        "input_background": "#102133",
        "input_text": "#F8FAFC",
        "overlay_background": "rgba(7, 21, 30, 0.92)",
        "overlay_text": "#F8FAFC",
        "success-color": "#3FB950",
        "success_color": "#3FB950",
        "warning_color": "#F0883E",
        "danger_color": "#F85149",
        "banner_gradient": "linear-gradient(105deg, #10283d, #152033 58%, #241b22)",
        "app_background": "radial-gradient(circle at 20% 0%, #17263c 0%, #0b111a 42%, #080d14 100%)",
        "shadow": "0 10px 28px rgba(0, 0, 0, 0.35)",
        "plotly_template": "plotly_dark",
        "plotly_bg": "rgba(18, 31, 48, 0.55)",
        "geo_land": "#1b222c",
    },
    "light": {
        "bg_primary": "#F4F7FB",
        "bg_secondary": "#EAF0F7",
        "bg_surface": "#FFFFFF",
        "text_primary": "#172033",
        "text_secondary": "#334155",
        "text_muted": "#64748B",
        "nav_active": "#087EBA",
        "nav_inactive": "#334155",
        "accent_primary": "#087EBA",
        "border_color": "#D9E1EC",
        "card_background": "#FFFFFF",
        "input_background": "#FFFFFF",
        "input_text": "#172033",
        "overlay_background": "rgba(255, 255, 255, 0.95)",
        "overlay_text": "#172033",
        "success_color": "#15803D",
        "warning_color": "#C2410C",
        "danger_color": "#B91C1C",
        "banner_gradient": "linear-gradient(105deg, #FFFFFF 0%, #EDF4FB 60%, #F7FAFD 100%)",
        "app_background": "#F4F7FB",
        "shadow": "0 4px 16px rgba(23, 32, 51, 0.08)",
        "plotly_template": "plotly_white",
        "plotly_bg": "#FFFFFF",
        "geo_land": "#E6EDF5",
    },
}


def normalize_theme(choice: str | None) -> ThemeMode:
    val = (choice or "dark").strip().lower()
    if val in ("light", "light mode"):
        return "light"
    return "dark"


def normalize_theme_choice(choice: str | None) -> ThemeChoice:
    val = (choice or "dark").strip().lower()
    if val in ("light", "light mode"):
        return "light"
    if val == "system":
        return "system"
    return "dark"


def get_tokens(theme: ThemeMode) -> dict[str, str]:
    return THEME_TOKENS[normalize_theme(theme)]


def _css_vars_block(t: dict[str, str], scheme: ThemeMode) -> str:
    return (
        f"--bg-primary: {t['bg_primary']};"
        f"--bg-secondary: {t['bg_secondary']};"
        f"--bg-surface: {t['bg_surface']};"
        f"--text-primary: {t['text_primary']};"
        f"--text-secondary: {t['text_secondary']};"
        f"--text-muted: {t['text_muted']};"
        f"--nav-active: {t['nav_active']};"
        f"--nav-inactive: {t['nav_inactive']};"
        f"--accent-primary: {t['accent_primary']};"
        f"--border-color: {t['border_color']};"
        f"--card-background: {t['card_background']};"
        f"--input-background: {t['input_background']};"
        f"--input-text: {t['input_text']};"
        f"--overlay-background: {t['overlay_background']};"
        f"--overlay-text: {t['overlay_text']};"
        f"--success-color: {t['success_color']};"
        f"--warning-color: {t['warning_color']};"
        f"--danger-color: {t['danger_color']};"
        f"color-scheme: {scheme};"
    )


def build_theme_css(theme: ThemeMode, *, map_first: bool = False, choice: ThemeChoice = "dark") -> str:
    """Return CSS variables and high-specificity Streamlit rules for System/Light/Dark."""
    t = get_tokens(theme)
    dark_t = THEME_TOKENS["dark"]
    light_t = THEME_TOKENS["light"]

    if choice == "system":
        vars_css = (
            f":root {{ {_css_vars_block(dark_t, 'dark')} }}\n"
            f"@media (prefers-color-scheme: light) {{ :root {{ {_css_vars_block(light_t, 'light')} }} }}"
        )
    else:
        vars_css = f":root {{ {_css_vars_block(t, theme)} }}"

    app_bg = "var(--bg-primary)" if map_first else (t["app_background"] if choice != "system" else "var(--bg-primary)")
    block_pad = ".block-container { padding: 0 !important; max-width: none !important; }" if map_first else ".block-container { padding-top: 1.2rem !important; }"
    return f"""
<style>
{vars_css}

html, body,
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
.stApp {{
    background: {app_bg} !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}}
{block_pad}

[data-testid="stHeader"],
[data-testid="stToolbar"],
header[data-testid="stHeader"] {{
    background: var(--bg-primary) !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
    border-bottom: 1px solid var(--border-color);
}}
[data-testid="stHeader"] button,
[data-testid="stHeader"] svg {{
    color: var(--text-secondary) !important;
    fill: var(--text-secondary) !important;
}}

[data-testid="stSidebar"],
[data-testid="stSidebar"] > div,
section[data-testid="stSidebar"] {{
    background: var(--bg-secondary) !important;
    background-color: var(--bg-secondary) !important;
    color: var(--text-primary) !important;
    border-right: 1px solid var(--border-color) !important;
}}

/* Sidebar headings, labels, captions, and radio navigation */
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] [data-testid="stHeading"] * {{
    color: var(--text-primary) !important;
}}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"],
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] span {{
    color: var(--text-secondary) !important;
}}

section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
section[data-testid="stSidebar"] small {{
    color: var(--text-muted) !important;
}}

section[data-testid="stSidebar"] [role="radiogroup"] label p {{
    color: var(--nav-inactive) !important;
    font-weight: 500;
}}
section[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {{
    color: var(--nav-active) !important;
    font-weight: 700;
}}

/* Main content typography */
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {{
    color: var(--text-primary) !important;
}}
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {{
    color: var(--text-primary);
}}
.stApp [data-testid="stCaptionContainer"] p,
.stApp small {{
    color: var(--text-muted) !important;
}}

/* Inputs, Selectboxes, Number inputs, Sliders */
.stSelectbox [data-baseweb="select"] > div,
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {{
    background-color: var(--input-background) !important;
    color: var(--input-text) !important;
    border-color: var(--border-color) !important;
}}
.stSelectbox [data-baseweb="select"] span,
.stSelectbox [data-baseweb="select"] div {{
    color: var(--input-text) !important;
}}

[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="menu"] li,
[data-baseweb="menu"] span {{
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
}}

/* Buttons */
.stButton > button {{
    background-color: var(--bg-surface) !important;
    color: var(--text-primary) !important;
    border: 1px solid var(--border-color) !important;
}}
.stButton > button[kind="primary"] {{
    background-color: var(--accent-primary) !important;
    color: #FFFFFF !important;
    border-color: var(--accent-primary) !important;
}}
.stButton > button:focus-visible {{
    outline: 2px solid var(--accent-primary) !important;
    outline-offset: 2px;
}}

/* Metric cards */
div[data-testid="stMetric"] {{
    background: var(--card-background) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 12px;
    padding: 12px;
    box-shadow: {t['shadow']};
}}
div[data-testid="stMetricLabel"] p {{
    color: var(--text-secondary) !important;
}}
div[data-testid="stMetricValue"] {{
    color: var(--text-primary) !important;
}}

/* Tabs & Expanders */
.stTabs [data-baseweb="tab-list"] {{
    gap: 6px;
    border-bottom: 1px solid var(--border-color);
}}
.stTabs [data-baseweb="tab"] {{
    color: var(--text-secondary) !important;
    background: transparent !important;
    border-radius: 8px 8px 0 0;
    padding: 8px 12px;
}}
.stTabs [aria-selected="true"] {{
    color: var(--accent-primary) !important;
    border-bottom: 2px solid var(--accent-primary) !important;
    font-weight: 600;
}}

[data-testid="stExpander"] {{
    background: var(--card-background) !important;
    border: 1px solid var(--border-color) !important;
    border-radius: 10px;
}}

/* Command banners & pills */
.fireline-banner {{
    border: 1px solid var(--border-color);
    border-left: 4px solid var(--accent-primary);
    border-radius: 14px;
    padding: 18px 22px;
    background: {t['banner_gradient']};
    color: var(--text-primary);
    box-shadow: {t['shadow']};
    margin-bottom: 12px;
}}
.fireline-banner h2 {{
    color: var(--text-primary) !important;
    margin: 0 0 6px 0;
}}
.ops-header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin: 4px 0 14px;
    padding: 10px 2px;
    color: var(--text-primary);
    letter-spacing: .02em;
}}
.ops-title {{
    font-size: 1.35rem;
    font-weight: 700;
    color: var(--text-primary);
}}
.ops-subtitle {{
    color: var(--text-secondary);
    font-size: .82rem;
    margin-top: 3px;
}}
.status-pill {{
    border: 1px solid var(--success-color);
    color: var(--success-color);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: .75rem;
    font-weight: 600;
    background: var(--card-background);
}}
</style>
"""


def apply_plotly_theme(fig, theme: ThemeMode):
    """Apply matching Dark or Light template & high-contrast colors to a Plotly figure."""
    t = get_tokens(theme)
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor=t["plotly_bg"],
        plot_bgcolor=t["plotly_bg"],
        font=dict(color=t["text_primary"]),
    )
    return fig


def apply_nexus_plotly_theme(fig, theme: ThemeMode = "light"):
    """Apply FIRELINE NEXUS light Apple Liquid Glass palette + dashed-teal predicted vs solid observed traces."""
    nt = NEXUS_DESIGN_TOKENS
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255, 255, 255, 0.62)",
        plot_bgcolor="rgba(244, 248, 254, 0.72)",
        font=dict(color=nt["text"]),
        colorway=[nt["fire"], nt["predict"], nt["amber"], nt["safe"], nt["danger"]],
    )
    for trace in getattr(fig, "data", ()):
        tname = str(getattr(trace, "name", "") or "").lower()
        if getattr(trace, "type", "") in {"scatter", "scattergl"}:
            if any(k in tname for k in ("predict", "forecast", "sim", "projected")):
                trace.update(line=dict(color=nt["predict"], dash="dash"))
            elif getattr(trace, "line", None) is not None and not getattr(trace.line, "dash", None):
                trace.update(line=dict(dash="solid"))
    return fig
