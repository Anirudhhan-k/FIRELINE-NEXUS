"""FIRELINE NEXUS design system: Light Floating Apple Liquid Glass UI."""

from __future__ import annotations

from liquid_glass import build_liquid_glass_css


def build_nexus_css() -> str:
    lg_css = build_liquid_glass_css()
    return f"""
    <style>
    :root {{
        --base-warm: #FBF8F4;
        --base-sky: #EAF4FE;
        --surface-solid: #F4F8FE;
        --text: #0A1020;
        --muted: #3E4C63;
        --fire: #E8590C;
        --amber: #D97706;
        --danger: #D92D3A;
        --predict: #087F9C;
        --safe: #12805C;

        --nexus-glass: rgba(255, 255, 255, 0.22);
        --nexus-glass-readable: rgba(255, 255, 255, 0.78);
        --nexus-border: rgba(255, 255, 255, 0.78);
        --nexus-edge-subtle: rgba(10, 16, 32, 0.08);
        --nexus-radius-glass: 24px;
        --depth-card: 0 12px 28px rgba(10, 16, 32, 0.07);
        --depth-nav: 0 16px 38px rgba(10, 16, 32, 0.10);
        --depth-modal: 0 22px 50px rgba(10, 16, 32, 0.16);
    }}

    html, body {{
        color: var(--text) !important;
        font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }}

    [data-testid="stMainBlockContainer"], .block-container {{
        position: relative;
        z-index: 2;
        padding: 4.5rem 1.5rem 2.5rem 1.5rem !important;
        max-width: 100% !important;
    }}

    [data-testid="stHorizontalBlock"] {{
        gap: 16px !important;
    }}

    @media (max-width: 1024px) {{
        [data-testid="stMainBlockContainer"], .block-container {{
            padding: 4.6rem 1rem 2.2rem 1rem !important;
        }}
    }}

    @media (max-width: 768px) {{
        [data-testid="stMainBlockContainer"], .block-container {{
            padding: 4.6rem 0.65rem calc(2rem + env(safe-area-inset-bottom, 0px)) 0.65rem !important;
        }}
        [data-testid="stHorizontalBlock"] {{
            gap: 8px !important;
        }}
        .nexus-topbar {{
            padding: 12px 14px !important;
            border-radius: 20px !important;
        }}
    }}

    [data-testid="stHeader"] {{
        background: rgba(255, 255, 255, 0.56) !important;
        backdrop-filter: blur(9px) saturate(180%);
        -webkit-backdrop-filter: blur(9px) saturate(180%);
        border-bottom: 1px solid var(--nexus-edge-subtle) !important;
    }}

    /* Floating Light Glass Sidebar (15-30% white tint, 8-10px blur) */
    section[data-testid="stSidebar"] {{
        z-index: 3 !important;
        margin: 16px 0 16px 16px !important;
        height: calc(100vh - 32px) !important;
        border-radius: var(--nexus-radius-glass) !important;
        background: var(--nexus-glass) !important;
        border: 1px solid var(--nexus-border) !important;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.94),
            var(--depth-nav) !important;
        backdrop-filter: blur(9px) saturate(180%);
        -webkit-backdrop-filter: blur(9px) saturate(180%);
        overflow: hidden !important;
    }}
    [data-testid="stSidebarContent"] {{
        overflow-y: auto !important;
        max-height: calc(100vh - 48px) !important;
        padding-bottom: 24px !important;
    }}
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span {{
        color: var(--text) !important;
    }}

    /* Headings, Text & Inline Code / Timestamp Chips (>= 4.5:1 contrast) */
    h1, h2, h3, h4, .stMarkdown, label, [data-testid="stWidgetLabel"] p {{
        color: var(--text) !important;
    }}
    .stCaption, [data-testid="stCaptionContainer"] p {{
        color: var(--muted) !important;
    }}
    .stMarkdown code, .lg-body code {{
        background: rgba(255, 255, 255, 0.78) !important;
        color: var(--predict) !important;
        border: 1px solid rgba(8, 127, 156, 0.25) !important;
        border-radius: 8px !important;
        padding: 2px 7px !important;
        font-weight: 600 !important;
    }}

    /* Keyboard focus rings use predict (#087F9C) */
    button:focus-visible,
    input:focus-visible,
    select:focus-visible,
    textarea:focus-visible,
    [tabindex]:focus-visible {{
        outline: 2px solid var(--predict) !important;
        outline-offset: 2px !important;
    }}

    /* Floating Glass Metric Cards */
    [data-testid="stMetric"] {{
        background: var(--nexus-glass) !important;
        border: 1px solid var(--nexus-border) !important;
        border-radius: var(--nexus-radius-glass) !important;
        padding: 14px 16px !important;
        margin-bottom: 16px !important;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.92),
            inset 0 -1px 0 rgba(255, 255, 255, 0.35),
            var(--depth-card) !important;
        backdrop-filter: blur(9px) saturate(180%);
        -webkit-backdrop-filter: blur(9px) saturate(180%);
    }}
    [data-testid="stMetricLabel"] {{
        color: var(--fire) !important;
        font-size: 0.75rem !important;
        font-weight: 700 !important;
        letter-spacing: 0.05em !important;
        text-transform: uppercase !important;
    }}
    [data-testid="stMetricValue"] {{
        color: var(--text) !important;
    }}

    /* Form Controls: frosted white glass with deep navy text */
    [data-testid="stTextInput"] > div > div,
    [data-baseweb="select"] > div,
    [data-baseweb="input"] > div,
    [data-baseweb="base-input"],
    [data-baseweb="textarea"] > div,
    .stTextInput input,
    .stNumberInput input,
    .stTextArea textarea,
    .stDateInput input {{
        background-color: var(--nexus-glass-readable) !important;
        color: var(--text) !important;
        border-color: rgba(10, 16, 32, 0.14) !important;
        border-radius: 16px !important;
    }}
    [data-baseweb="select"] span,
    [data-baseweb="select"] input,
    [data-baseweb="select"] svg {{
        color: var(--text) !important;
        fill: var(--text) !important;
    }}
    [data-baseweb="select"] > div:hover,
    [data-baseweb="input"] > div:hover,
    [data-baseweb="textarea"] > div:hover {{
        border-color: var(--fire) !important;
    }}

    /* Dropdown Popover Menu, Modals & Toasts */
    [data-baseweb="popover"],
    [data-baseweb="menu"],
    ul[role="listbox"],
    [data-testid="stDialog"] > div,
    [data-testid="stToast"] {{
        background-color: rgba(255, 255, 255, 0.92) !important;
        color: var(--text) !important;
        border: 1px solid var(--nexus-border) !important;
        border-radius: 20px !important;
        box-shadow: var(--depth-modal) !important;
        animation: nexusSpringIn 220ms cubic-bezier(0.2, 0.8, 0.2, 1);
    }}
    @keyframes nexusSpringIn {{
        from {{ opacity: 0; transform: translateY(6px) scale(0.98); }}
        to {{ opacity: 1; transform: translateY(0) scale(1); }}
    }}
    li[role="option"] {{
        background-color: transparent !important;
        color: var(--text) !important;
    }}
    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {{
        background-color: rgba(232, 89, 12, 0.12) !important;
        color: var(--fire) !important;
    }}

    /* NumberInput +/- Buttons */
    .stNumberInput button {{
        background-color: var(--surface-solid) !important;
        color: var(--text) !important;
        border-color: rgba(10, 16, 32, 0.14) !important;
    }}

    /* Buttons (2px lift on hover/focus) */
    .stButton > button,
    [data-testid="stFormSubmitButton"] > button {{
        background: var(--nexus-glass-readable) !important;
        color: var(--text) !important;
        border: 1px solid rgba(10, 16, 32, 0.12) !important;
        border-radius: 16px !important;
        min-height: 40px !important;
        font-weight: 600 !important;
        box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.9), var(--depth-card) !important;
        transition: border-color 180ms ease, transform 180ms ease, color 180ms ease !important;
    }}
    .stButton > button:hover,
    .stButton > button:focus-visible,
    [data-testid="stFormSubmitButton"] > button:hover,
    [data-testid="stFormSubmitButton"] > button:focus-visible {{
        border-color: var(--fire) !important;
        color: var(--fire) !important;
        transform: translateY(-2px);
    }}
    .stButton > button[kind="primary"],
    [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
        background: linear-gradient(135deg, var(--fire), #F76707) !important;
        color: #FFFFFF !important;
        border: none !important;
        box-shadow: 0 8px 22px rgba(232, 89, 12, 0.28) !important;
    }}

    /* Tabs, Expanders, Dataframes, Charts: frosted readable backing, no nested blur */
    [data-baseweb="tab-list"] {{
        border-bottom: 1px solid var(--nexus-edge-subtle) !important;
        gap: 8px !important;
    }}
    button[data-baseweb="tab"] {{
        color: var(--muted) !important;
        background: transparent !important;
    }}
    button[data-baseweb="tab"][aria-selected="true"] {{
        color: var(--fire) !important;
        border-bottom: 2px solid var(--fire) !important;
    }}
    [data-testid="stExpander"] {{
        background: var(--nexus-glass-readable) !important;
        border: 1px solid var(--nexus-border) !important;
        border-radius: var(--nexus-radius-glass) !important;
        box-shadow: var(--depth-card) !important;
        margin-bottom: 14px !important;
    }}
    [data-testid="stDataFrame"],
    [data-testid="stPlotlyChart"] {{
        background: var(--nexus-glass-readable) !important;
        border: 1px solid var(--nexus-border) !important;
        border-radius: var(--nexus-radius-glass) !important;
        box-shadow: var(--depth-card) !important;
        padding: 10px !important;
        margin-bottom: 16px !important;
    }}

    /* Floating Pill Top Command Bar */
    .nexus-topbar {{
        position: relative;
        z-index: 2;
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        align-items: center;
        justify-content: space-between;
        padding: 14px 20px;
        margin-top: 0.25rem;
        margin-bottom: 16px;
        border-radius: var(--nexus-radius-glass);
        box-shadow: var(--depth-nav);
        box-sizing: border-box;
        width: 100%;
    }}
    .nexus-brand {{
        font-size: 1.12rem;
        font-weight: 800;
        color: var(--text);
        letter-spacing: 0.06em;
    }}
    .nexus-pill {{
        display: inline-block;
        padding: 4px 11px;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        border: 1px solid rgba(10, 16, 32, 0.12);
        background: rgba(255, 255, 255, 0.78);
        color: var(--text);
    }}
    .nexus-pill--fire {{
        border-color: rgba(232, 89, 12, 0.40);
        color: var(--fire);
    }}
    .nexus-pill--cyan {{
        border-color: rgba(8, 127, 156, 0.40);
        color: var(--predict);
    }}
    .nexus-pill--safe {{
        border-color: rgba(18, 128, 92, 0.40);
        color: var(--safe);
    }}
    .nexus-pill--danger {{
        border-color: rgba(217, 45, 58, 0.45);
        color: var(--danger);
    }}
    .nexus-kv-card {{
        background: var(--nexus-glass-readable);
        border: 1px solid var(--nexus-border);
        border-radius: var(--nexus-radius-glass);
        padding: 14px 16px;
        margin-bottom: 16px;
    }}

    /* Keep maps & alerts above ambient backdrop */
    iframe {{
        position: relative;
        z-index: 3 !important;
        border-radius: var(--nexus-radius-glass) !important;
    }}

    @media (prefers-reduced-motion: reduce) {{
        .fireline-bottom-glow,
        .fireline-smoke,
        .fireline-ember,
        .stButton > button,
        [data-testid="stFormSubmitButton"] > button,
        [data-baseweb="popover"],
        [data-testid="stDialog"] > div,
        [data-testid="stToast"] {{
            transition: none !important;
            animation: none !important;
        }}
        .stButton > button:hover,
        .stButton > button:focus-visible,
        [data-testid="stFormSubmitButton"] > button:hover,
        [data-testid="stFormSubmitButton"] > button:focus-visible {{
            transform: none !important;
        }}
    }}

    @media (prefers-reduced-transparency: reduce) {{
        [data-testid="stMetric"],
        .nexus-topbar,
        .stButton > button,
        section[data-testid="stSidebar"] {{
            background: var(--surface-solid) !important;
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
        }}
    }}

    {lg_css}
    </style>
    """
