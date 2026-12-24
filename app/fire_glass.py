"""Animated fire/smoke background + clearer liquid glass for FIRELINE NEXUS.

Call `apply_fire_glass()` after all other CSS is injected.
"""

from __future__ import annotations

import streamlit as st

_CSS = """<style>
.stApp {
  isolation: isolate;
  background: linear-gradient(180deg, #eaf6ff 0%, #fff1e4 55%, #ffc9a0 100%) !important;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"], [data-testid="stHeader"] {
  background: transparent !important;
}
.fx {
  position: fixed;
  inset: 0;
  z-index: -1;
  overflow: hidden;
  pointer-events: none;
}
.fx b, .fx i {
  position: absolute;
  display: block;
  border-radius: 50%;
}
.fx b {
  width: 55vw;
  height: 55vw;
  filter: blur(50px);
  animation: firelineDrift 14s ease-in-out infinite alternate;
}
.fx b:nth-of-type(1) { left: -15vw; bottom: -28vw; background: rgba(255, 94, 20, .60); }
.fx b:nth-of-type(2) { right: -12vw; bottom: -30vw; background: rgba(255, 170, 30, .60); animation-delay: -5s; }
.fx b:nth-of-type(3) { left: 25vw; top: -20vw; background: rgba(110, 125, 145, .30); animation-duration: 19s; }
.fx b:nth-of-type(4) { right: -10vw; top: 15vh; background: rgba(60, 190, 225, .30); animation-duration: 23s; }
.fx b:nth-of-type(5) { left: -5vw; top: 25vh; background: rgba(120, 115, 120, .28); animation-delay: -9s; }
.fx i {
  bottom: -12px;
  width: 7px;
  height: 7px;
  background: #ff7a1a;
  box-shadow: 0 0 12px 4px rgba(255, 120, 20, .55);
  animation: firelineRise linear infinite;
}
@keyframes firelineDrift {
  from { transform: translate(-6vw, 4vh) scale(.9); }
  to { transform: translate(14vw, -14vh) scale(1.25); }
}
@keyframes firelineRise {
  0% { transform: translate(0, 0); opacity: 0; }
  10% { opacity: 1; }
  100% { transform: translate(8vw, -105vh) scale(.3); opacity: 0; }
}
[data-testid="stSidebar"],
[data-testid="stMetric"],
[data-testid="stExpander"] details,
[data-testid="stMarkdownContainer"] > div[style*="border"],
[data-testid="stMarkdownContainer"] > div[class*="card"],
.liquid-glass,
.nexus-topbar,
[data-baseweb="input"],
[data-baseweb="base-input"],
[data-baseweb="select"] > div {
  background: rgba(255, 255, 255, .18) !important;
  border: 1px solid rgba(255, 255, 255, .75) !important;
  -webkit-backdrop-filter: blur(7px) saturate(190%) !important;
  backdrop-filter: blur(7px) saturate(190%) !important;
}
[data-baseweb="base-input"],
[data-testid="stSidebar"] [data-baseweb],
[data-testid="stSidebar"] details,
.liquid-glass .liquid-glass {
  -webkit-backdrop-filter: none !important;
  backdrop-filter: none !important;
}
/* Keep dense data tables, charts, and readability scrims >= 4.5:1 contrast */
[data-testid="stDataFrame"],
[data-testid="stPlotlyChart"],
.lg-readability-scrim {
  background: rgba(255, 255, 255, .78) !important;
}
@media (prefers-reduced-motion: reduce) {
  .fx b { animation: none; }
  .fx i { display: none; }
}
@media (prefers-reduced-transparency: reduce) {
  [data-testid="stSidebar"],
  [data-testid="stMetric"],
  [data-testid="stMarkdownContainer"] > div[class*="card"],
  .liquid-glass,
  .nexus-topbar {
    background: #fff !important;
    -webkit-backdrop-filter: none !important;
    backdrop-filter: none !important;
  }
}
</style>"""


def build_fire_glass_html() -> str:
    """Return the fire/smoke CSS + `.fx` ambient scene HTML."""
    embers = "".join(
        f'<i style="left:{(n * 37) % 100}%;animation-duration:{7 + n % 6}s;animation-delay:-{(n * 13) % 11}s"></i>'
        for n in range(24)
    )
    return _CSS + '<div class="fx" aria-hidden="true">' + "<b></b>" * 5 + embers + "</div>"


def apply_fire_glass(target_st=None) -> None:
    """Inject the animated fire/smoke backdrop and clearer glass CSS after all other CSS."""
    mod = target_st or st
    mod.markdown(build_fire_glass_html(), unsafe_allow_html=True)
