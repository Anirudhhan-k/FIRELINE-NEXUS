"""Reusable LiquidGlass UI component for FIRELINE NEXUS.

Implements per-instance SVG displacement-map refraction (`feImage` + `feDisplacementMap`)
regenerated on element resize via `ResizeObserver`, with Chromium-only SVG backdrop-filter
refraction and clean Safari/Firefox blur+saturate fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
import uuid


DEFAULT_EDGE_PX = 28
DEFAULT_SCALE = 70


def generate_unique_filter_id(prefix: str = "lg") -> str:
    """Return a DOM-safe unique SVG filter id for a LiquidGlass instance."""
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def build_svg_filter_markup(
    filter_id: str,
    *,
    width: int = 360,
    height: int = 160,
    edge: int = DEFAULT_EDGE_PX,
    scale: int = DEFAULT_SCALE,
    negate: bool = False,
) -> str:
    """Build an initial SVG <filter> element with feImage + feDisplacementMap.

    The client-side ResizeObserver replaces the feImage href with a pixel-accurate
    canvas displacement map matching the live element dimensions (black base,
    red X & green Y edge gradients of `edge` px, neutral #808080 centre).
    """
    eff_scale = -abs(int(scale)) if negate else int(scale)
    safe_id = escape(filter_id, quote=True)
    # Minimal neutral #808080 1x1 SVG data-URI placeholder until JS ResizeObserver paints the live canvas map.
    neutral_svg = (
        f"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'%3E"
        f"%3Crect width='100%25' height='100%25' fill='%23808080'/%3E%3C/svg%3E"
    )
    return (
        f'<filter id="{safe_id}" x="0%" y="0%" width="100%" height="100%" color-interpolation-filters="sRGB">'
        f'<feImage id="{safe_id}-img" href="{neutral_svg}" x="0" y="0" width="100%" height="100%" preserveAspectRatio="none" result="dispMap"/>'
        f'<feDisplacementMap in="SourceGraphic" in2="dispMap" scale="{eff_scale}" '
        f'xChannelSelector="R" yChannelSelector="G"/>'
        f"</filter>"
    )


def build_liquid_glass_css() -> str:
    """Return CSS rules for LiquidGlass surfaces, Chromium refraction, and fallbacks."""
    return """
    .liquid-glass {
        position: relative;
        border-radius: 24px !important;
        background: rgba(255, 255, 255, 0.22) !important;
        border: 1px solid rgba(255, 255, 255, 0.78) !important;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.94),
            inset 0 -1px 0 rgba(255, 255, 255, 0.36),
            0 14px 34px rgba(10, 16, 32, 0.08) !important;
        backdrop-filter: blur(9px) saturate(180%);
        -webkit-backdrop-filter: blur(9px) saturate(180%);
        overflow: hidden;
        transition: border-color 180ms cubic-bezier(0.2, 0.8, 0.2, 1),
                    transform 180ms cubic-bezier(0.2, 0.8, 0.2, 1),
                    box-shadow 180ms cubic-bezier(0.2, 0.8, 0.2, 1);
    }

    @supports (backdrop-filter: url(#lg-probe) blur(9px)) {
        .liquid-glass[data-lg-refract="chromium"] {
            backdrop-filter: var(--lg-filter, blur(9px)) blur(9px) saturate(165%) brightness(1.04);
            -webkit-backdrop-filter: var(--lg-filter, blur(9px)) blur(9px) saturate(165%) brightness(1.04);
        }
    }

    /* Prevent nested backdrop-filter compounding */
    .liquid-glass .liquid-glass,
    .liquid-glass .lg-no-filter {
        backdrop-filter: none !important;
        -webkit-backdrop-filter: none !important;
    }

    /* Stronger frosted readability scrim behind text, tables, maps, and charts (>= 4.5:1 contrast) */
    .lg-readability-scrim {
        background: rgba(255, 255, 255, 0.78);
        border-radius: 18px;
        padding: 14px 16px;
        border: 1px solid rgba(255, 255, 255, 0.82);
    }

    .liquid-glass--fire {
        border-color: rgba(232, 89, 12, 0.35) !important;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.92),
            inset 0 -1px 0 rgba(232, 89, 12, 0.14),
            0 14px 34px rgba(10, 16, 32, 0.08) !important;
    }
    .liquid-glass--danger {
        border-color: rgba(217, 45, 58, 0.40) !important;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.92),
            inset 0 -1px 0 rgba(217, 45, 58, 0.16),
            0 14px 34px rgba(10, 16, 32, 0.09) !important;
    }
    .liquid-glass--prediction {
        border-color: rgba(8, 127, 156, 0.38) !important;
        box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.92),
            inset 0 -1px 0 rgba(8, 127, 156, 0.14),
            0 14px 34px rgba(10, 16, 32, 0.08) !important;
    }

    .lg-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #E8590C;
        margin-bottom: 4px;
    }
    .liquid-glass--prediction .lg-eyebrow { color: #087F9C; }
    .liquid-glass--danger .lg-eyebrow { color: #D92D3A; }

    .lg-title {
        font-size: 1.05rem;
        font-weight: 700;
        color: #0A1020;
        margin: 0 0 6px 0;
        line-height: 1.3;
    }
    .lg-body {
        font-size: 0.88rem;
        color: #0A1020;
        line-height: 1.5;
    }

    @media (prefers-reduced-motion: reduce) {
        .liquid-glass {
            transition: none !important;
        }
    }

    @media (prefers-reduced-transparency: reduce) {
        .liquid-glass {
            background: #F4F8FE !important;
            backdrop-filter: none !important;
            -webkit-backdrop-filter: none !important;
        }
        .lg-readability-scrim {
            background: #FFFFFF !important;
        }
    }
    """


def build_liquid_glass_runtime_html() -> str:
    """Return hidden SVG defs host + ResizeObserver script that builds unique displacement maps."""
    return """
    <div id="fireline-lg-host" aria-hidden="true" style="position:fixed;width:0;height:0;overflow:hidden;pointer-events:none;">
      <svg id="fireline-lg-svg" width="0" height="0" xmlns="http://www.w3.org/2000/svg">
        <defs id="fireline-lg-defs">
          <filter id="lg-probe"><feGaussianBlur stdDeviation="0"/></filter>
        </defs>
      </svg>
    </div>
    <script>
    (function() {
      const rootDoc = window.parent ? window.parent.document : document;
      const isChromium = !!window.chrome && (navigator.userAgent.includes("Chrome") || navigator.userAgent.includes("Edg"));

      let host = rootDoc.getElementById("fireline-lg-host");
      if (!host) {
        const localHost = document.getElementById("fireline-lg-host");
        if (localHost && rootDoc.body) {
          rootDoc.body.appendChild(localHost);
          host = localHost;
        }
      }
      const defs = rootDoc.getElementById("fireline-lg-defs");
      if (!defs) return;

      function buildDisplacementPng(w, h, edge) {
        const cw = Math.max(32, Math.min(1024, Math.round(w)));
        const ch = Math.max(32, Math.min(1024, Math.round(h)));
        const canvas = rootDoc.createElement("canvas");
        canvas.width = cw;
        canvas.height = ch;
        const ctx = canvas.getContext("2d");
        if (!ctx) return null;

        // Black base
        ctx.fillStyle = "#000000";
        ctx.fillRect(0, 0, cw, ch);

        // Neutral #808080 centre interior
        const ex = Math.min(edge, Math.floor(cw / 3));
        const ey = Math.min(edge, Math.floor(ch / 3));
        ctx.fillStyle = "#808080";
        ctx.fillRect(ex, ey, Math.max(1, cw - 2 * ex), Math.max(1, ch - 2 * ey));

        // Red (X) left/right edge gradients
        const gxLeft = ctx.createLinearGradient(0, 0, ex, 0);
        gxLeft.addColorStop(0, "rgba(255, 128, 0, 0.95)");
        gxLeft.addColorStop(1, "rgba(128, 128, 0, 0.0)");
        ctx.fillStyle = gxLeft;
        ctx.fillRect(0, 0, ex, ch);

        const gxRight = ctx.createLinearGradient(cw - ex, 0, cw, 0);
        gxRight.addColorStop(0, "rgba(128, 128, 0, 0.0)");
        gxRight.addColorStop(1, "rgba(0, 128, 0, 0.95)");
        ctx.fillStyle = gxRight;
        ctx.fillRect(cw - ex, 0, ex, ch);

        // Green (Y) top/bottom edge gradients
        const gyTop = ctx.createLinearGradient(0, 0, 0, ey);
        gyTop.addColorStop(0, "rgba(128, 255, 0, 0.95)");
        gyTop.addColorStop(1, "rgba(128, 128, 0, 0.0)");
        ctx.fillStyle = gyTop;
        ctx.fillRect(0, 0, cw, ey);

        const gyBot = ctx.createLinearGradient(0, ch - ey, 0, ch);
        gyBot.addColorStop(0, "rgba(128, 128, 0, 0.0)");
        gyBot.addColorStop(1, "rgba(128, 0, 0, 0.95)");
        ctx.fillStyle = gyBot;
        ctx.fillRect(0, ch - ey, cw, ey);

        return canvas.toDataURL("image/png");
      }

      function ensureFilterForElement(el) {
        if (!el || el.closest(".liquid-glass") !== el) {
          // Do not attach nested filters
          return;
        }
        const uid = el.getAttribute("data-lg-id") || ("lg-" + Math.random().toString(36).slice(2, 10));
        el.setAttribute("data-lg-id", uid);
        if (isChromium) {
          el.setAttribute("data-lg-refract", "chromium");
          el.style.setProperty("--lg-filter", "url(#" + uid + ")");
        } else {
          el.setAttribute("data-lg-refract", "fallback");
        }

        const rect = el.getBoundingClientRect();
        const w = Math.max(40, Math.round(rect.width || 320));
        const h = Math.max(40, Math.round(rect.height || 140));
        const edge = parseInt(el.getAttribute("data-lg-edge") || "28", 10);
        const scale = parseInt(el.getAttribute("data-lg-scale") || "70", 10);

        let filterEl = rootDoc.getElementById(uid);
        if (!filterEl) {
          const ns = "http://www.w3.org/2000/svg";
          filterEl = rootDoc.createElementNS(ns, "filter");
          filterEl.setAttribute("id", uid);
          filterEl.setAttribute("x", "0%");
          filterEl.setAttribute("y", "0%");
          filterEl.setAttribute("width", "100%");
          filterEl.setAttribute("height", "100%");
          filterEl.setAttribute("color-interpolation-filters", "sRGB");

          const feImg = rootDoc.createElementNS(ns, "feImage");
          feImg.setAttribute("id", uid + "-img");
          feImg.setAttribute("x", "0");
          feImg.setAttribute("y", "0");
          feImg.setAttribute("width", "100%");
          feImg.setAttribute("height", "100%");
          feImg.setAttribute("preserveAspectRatio", "none");
          feImg.setAttribute("result", "dispMap");

          const feDisp = rootDoc.createElementNS(ns, "feDisplacementMap");
          feDisp.setAttribute("in", "SourceGraphic");
          feDisp.setAttribute("in2", "dispMap");
          feDisp.setAttribute("scale", String(scale));
          feDisp.setAttribute("xChannelSelector", "R");
          feDisp.setAttribute("yChannelSelector", "G");

          filterEl.appendChild(feImg);
          filterEl.appendChild(feDisp);
          defs.appendChild(filterEl);
        }

        const pngUrl = buildDisplacementPng(w, h, edge);
        const feImgEl = rootDoc.getElementById(uid + "-img");
        if (pngUrl && feImgEl) {
          feImgEl.setAttribute("href", pngUrl);
        }
      }

      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          ensureFilterForElement(entry.target);
        }
      });

      function scanGlassNodes() {
        const nodes = rootDoc.querySelectorAll(".liquid-glass");
        nodes.forEach((node) => {
          if (!node.dataset.lgObserved) {
            node.dataset.lgObserved = "1";
            ro.observe(node);
          }
          ensureFilterForElement(node);
        });
      }

      scanGlassNodes();
      const mo = new MutationObserver(() => scanGlassNodes());
      if (rootDoc.body) {
        mo.observe(rootDoc.body, { childList: true, subtree: true });
      }
    })();
    </script>
    """


@dataclass
class LiquidGlass:
    """Reusable LiquidGlass container descriptor with a unique per-instance SVG filter."""

    title: str = ""
    body_html: str = ""
    variant: str = "default"
    eyebrow: str = ""
    edge: int = DEFAULT_EDGE_PX
    scale: int = DEFAULT_SCALE
    negate: bool = False
    dark_scrim: bool = True
    filter_id: str = field(default_factory=generate_unique_filter_id)

    def render_html(self) -> str:
        """Render the LiquidGlass HTML block with its unique filter id and readability scrim."""
        variant_cls = {
            "fire": "liquid-glass--fire",
            "danger": "liquid-glass--danger",
            "prediction": "liquid-glass--prediction",
        }.get(self.variant, "")
        eff_scale = -abs(int(self.scale)) if self.negate else int(self.scale)
        eyebrow_html = f'<div class="lg-eyebrow">{escape(self.eyebrow)}</div>' if self.eyebrow else ""
        title_html = f'<div class="lg-title">{escape(self.title)}</div>' if self.title else ""
        inner = f"{eyebrow_html}{title_html}<div class=\"lg-body\">{self.body_html}</div>"
        if self.dark_scrim:
            inner = f'<div class="lg-readability-scrim">{inner}</div>'
        return (
            f'<div class="liquid-glass {variant_cls}" '
            f'data-lg-id="{escape(self.filter_id, quote=True)}" '
            f'data-lg-edge="{int(self.edge)}" '
            f'data-lg-scale="{eff_scale}" '
            f'style="--lg-filter: url(#{escape(self.filter_id, quote=True)});">'
            f"{inner}"
            f"</div>"
        )


def render_liquid_glass_runtime(st) -> None:
    """Mount the LiquidGlass SVG filter registry + ResizeObserver once per render."""
    html_fn = getattr(st, "html", None)
    if callable(html_fn):
        try:
            html_fn(build_liquid_glass_runtime_html(), unsafe_allow_javascript=True)
        except TypeError:
            html_fn(build_liquid_glass_runtime_html())


def liquid_glass_card(
    st,
    title: str,
    body_html: str,
    *,
    variant: str = "default",
    eyebrow: str = "",
    edge: int = DEFAULT_EDGE_PX,
    scale: int = DEFAULT_SCALE,
    negate: bool = False,
    dark_scrim: bool = True,
) -> LiquidGlass:
    """Render a reusable LiquidGlass card into Streamlit and return its instance."""
    lg = LiquidGlass(
        title=title,
        body_html=body_html,
        variant=variant,
        eyebrow=eyebrow,
        edge=edge,
        scale=scale,
        negate=negate,
        dark_scrim=dark_scrim,
    )
    st.markdown(lg.render_html(), unsafe_allow_html=True)
    return lg
