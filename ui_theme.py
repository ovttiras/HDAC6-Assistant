"""Presentation layer for the HDAC6 Assistant Streamlit application.

This module holds *only* visual concerns: the design tokens, the injected
stylesheet and a small set of reusable layout primitives (hero banner,
feature grid, numbered section headers, cards, status pills, run buttons,
empty states, footer).  No scientific logic lives here, so the modelling
code in ``HDAC6_Predictor.py`` stays readable and the look of the whole
application can be changed from a single place.

Design tokens are mirrored in ``.streamlit/config.toml``.
"""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import streamlit as st

# --------------------------------------------------------------------------
# Design tokens
# --------------------------------------------------------------------------
PRIMARY = "#4F46E5"
PRIMARY_DARK = "#3730A3"
ACCENT = "#06B6D4"
INK = "#0F172A"
MUTED = "#64748B"
OK = "#059669"
WARN = "#D97706"
BAD = "#DC2626"

# Matplotlib palette, exported so figures match the HTML chrome.
PLOT_REFERENCE = PRIMARY
PLOT_SAMPLE = "#F97316"
PLOT_GRID = "#E2E8F0"
PLOT_TEXT = "#475569"


_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --hx-primary: #4F46E5;
  --hx-primary-dark: #3730A3;
  --hx-primary-soft: #EEF0FF;
  --hx-accent: #06B6D4;
  --hx-ink: #0F172A;
  --hx-muted: #64748B;
  --hx-line: rgba(15, 23, 42, .10);
  --hx-surface: #FFFFFF;
  --hx-surface-2: #F7F8FC;
  --hx-ok: #059669;
  --hx-warn: #D97706;
  --hx-bad: #DC2626;
  --hx-radius: 16px;
  --hx-shadow: 0 1px 2px rgba(15, 23, 42, .04), 0 10px 28px -16px rgba(15, 23, 42, .22);
}

/* ---------- canvas ---------- */
.stApp {
  background:
    radial-gradient(1100px 520px at 8% -8%, #EEF2FF 0%, rgba(238, 242, 255, 0) 62%),
    radial-gradient(900px 460px at 100% -4%, #ECFEFF 0%, rgba(236, 254, 255, 0) 58%),
    var(--hx-surface);
}
#MainMenu, footer, [data-testid="stDecoration"] { display: none !important; }
.block-container { padding-top: 2.1rem; padding-bottom: 4.5rem; max-width: 1340px; }

html, body, .stApp, [class*="st-"], button, input, textarea, select {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}
h1, h2, h3, h4, h5 { color: var(--hx-ink); letter-spacing: -.021em; font-weight: 700; }
code, pre, .stCode, [data-testid="stCodeBlock"] * { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }

/* ---------- hero ---------- */
.hx-hero {
  position: relative; overflow: hidden;
  border-radius: 26px; padding: 2.5rem 2.7rem 2.3rem;
  background: linear-gradient(130deg, #0B1030 0%, #221C7A 48%, #0E7490 100%);
  box-shadow: 0 24px 60px -32px rgba(23, 23, 92, .75);
}
.hx-hero::after {
  content: ""; position: absolute; right: -120px; top: -160px;
  width: 460px; height: 460px; border-radius: 50%;
  background: radial-gradient(circle, rgba(34, 211, 238, .34), rgba(34, 211, 238, 0) 62%);
}
.hx-hero::before {
  content: ""; position: absolute; left: -80px; bottom: -220px;
  width: 420px; height: 420px; border-radius: 50%;
  background: radial-gradient(circle, rgba(129, 140, 248, .28), rgba(129, 140, 248, 0) 65%);
}
.hx-hero > * { position: relative; z-index: 1; }
.hx-eyebrow {
  text-transform: uppercase; letter-spacing: .19em;
  font-size: .70rem; font-weight: 600; color: #A5B4FC;
}
.hx-hero h1 {
  color: #FFFFFF !important; font-size: clamp(2rem, 3.4vw, 2.85rem);
  font-weight: 800; margin: .45rem 0 .55rem; line-height: 1.07;
}
.hx-hero p { color: #C7D2E4; font-size: 1.01rem; line-height: 1.6; max-width: 70ch; margin: 0; }
.hx-chips { display: flex; flex-wrap: wrap; gap: .45rem; margin-top: 1.3rem; }
.hx-chip {
  background: rgba(255, 255, 255, .10); border: 1px solid rgba(255, 255, 255, .20);
  color: #E6EBF5; padding: .32rem .75rem; border-radius: 999px;
  font-size: .765rem; font-weight: 500; white-space: nowrap;
}

/* ---------- feature grid ---------- */
.hx-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(205px, 1fr)); gap: .85rem; margin: 1.1rem 0 .35rem; }
.hx-fcard {
  background: var(--hx-surface); border: 1px solid var(--hx-line);
  border-radius: var(--hx-radius); padding: 1.05rem 1.1rem 1.15rem;
  box-shadow: var(--hx-shadow); transition: transform .18s ease, border-color .18s ease;
}
.hx-fcard:hover { transform: translateY(-3px); border-color: rgba(79, 70, 229, .40); }
.hx-fcard img { width: 38px; height: 38px; object-fit: contain; margin-bottom: .65rem; }
.hx-fcard h4 { font-size: .93rem; font-weight: 700; margin: 0 0 .22rem; }
.hx-fcard p { font-size: .805rem; color: var(--hx-muted); line-height: 1.48; margin: 0; }

/* ---------- section headers ---------- */
.hx-sec { display: flex; align-items: flex-start; gap: .85rem; margin: 2.4rem 0 .9rem; }
.hx-sec .hx-num {
  flex: 0 0 36px; height: 36px; border-radius: 12px; display: grid; place-items: center;
  color: #fff; font-weight: 700; font-size: .92rem;
  background: linear-gradient(135deg, var(--hx-primary), var(--hx-accent));
  box-shadow: 0 10px 20px -12px rgba(79, 70, 229, .95);
}
.hx-sec h3 { margin: .25rem 0 0; font-size: 1.2rem; }
.hx-sec .hx-sub { font-size: .855rem; color: var(--hx-muted); margin-top: .18rem; line-height: 1.45; }

.hx-subsec { display: flex; align-items: center; gap: .55rem; margin: 1.6rem 0 .55rem; }
.hx-subsec .bar { width: 4px; height: 20px; border-radius: 3px; background: linear-gradient(180deg, var(--hx-primary), var(--hx-accent)); }
.hx-subsec h4 { margin: 0; font-size: 1.04rem; font-weight: 700; }
.hx-caption { font-size: .84rem; color: var(--hx-muted); line-height: 1.5; margin: -.25rem 0 .7rem; }

/* ---------- pills & empty states ---------- */
.hx-pill {
  display: inline-flex; align-items: center; gap: .4rem;
  padding: .26rem .66rem; border-radius: 999px; font-size: .77rem; font-weight: 600;
  border: 1px solid transparent;
}
.hx-pill.ok { background: #ECFDF5; color: var(--hx-ok); border-color: rgba(5, 150, 105, .22); }
.hx-pill.warn { background: #FFFBEB; color: var(--hx-warn); border-color: rgba(217, 119, 6, .22); }
.hx-pill.bad { background: #FEF2F2; color: var(--hx-bad); border-color: rgba(220, 38, 38, .22); }
.hx-pill.info { background: var(--hx-primary-soft); color: var(--hx-primary-dark); border-color: rgba(79, 70, 229, .22); }

.hx-empty {
  border: 1px dashed rgba(15, 23, 42, .18); border-radius: var(--hx-radius);
  background: var(--hx-surface-2); padding: 2.1rem 1.4rem; text-align: center;
}
.hx-empty .t { font-weight: 600; color: var(--hx-ink); font-size: .95rem; }
.hx-empty .s { font-size: .835rem; color: var(--hx-muted); margin-top: .3rem; }

.hx-smiles {
  font-family: 'JetBrains Mono', monospace; font-size: .82rem; color: var(--hx-primary-dark);
  background: var(--hx-primary-soft); border: 1px solid rgba(79, 70, 229, .18);
  border-radius: 10px; padding: .55rem .7rem; word-break: break-all; display: block;
}
.hx-label { font-size: .80rem; font-weight: 700; letter-spacing: .005em; color: #475569; margin-bottom: .35rem; }

/* ---------- streamlit widget restyle ---------- */
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 12px; font-weight: 600; font-size: .9rem; padding: .55rem 1.15rem;
  border: 1px solid var(--hx-line); transition: transform .15s ease, box-shadow .15s ease, background .15s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover { transform: translateY(-1px); border-color: rgba(79, 70, 229, .45); color: var(--hx-primary-dark); }
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
  background: linear-gradient(135deg, var(--hx-primary), #6366F1 55%, var(--hx-accent));
  border: none; color: #fff; box-shadow: 0 14px 26px -16px rgba(79, 70, 229, .95);
}
.stButton > button[kind="primary"]:hover { color: #fff; box-shadow: 0 18px 30px -14px rgba(79, 70, 229, 1); }

div[role="radiogroup"] { gap: .5rem; flex-wrap: wrap; }
div[role="radiogroup"] > label {
  background: var(--hx-surface); border: 1px solid var(--hx-line); border-radius: 13px;
  padding: .6rem .9rem; margin: 0; box-shadow: var(--hx-shadow);
  transition: border-color .15s ease, background .15s ease, transform .15s ease;
}
div[role="radiogroup"] > label:hover { border-color: rgba(79, 70, 229, .45); transform: translateY(-1px); }
div[role="radiogroup"] > label:has(input:checked) { border-color: var(--hx-primary); background: var(--hx-primary-soft); }
div[role="radiogroup"] > label p { font-weight: 600; font-size: .875rem; }

[data-testid="stMetric"] {
  background: var(--hx-surface); border: 1px solid var(--hx-line);
  border-radius: 14px; padding: .95rem 1.05rem; box-shadow: var(--hx-shadow);
}
[data-testid="stMetricLabel"] p { font-size: .79rem !important; font-weight: 600; letter-spacing: .005em; color: var(--hx-muted) !important; }
[data-testid="stMetricValue"] { font-size: 1.45rem; font-weight: 700; color: var(--hx-ink); }

[data-testid="stVerticalBlockBorderWrapper"] > div > [data-testid="stVerticalBlock"] { gap: .75rem; }
div[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {
  border-radius: var(--hx-radius) !important;
}
[data-testid="stExpander"] { border-radius: 14px; border: 1px solid var(--hx-line); box-shadow: var(--hx-shadow); background: var(--hx-surface); }
[data-testid="stExpander"] summary { font-weight: 600; font-size: .9rem; }
[data-testid="stExpander"] summary:hover { color: var(--hx-primary); }

.stTabs [data-baseweb="tab-list"] { gap: .35rem; border-bottom: 1px solid var(--hx-line); }
.stTabs [data-baseweb="tab"] {
  border-radius: 11px 11px 0 0; padding: .55rem .95rem; font-weight: 600; font-size: .875rem; color: var(--hx-muted);
}
.stTabs [aria-selected="true"] { color: var(--hx-primary-dark) !important; background: var(--hx-primary-soft); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--hx-primary); }

[data-testid="stDataFrame"], [data-testid="stDataFrameResizable"] { border-radius: 12px; border: 1px solid var(--hx-line); overflow: hidden; }
.stProgress > div > div > div > div { background: linear-gradient(90deg, var(--hx-primary), var(--hx-accent)); }
[data-testid="stStatusWidget"], [data-testid="stStatus"] { border-radius: 14px; }
[data-testid="stAlert"] { border-radius: 13px; border: 1px solid var(--hx-line); }
[data-testid="stFileUploaderDropzone"] {
  border: 1.5px dashed rgba(79, 70, 229, .32); border-radius: 14px; background: var(--hx-surface-2);
}
.stTextArea textarea, .stTextInput input, .stNumberInput input {
  border-radius: 11px !important; font-family: 'JetBrains Mono', monospace; font-size: .85rem;
}
[data-testid="stImage"] img { border-radius: 12px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #FBFBFE 0%, #F4F5FB 100%);
  border-right: 1px solid var(--hx-line);
}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"] { padding-top: 1.4rem; }
.hx-brand { display: flex; align-items: center; gap: .65rem; margin-bottom: .2rem; }
.hx-brand .mark {
  width: 38px; height: 38px; border-radius: 12px; display: grid; place-items: center;
  background: linear-gradient(135deg, var(--hx-primary), var(--hx-accent));
  color: #fff; font-weight: 800; font-size: .95rem; letter-spacing: -.02em;
  box-shadow: 0 10px 20px -12px rgba(79, 70, 229, .9);
}
.hx-brand .n { font-weight: 700; font-size: 1rem; line-height: 1.1; color: var(--hx-ink); }
.hx-brand .d { font-size: .745rem; color: var(--hx-muted); }
.hx-side-label {
  font-size: .70rem; font-weight: 700; letter-spacing: .13em; text-transform: uppercase;
  color: var(--hx-muted); margin: 1.35rem 0 .45rem;
}
[data-testid="stSidebar"] .hx-side-body { font-size: .83rem; color: #334155; line-height: 1.55; }
.hx-side-note {
  font-size: .765rem; color: var(--hx-muted); background: var(--hx-surface);
  border: 1px solid var(--hx-line); border-left: 3px solid var(--hx-accent);
  border-radius: 10px; padding: .6rem .7rem; line-height: 1.45;
}

/* ---------- footer ---------- */
.hx-footer {
  margin-top: 3.2rem; padding-top: 1.2rem; border-top: 1px solid var(--hx-line);
  display: flex; justify-content: space-between; gap: 1rem; flex-wrap: wrap;
  font-size: .79rem; color: var(--hx-muted);
}
.hx-footer strong { color: var(--hx-ink); font-weight: 600; }
"""


def inject_theme() -> None:
    """Inject the stylesheet. Call once, right after ``st.set_page_config``."""
    st.markdown(f"<style>{_CSS}</style>", unsafe_allow_html=True)


@lru_cache(maxsize=32)
def image_data_uri(path: str) -> str:
    """Return a base64 ``data:`` URI so icons can live inside styled HTML cards."""
    candidate = Path(path)
    if not candidate.is_file():
        return ""
    suffix = candidate.suffix.lower().lstrip(".") or "png"
    mime = "jpeg" if suffix in {"jpg", "jpeg"} else suffix
    return f"data:image/{mime};base64," + base64.b64encode(candidate.read_bytes()).decode("ascii")


# --------------------------------------------------------------------------
# Layout primitives
# --------------------------------------------------------------------------
def hero(eyebrow: str, title: str, subtitle: str, chips: Sequence[str] = ()) -> None:
    chips_html = "".join(f"<span class='hx-chip'>{c}</span>" for c in chips)
    st.markdown(
        f"""
        <div class="hx-hero">
          <div class="hx-eyebrow">{eyebrow}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
          <div class="hx-chips">{chips_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_grid(items: Iterable[tuple]) -> None:
    """``items``: iterable of ``(icon_path, title, one_line_description)``."""
    cards = []
    for icon, title, text in items:
        uri = image_data_uri(icon)
        img = f"<img src='{uri}' alt=''/>" if uri else ""
        cards.append(f"<div class='hx-fcard'>{img}<h4>{title}</h4><p>{text}</p></div>")
    st.markdown(
        "<div class='hx-grid'>" + "".join(cards) + "</div>", unsafe_allow_html=True
    )


def section(number, title: str, subtitle: str = "") -> None:
    sub = f"<div class='hx-sub'>{subtitle}</div>" if subtitle else ""
    st.markdown(
        f"""
        <div class="hx-sec">
          <div class="hx-num">{number}</div>
          <div><h3>{title}</h3>{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def subsection(title: str, caption: str = "") -> None:
    st.markdown(
        f"<div class='hx-subsec'><div class='bar'></div><h4>{title}</h4></div>",
        unsafe_allow_html=True,
    )
    if caption:
        st.markdown(f"<div class='hx-caption'>{caption}</div>", unsafe_allow_html=True)


def caption(text: str) -> None:
    st.markdown(f"<div class='hx-caption'>{text}</div>", unsafe_allow_html=True)


def label(text: str) -> None:
    st.markdown(f"<div class='hx-label'>{text}</div>", unsafe_allow_html=True)


def pill(text: str, tone: str = "info") -> str:
    """Return the HTML of a status pill (``ok`` / ``warn`` / ``bad`` / ``info``)."""
    return f"<span class='hx-pill {tone}'>{text}</span>"


def show_pills(*pills_html: str) -> None:
    st.markdown(" ".join(pills_html), unsafe_allow_html=True)


def ad_tone(status: str) -> str:
    """Map an applicability-domain / status label onto a pill tone."""
    text = str(status).lower()
    if "cannot" in text or "invalid" in text or "error" in text:
        return "bad"
    if "outside" in text or "low confidence" in text or "non-compliant" in text:
        return "warn"
    if "inside" in text or "compliant" in text:
        return "ok"
    return "info"


def smiles_box(smiles: str) -> None:
    st.markdown(f"<code class='hx-smiles'>{smiles}</code>", unsafe_allow_html=True)


def empty_state(title: str, subtitle: str = "") -> None:
    sub = f"<div class='s'>{subtitle}</div>" if subtitle else ""
    st.markdown(
        f"<div class='hx-empty'><div class='t'>{title}</div>{sub}</div>",
        unsafe_allow_html=True,
    )


def run_button(text: str, key: str, help_text: str | None = None) -> bool:
    """A primary call-to-action button that does not stretch across the page."""
    left, _ = st.columns([1, 2.6])
    with left:
        return st.button(text, key=key, type="primary", use_container_width=True, help=help_text)


def brand(name: str, descriptor: str, initials: str = "H6") -> None:
    st.markdown(
        f"""
        <div class="hx-brand">
          <div class="mark">{initials}</div>
          <div><div class="n">{name}</div><div class="d">{descriptor}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def side_label(text: str) -> None:
    st.markdown(f"<div class='hx-side-label'>{text}</div>", unsafe_allow_html=True)


def side_body(markdown_text: str) -> None:
    st.markdown(f"<div class='hx-side-body'>{markdown_text}</div>", unsafe_allow_html=True)


def side_note(text: str) -> None:
    st.markdown(f"<div class='hx-side-note'>{text}</div>", unsafe_allow_html=True)


def footer(left_html: str, right_html: str = "") -> None:
    st.markdown(
        f"<div class='hx-footer'><div>{left_html}</div><div>{right_html}</div></div>",
        unsafe_allow_html=True,
    )


def style_radar_axes(ax) -> None:
    """Apply the application palette to a matplotlib polar axis."""
    ax.set_facecolor("#FCFCFF")
    ax.spines["polar"].set_color(PLOT_GRID)
    ax.grid(color=PLOT_GRID, linewidth=.8, linestyle="--", alpha=.9)
    ax.tick_params(colors=PLOT_TEXT, labelsize=8)
