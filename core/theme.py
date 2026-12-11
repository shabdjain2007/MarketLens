"""MarketLens design system: palette, CSS, Plotly template and reusable components."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

C = dict(
    bg="#101923", bg2="#192A38", elev="#203442", accent="#36C9B4", gold="#D5B477",
    pos="#36B88A", neg="#E16D76", text="#E8EDF2", text2="#93A4B2", border="#304352",
)
SIGNAL_COLOR = {"BUY": C["pos"], "HOLD": C["text2"], "SELL": C["neg"]}
MONO = "IBM Plex Mono, ui-monospace, monospace"

_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, .stApp, [class*="css"] { font-family: 'Inter', sans-serif; color: {text}; }
.stApp { background: {bg}; }
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { padding: 1.4rem 2.4rem 3rem; max-width: 1440px; }
section[data-testid="stSidebar"] { background: {bg2}; border-right: 1px solid {border}; }
section[data-testid="stSidebar"] .block-container { padding-top: 1rem; }
h1, h2, h3, h4 { font-family: 'Inter', sans-serif; font-weight: 600; letter-spacing: -0.01em; color: {text}; }
h3 { font-size: 1.05rem; }
hr { border-color: {border}; }

.ml-brand { font-weight: 600; font-size: 17px; letter-spacing: -0.01em; }
.ml-brand span { color: {accent}; }
.ml-brand-sub { color: {text2}; font-size: 12px; margin-top: 2px; }
.ml-header { display: flex; justify-content: space-between; align-items: flex-end; border-bottom: 1px solid {border}; padding-bottom: 14px; margin: 6px 0 22px; gap: 16px; flex-wrap: wrap; }
.ml-title { font-size: 26px; font-weight: 600; letter-spacing: -0.02em; line-height: 1.15; }
.ml-subtitle { color: {text2}; font-size: 13.5px; margin-top: 6px; max-width: 78ch; }
.ml-section { margin: 28px 0 10px; }
.ml-section-title { font-size: 15px; font-weight: 600; }
.ml-section-cap { color: {text2}; font-size: 12.5px; margin-top: 3px; max-width: 90ch; }

.ml-card { background: {bg2}; border: 1px solid {border}; border-radius: 4px; padding: 14px 16px; height: 100%; }
.ml-label { font-size: 12px; color: {text2}; font-weight: 500; }
.ml-value { font-family: 'IBM Plex Mono', monospace; font-size: 22px; font-weight: 500; margin-top: 4px; }
.ml-sub { font-family: 'IBM Plex Mono', monospace; font-size: 12px; margin-top: 4px; color: {text2}; }
.ml-signal { font-family: 'IBM Plex Mono', monospace; font-size: 34px; font-weight: 500; letter-spacing: 0.04em; margin: 6px 0 2px; }
.ml-mono { font-family: 'IBM Plex Mono', monospace; }

.ml-badge { display: inline-block; font-size: 12px; font-weight: 500; padding: 4px 10px; border-radius: 3px; border: 1px solid; }
.ml-badge-ok { color: {accent}; border-color: {accent}; background: rgba(54,201,180,0.08); }
.ml-badge-warn { color: {neg}; border-color: {neg}; background: rgba(225,109,118,0.10); }
.ml-callout { background: {bg2}; border: 1px solid {border}; border-left: 3px solid {gold}; border-radius: 3px; padding: 12px 16px; font-size: 13.5px; color: {text}; margin: 10px 0; line-height: 1.55; }
.ml-callout.ok { border-left-color: {accent}; }
.ml-callout.warn { border-left-color: {neg}; }

.stTabs [data-baseweb="tab-list"] { gap: 0; border-bottom: 1px solid {border}; }
.stTabs [data-baseweb="tab"] { background: transparent; color: {text2}; padding: 10px 16px; font-size: 13.5px; font-weight: 500; }
.stTabs [aria-selected="true"] { color: {text}; }
.stTabs [data-baseweb="tab-highlight"] { background-color: {accent}; }
.stTabs [data-baseweb="tab-border"] { background-color: {border}; }
.stTextInput input, .stNumberInput input, div[data-baseweb="select"] > div { background: {elev} !important; border: 1px solid {border} !important; border-radius: 4px !important; color: {text} !important; }
.stTextInput input { font-family: 'IBM Plex Mono', monospace; }
.stButton button, .stDownloadButton button { background: {elev}; border: 1px solid {border}; border-radius: 4px; color: {text}; }
.stButton button:hover { border-color: {accent}; color: {accent}; }
div[data-testid="stPageLink"] a { background: {bg2}; border: 1px solid {border}; border-radius: 4px; padding: 10px 14px; }
div[data-testid="stPageLink"] a:hover { border-color: {accent}; }
div[data-testid="stDataFrame"] { border: 1px solid {border}; border-radius: 4px; }
details { background: {bg2}; border: 1px solid {border} !important; border-radius: 4px; }
"""


def register_plotly() -> None:
    t = go.layout.Template()
    axis = dict(gridcolor=C["border"], linecolor=C["border"], zerolinecolor=C["border"],
                tickfont=dict(family=MONO, size=11, color=C["text2"]),
                title=dict(font=dict(size=12, color=C["text2"])))
    t.layout = go.Layout(
        font=dict(family="Inter, sans-serif", color=C["text2"], size=12),
        paper_bgcolor=C["bg"], plot_bgcolor=C["bg"],
        colorway=[C["accent"], C["gold"], C["pos"], C["neg"], "#6C8EAD", C["text2"]],
        xaxis=axis, yaxis=axis, margin=dict(l=52, r=20, t=44, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=C["text2"])),
        hoverlabel=dict(bgcolor=C["elev"], bordercolor=C["border"],
                        font=dict(family=MONO, size=12, color=C["text"])),
        title=dict(font=dict(size=14, color=C["text"]), x=0.0, xanchor="left"),
    )
    pio.templates["marketlens"] = t
    pio.templates.default = "marketlens"


def inject() -> None:
    css = _CSS
    for k, v in C.items():
        css = css.replace("{" + k + "}", v)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    register_plotly()


# ---------------------------------------------------------------- formatting
def money(x: float) -> str:
    return f"{x:,.2f}"


def pct(x: float, d: int = 2, sign: bool = True) -> str:
    return f"{x * 100:+.{d}f}%" if sign else f"{x * 100:.{d}f}%"


def tone_of(x: float) -> str:
    return "pos" if x > 0 else "neg" if x < 0 else "neutral"


# ---------------------------------------------------------------- components
def source_badge(ds) -> str:
    if ds.authentic:
        return f'<span class="ml-badge ml-badge-ok">Authentic data: {ds.label}</span>'
    return '<span class="ml-badge ml-badge-warn">Synthetic data: not real market data</span>'


def page_header(title: str, subtitle: str, ds=None) -> None:
    badge = source_badge(ds) if ds else ""
    st.markdown(
        f'<div class="ml-header"><div><div class="ml-title">{title}</div>'
        f'<div class="ml-subtitle">{subtitle}</div></div><div>{badge}</div></div>',
        unsafe_allow_html=True)


def section(title: str, caption: str | None = None) -> None:
    cap = f'<div class="ml-section-cap">{caption}</div>' if caption else ""
    st.markdown(f'<div class="ml-section"><div class="ml-section-title">{title}</div>{cap}</div>',
                unsafe_allow_html=True)


def tile_html(label: str, value: str, sub: str | None = None, tone: str | None = None) -> str:
    color = {"pos": C["pos"], "neg": C["neg"]}.get(tone, C["text2"])
    s = f'<div class="ml-sub" style="color:{color}">{sub}</div>' if sub else ""
    return f'<div class="ml-card"><div class="ml-label">{label}</div><div class="ml-value">{value}</div>{s}</div>'


def tiles(items: list[tuple]) -> None:
    for col, it in zip(st.columns(len(items)), items):
        col.markdown(tile_html(*it), unsafe_allow_html=True)


def signal_block(rec: str, sub: str) -> str:
    col = SIGNAL_COLOR[rec]
    return (f'<div class="ml-card" style="border-left:3px solid {col}"><div class="ml-label">Model signal</div>'
            f'<div class="ml-signal" style="color:{col}">{rec}</div><div class="ml-sub">{sub}</div></div>')


def callout(text: str, kind: str = "") -> None:
    st.markdown(f'<div class="ml-callout {kind}">{text}</div>', unsafe_allow_html=True)


_PCFG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def show(fig: go.Figure, key: str | None = None, height: int | None = None) -> None:
    if height:
        fig.update_layout(height=height)
    try:
        st.plotly_chart(fig, width="stretch", key=key, config=_PCFG)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key, config=_PCFG)


def table(df, **kw) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kw)
