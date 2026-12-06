"""Modern Dark/Light-themed 5-page Streamlit dashboard for Yubi Adversarial Market-Making Agent."""

from __future__ import annotations

import html
import importlib
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import src.sim.engine as _engine_mod

if not hasattr(_engine_mod, "TournamentResult"):
    _engine_mod = importlib.reload(_engine_mod)

from src.agent.market_maker import (
    AdversarialMarketMaker,
    AgentConfig,
    NaiveMarketMaker,
    PlainASMarketMaker,
)
from src.benchmark import run_benchmark
from src.metrics import compute_episode_metrics, compute_fill_markouts, compute_max_drawdown, compute_sharpe
from src.sim.engine import SCENARIOS, SimulationEngine, SimulationTrace, TournamentResult

st.set_page_config(
    page_title="SENTINEL MM — Adversarial Market Maker",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _get_palette(is_dark: bool) -> dict[str, str]:
    """Return cohesive design tokens for Dark and Light themes."""
    if is_dark:
        return {
            "bg": "#111322",
            "sidebar": "#17192D",
            "card": "#1C1F36",
            "border": "#2D325A",
            "text": "#F8FAFC",
            "muted": "#94A3B8",
            "grid": "rgba(148, 163, 184, 0.10)",
            "accent": "#8B5CF6",
            "accent_hover": "#7C3AED",
            "accent_soft": "rgba(139, 92, 246, 0.18)",
            "cyan": "#22D3EE",
            "orange": "#FB923C",
            "buy": "#00E676",
            "sell": "#FF5252",
            "shadow": "0 4px 20px rgba(0, 0, 0, 0.32)",
            "plotly_template": "plotly_dark",
            "input_bg": "#242847",
            "row_hover": "rgba(139, 92, 246, 0.12)",
        }
    return {
        "bg": "#F3F5FA",
        "sidebar": "#FFFFFF",
        "card": "#FFFFFF",
        "border": "#DCE3EF",
        "text": "#0F172A",
        "muted": "#475569",
        "grid": "rgba(15, 23, 42, 0.07)",
        "accent": "#7C3AED",
        "accent_hover": "#6D28D9",
        "accent_soft": "rgba(124, 58, 237, 0.10)",
        "cyan": "#0891B2",
        "orange": "#EA580C",
        "buy": "#059669",
        "sell": "#E11D48",
        "shadow": "0 3px 14px rgba(15, 23, 42, 0.06)",
        "plotly_template": "plotly_white",
        "input_bg": "#EEF2F7",
        "row_hover": "rgba(124, 58, 237, 0.07)",
    }


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _inject_theme_css(p: dict[str, str]) -> None:
    """Apply clean typography, sidebar pill navigation, hover states, and remove Deploy clutter."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@500;600;700;800&family=JetBrains+Mono:wght@500;600;700&display=swap');

        html, body, .stApp {{
            background-color: {p['bg']};
            color: {p['text']};
            font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }}
        [data-testid="stMainBlockContainer"],
        .block-container {{
            padding-top: 2.85rem !important;
            padding-bottom: 3.8rem !important;
            padding-left: 2.0rem !important;
            padding-right: 2.0rem !important;
            max-width: 100% !important;
        }}
        /* Hide Deploy button, status widget, Manage-app badge, and menu clutter */
        [data-testid="stAppDeployButton"],
        .stDeployButton,
        [data-testid="stMainMenu"],
        [data-testid="stStatusWidget"],
        [data-testid="stToolbarActions"],
        [data-testid="manage-app-button"],
        [class*="viewerBadge"],
        [class*="manageApp"] {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        /* Clean floating expand-sidebar button when nav bar is collapsed */
        [data-testid="stExpandSidebarButton"],
        [data-testid="collapsedControl"] {{
            background-color: {p['card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 10px !important;
            box-shadow: {p['shadow']} !important;
            color: {p['text']} !important;
            margin-top: 0.45rem !important;
            margin-left: 0.65rem !important;
        }}
        [data-testid="stExpandSidebarButton"]:hover,
        [data-testid="collapsedControl"]:hover {{
            border-color: {p['accent']} !important;
            color: {p['accent']} !important;
        }}
        /* Sidebar layout & spacing: let Streamlit handle collapsed=0px vs expanded width natively! */
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div,
        [data-testid="stSidebarContent"],
        [data-testid="stSidebarHeader"],
        [data-testid="stSidebarUserContent"] {{
            background-color: {p['sidebar']} !important;
        }}
        section[data-testid="stSidebar"] {{
            border-right: 1px solid {p['border']} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            padding: 1.25rem 1rem 1.25rem 1rem !important;
        }}
        .brand-wrap {{
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 2px 4px 10px 4px;
        }}
        .brand-logo {{
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, {p['accent']}, {p['cyan']});
            color: #FFFFFF;
            font-weight: 800;
            font-size: 1.05rem;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 4px 12px {p['accent_soft']};
        }}
        .brand-title {{
            font-size: 1.04rem;
            font-weight: 800;
            letter-spacing: 0.02em;
            color: {p['text']};
            line-height: 1.15;
        }}
        .brand-sub {{
            font-size: 0.72rem;
            font-weight: 600;
            color: {p['muted']};
            margin-top: 2px;
        }}
        .nav-section {{
            display: block;
            font-size: 0.69rem;
            font-weight: 800;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            color: {p['muted']};
            margin: 12px 6px 8px 6px;
        }}
        .sidebar-divider {{
            height: 1px;
            background: {p['border']};
            margin: 10px 4px;
        }}
        /* Sidebar navigation buttons: clean left-aligned pills, white active text */
        section[data-testid="stSidebar"] .stButton {{
            margin-bottom: 4px !important;
        }}
        section[data-testid="stSidebar"] .stButton > button {{
            width: 100% !important;
            display: flex !important;
            justify-content: flex-start !important;
            text-align: left !important;
            padding: 0.62rem 0.90rem !important;
            border-radius: 10px !important;
            font-size: 0.89rem !important;
            font-weight: 700 !important;
            border: 1px solid transparent !important;
            transition: background-color 0.16s ease, transform 0.16s ease, border-color 0.16s ease !important;
        }}
        section[data-testid="stSidebar"] .stButton > button > div {{
            display: flex !important;
            justify-content: flex-start !important;
            width: 100% !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
            background-color: transparent !important;
            color: {p['muted']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"] p {{
            color: {p['muted']} !important;
            font-weight: 700 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
            background-color: {p['accent_soft']} !important;
            transform: translateX(3px);
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover p {{
            color: {p['text']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, {p['accent']}, #9333EA) !important;
            color: #FFFFFF !important;
            box-shadow: 0 4px 14px {p['accent_soft']} !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] span {{
            color: #FFFFFF !important;
            font-weight: 700 !important;
        }}
        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
            background: linear-gradient(90deg, {p['accent_hover']}, #7E22CE) !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{
            color: {p['text']} !important;
            font-weight: 700 !important;
        }}
        /* Page Headings & Typography */
        h1, h2, h3, h4 {{
            color: {p['text']} !important;
            font-weight: 800 !important;
            letter-spacing: -0.02em;
            margin-top: 0 !important;
        }}
        .page-title {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {p['text']};
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}
        .page-sub {{
            font-size: 0.82rem;
            font-weight: 600;
            color: {p['muted']};
        }}
        /* Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {p['card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 14px !important;
            box-shadow: {p['shadow']};
        }}
        /* Top bar selectboxes (Streamlit 1.68 stSelectbox + BaseWeb fallback), number inputs & dropdown popovers */
        [data-testid="stSelectbox"] > div > div,
        [data-testid="stMain"] div[data-baseweb="select"] > div,
        [data-testid="stNumberInputContainer"],
        [data-testid="stNumberInputContainer"] > div,
        [data-testid="stNumberInputField"],
        div[data-baseweb="input"] > div {{
            background-color: {p['card']} !important;
            color: {p['text']} !important;
            border-color: {p['border']} !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            transition: border-color 0.15s ease, box-shadow 0.15s ease !important;
        }}
        [data-testid="stSelectbox"] > div > div,
        [data-testid="stMain"] div[data-baseweb="select"] > div {{
            border: 1px solid {p['border']} !important;
            cursor: pointer !important;
        }}
        [data-testid="stSelectbox"] input,
        [data-testid="stSelectbox"] span,
        [data-testid="stSelectbox"] div,
        [data-testid="stSelectbox"] svg {{
            color: {p['text']} !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
            cursor: pointer !important;
            caret-color: transparent !important;
        }}
        [data-testid="stNumberInputContainer"] {{
            border: 1px solid {p['border']} !important;
        }}
        [data-testid="stNumberInputContainer"] > div {{
            border: none !important;
        }}
        [data-testid="stSelectbox"] > div > div:hover,
        [data-testid="stMain"] div[data-baseweb="select"] > div:hover,
        [data-testid="stNumberInputContainer"]:hover {{
            border-color: {p['accent']} !important;
            box-shadow: 0 0 0 2px {p['accent_soft']} !important;
        }}
        div[data-baseweb="select"] * {{
            cursor: pointer !important;
        }}
        div[data-baseweb="select"] input {{
            caret-color: transparent !important;
        }}
        div[data-baseweb="select"] svg {{
            color: {p['text']} !important;
            cursor: pointer !important;
        }}
        button[data-testid="stNumberInputStepDown"],
        button[data-testid="stNumberInputStepUp"] {{
            background-color: transparent !important;
            color: {p['text']} !important;
            cursor: pointer !important;
        }}
        button[data-testid="stNumberInputStepDown"]:hover,
        button[data-testid="stNumberInputStepUp"]:hover {{
            background-color: {p['accent_soft']} !important;
            color: {p['accent']} !important;
        }}
        /* Dropdown popover menu & options (Streamlit 1.68 stSelectboxVirtualDropdown + BaseWeb) */
        [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stSelectboxVirtualDropdown"] > div,
        [data-baseweb="popover"],
        [data-baseweb="menu"],
        ul[role="listbox"] {{
            background-color: {p['card']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 10px !important;
            box-shadow: {p['shadow']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"],
        [data-testid="stSelectboxVirtualDropdown"] li,
        ul[role="listbox"] li,
        [data-baseweb="menu"] li {{
            background-color: transparent !important;
            color: {p['text']} !important;
            font-weight: 600 !important;
            cursor: pointer !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [role="option"]:hover,
        [data-testid="stSelectboxVirtualDropdown"] li:hover,
        ul[role="listbox"] li:hover,
        [data-baseweb="menu"] li:hover {{
            background-color: {p['accent_soft']} !important;
            color: {p['accent']} !important;
        }}
        [data-testid="stSelectboxVirtualDropdown"] [aria-selected="true"],
        ul[role="listbox"] li[aria-selected="true"] {{
            background-color: {p['accent']} !important;
            color: #FFFFFF !important;
        }}
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="input"] input {{
            color: {p['text']} !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
        }}
        .stRadio label p {{
            font-weight: 700 !important;
            color: {p['text']} !important;
        }}
        /* Main area action buttons (Start / Pause / Reset) */
        .main .stButton > button,
        [data-testid="stMain"] .stButton > button {{
            background-color: {p['card']} !important;
            color: {p['text']} !important;
            border: 1px solid {p['border']} !important;
            border-radius: 10px !important;
            font-weight: 700 !important;
            font-size: 0.84rem !important;
            min-height: 2.45rem !important;
            transition: all 0.15s ease !important;
        }}
        [data-testid="stMain"] .stButton > button:hover {{
            border-color: {p['accent']} !important;
            background-color: {p['accent_soft']} !important;
            color: {p['accent']} !important;
        }}
        [data-testid="stMain"] .stButton > button[kind="primary"] {{
            background: linear-gradient(90deg, {p['accent']}, #9333EA) !important;
            color: #FFFFFF !important;
            border-color: transparent !important;
        }}
        /* Card header & KPI typography */
        .card-head {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 6px;
        }}
        .card-title {{
            font-size: 0.88rem;
            font-weight: 700;
            color: {p['muted']};
        }}
        .card-pill {{
            font-size: 0.72rem;
            font-weight: 700;
            padding: 2px 10px;
            border-radius: 999px;
            background: {p['input_bg']};
            color: {p['text']};
            border: 1px solid {p['border']};
        }}
        .kpi-row {{
            display: flex;
            align-items: baseline;
            justify-content: space-between;
            gap: 8px;
            margin-bottom: 4px;
        }}
        .kpi-val {{
            font-size: 1.72rem;
            font-weight: 800;
            line-height: 1.15;
            color: {p['text']};
            font-family: 'JetBrains Mono', monospace;
        }}
        .kpi-delta {{
            font-size: 0.82rem;
            font-weight: 700;
        }}
        .prog-row {{
            margin-bottom: 13px;
        }}
        .prog-row:last-child {{
            margin-bottom: 0;
        }}
        .prog-label {{
            display: flex;
            justify-content: space-between;
            font-size: 0.83rem;
            font-weight: 700;
            color: {p['text']};
            margin-bottom: 5px;
        }}
        .prog-track {{
            width: 100%;
            height: 8px;
            border-radius: 999px;
            background: {p['input_bg']};
            overflow: hidden;
        }}
        .prog-fill {{
            height: 100%;
            border-radius: 999px;
        }}
        .depth-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.79rem;
            font-weight: 600;
            padding: 3px 0;
        }}
        .legend-pills {{
            display: flex;
            justify-content: center;
            gap: 14px;
            font-size: 0.78rem;
            font-weight: 700;
            color: {p['text']};
            margin-top: 2px;
        }}
        .banner-box {{
            background-color: {p['card']};
            border: 1px solid {p['border']};
            border-left: 4px solid {p['accent']};
            padding: 14px 18px;
            border-radius: 12px;
            box-shadow: {p['shadow']};
            font-size: 0.96rem;
            font-weight: 600;
            color: {p['text']};
        }}
        .styled-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 0.85rem;
            font-weight: 600;
            color: {p['text']};
        }}
        .styled-table th {{
            text-align: left;
            padding: 10px;
            border-bottom: 1px solid {p['border']};
            color: {p['muted']};
            font-weight: 800;
            font-size: 0.76rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        .styled-table td {{
            padding: 9px 10px;
            border-bottom: 1px solid {p['grid']};
        }}
        .styled-table tr:hover td {{
            background: {p['row_hover']};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _card_header(title: str, pill: str = "") -> None:
    pill_html = f"<span class='card-pill'>{html.escape(pill)}</span>" if pill else ""
    st.markdown(
        f"<div class='card-head'><span class='card-title'>{html.escape(title)}</span>{pill_html}</div>",
        unsafe_allow_html=True,
    )


def _render_table(df: pd.DataFrame, p: dict[str, str]) -> None:
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        cells = []
        for col, val in zip(df.columns, row):
            if isinstance(val, float):
                txt = f"{val:,.3f}" if abs(val) < 10 else f"{val:,.2f}"
            else:
                txt = str(val)
            style = ""
            if col in ("PnL", "mean_pnl", "delta_pnl") and isinstance(val, (int, float)):
                col_hex = p["buy"] if val >= 0 else p["sell"]
                style = f" style='color:{col_hex};font-weight:800;'"
            cells.append(f"<td{style}>{html.escape(txt)}</td>")
        body_rows.append(f"<tr>{''.join(cells)}</tr>")
    st.markdown(
        f"<div style='overflow-x:auto;'><table class='styled-table'><thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def _base_layout(
    p: dict[str, str],
    height: int = 290,
    show_legend: bool = True,
    margin: dict[str, int] | None = None,
) -> dict:
    return dict(
        title=None,
        template=p["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["text"], size=11, family="Plus Jakarta Sans, sans-serif"),
        height=height,
        margin=margin if margin is not None else dict(l=38, r=14, t=30 if show_legend else 12, b=24),
        showlegend=show_legend,
        xaxis=dict(gridcolor=p["grid"], zeroline=False, tickfont=dict(color=p["muted"], size=10)),
        yaxis=dict(gridcolor=p["grid"], zeroline=False, tickfont=dict(color=p["muted"], size=10)),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color=p["text"], size=11),
        ),
    )


def _sparkline_fig(values: list[float], color: str) -> go.Figure:
    y = values[-60:] if len(values) > 60 else values
    x = list(range(len(y)))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="lines",
            line=dict(color=color, width=2.4, shape="spline"),
            fill="tozeroy",
            fillcolor=_hex_to_rgba(color, 0.16),
            hoverinfo="skip",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=66,
        margin=dict(l=0, r=0, t=4, b=0),
        showlegend=False,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    return fig


def _progress_item(label: str, val_text: str, pct: float, bar_color: str) -> str:
    clamped = max(0.0, min(100.0, pct))
    return (
        f"<div class='prog-row'>"
        f"<div class='prog-label'><span>{html.escape(label)}</span><b>{html.escape(val_text)}</b></div>"
        f"<div class='prog-track'><div class='prog-fill' style='width:{clamped:.1f}%;background:{bar_color};'></div></div>"
        f"</div>"
    )


@st.cache_data(show_spinner=False)
def run_cached_episode(
    scenario: str,
    seed: int,
    n_ticks: int = 350,
    adversary_mode: str = "all",
    use_toxicity: bool = True,
) -> SimulationTrace:
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    agent = AdversarialMarketMaker(AgentConfig(agent_id="yubi_mm", use_toxicity=use_toxicity))
    return engine.run(
        agent=agent,
        scenario_name=scenario,
        seed=seed,
        n_ticks=n_ticks,
        adversary_mode=adversary_mode,
        record_depth_every=1,
    )


@st.cache_data(show_spinner=False)
def run_cached_naive(scenario: str, seed: int, n_ticks: int = 350, adversary_mode: str = "all") -> SimulationTrace:
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    agent = NaiveMarketMaker(agent_id="naive_mm")
    return engine.run(
        agent=agent,
        scenario_name=scenario,
        seed=seed,
        n_ticks=n_ticks,
        adversary_mode=adversary_mode,
        record_depth_every=0,
    )


@st.cache_data(show_spinner=False)
def run_cached_tournament(scenario: str, seed: int, n_ticks: int = 350) -> TournamentResult:
    engine = SimulationEngine(tick_size=0.01, initial_price=100.0)
    contestants = [
        AdversarialMarketMaker(AgentConfig(agent_id="You (AdversarialMM)")),
        PlainASMarketMaker(AgentConfig(agent_id="Competitor A (PlainAS)", use_toxicity=False)),
        AdversarialMarketMaker(AgentConfig(agent_id="Competitor B (Conservative)", gamma_base=16.0, spread_tox_mult=1.2)),
        NaiveMarketMaker(agent_id="Naive MM"),
    ]
    return engine.run_tournament(contestants, scenario_name=scenario, seed=seed, n_ticks=n_ticks)


def _cb_start(max_t: int) -> None:
    cur = int(st.session_state.get("arena_slider", max_t))
    if cur >= max_t:
        st.session_state["arena_slider"] = 10
    st.session_state["arena_playing"] = True


def _cb_pause() -> None:
    st.session_state["arena_playing"] = False


def _cb_reset() -> None:
    st.session_state["arena_playing"] = False
    st.session_state["arena_slider"] = 10


def _render_live_arena(p: dict[str, str]) -> None:
    # Header + bold control bar
    h_left, h_c1, h_c2, h_c3, h_c4, h_c5, h_c6 = st.columns([2.1, 1.35, 0.9, 0.95, 0.8, 0.8, 0.8])
    h_left.markdown(
        "<div class='page-title'>Live Arena</div><div class='page-sub'>Tick-by-tick quoting & toxicity telemetry</div>",
        unsafe_allow_html=True,
    )
    scenario = h_c1.selectbox("Scenario", list(SCENARIOS.keys()), index=2, key="arena_sc", label_visibility="collapsed")
    seed = int(h_c2.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, key="arena_seed", label_visibility="collapsed"))
    speed = h_c3.selectbox("Speed", ["1x", "5x", "15x", "Full"], index=1, key="arena_speed", label_visibility="collapsed")

    trace = run_cached_episode(scenario, seed, n_ticks=350)
    max_t = len(trace.timestamps) - 1

    if "arena_slider" not in st.session_state:
        st.session_state["arena_slider"] = max_t
    if "arena_playing" not in st.session_state:
        st.session_state["arena_playing"] = False

    # Advance playback tick BEFORE instantiating slider so slider reflects the updated tick
    if st.session_state["arena_playing"]:
        if speed == "Full":
            st.session_state["arena_slider"] = max_t
            st.session_state["arena_playing"] = False
        else:
            step = {"1x": 3, "5x": 10, "15x": 24}[speed]
            nxt = min(max_t, int(st.session_state["arena_slider"]) + step)
            st.session_state["arena_slider"] = nxt
            if nxt >= max_t:
                st.session_state["arena_playing"] = False

    is_playing = bool(st.session_state["arena_playing"])
    h_c4.button(
        "▶ Start",
        type="primary" if is_playing else "secondary",
        on_click=_cb_start,
        args=(max_t,),
        width="stretch",
    )
    h_c5.button(
        "⏸ Pause",
        type="secondary",
        on_click=_cb_pause,
        width="stretch",
    )
    h_c6.button(
        "↺ Reset",
        type="secondary",
        on_click=_cb_reset,
        width="stretch",
    )

    idx = st.slider(
        "Simulation Tick",
        min_value=5,
        max_value=max_t,
        key="arena_slider",
        label_visibility="collapsed",
    )

    sl = slice(0, idx + 1)
    ts = trace.timestamps[sl]
    mids = trace.mids[sl]
    bids = trace.bid_prices[sl]
    asks = trace.ask_prices[sl]

    cur_pnl = trace.pnls[idx]
    cur_inv = trace.inventories[idx]
    cur_dd = trace.drawdowns[idx]
    cur_tox = trace.toxicities[idx]
    cur_ofi = trace.ofis[idx]
    cur_vpin = trace.vpins[idx]
    cur_mk = trace.markout_scores[idx]
    cur_sharpe = compute_sharpe(trace.pnls[: idx + 1])

    buy_x, buy_y, sell_x, sell_y = [], [], [], []
    for fl in trace.fills:
        if fl.timestamp > idx:
            continue
        is_buy = (fl.taker_id == "yubi_mm" and fl.aggressor_side == "BUY") or (
            fl.maker_id == "yubi_mm" and fl.aggressor_side == "SELL"
        )
        if is_buy:
            buy_x.append(fl.timestamp)
            buy_y.append(fl.price)
        else:
            sell_x.append(fl.timestamp)
            sell_y.append(fl.price)

    # ROW 1: 4 Uniform Cards
    k1, k2, k3, k4 = st.columns([1.0, 1.0, 1.0, 1.0])

    with k1:
        with st.container(border=True):
            _card_header("Net PnL", scenario)
            pnl_color = p["buy"] if cur_pnl >= 0 else p["sell"]
            st.markdown(
                f"<div class='kpi-row'><span class='kpi-val'>{cur_pnl:+,.2f}</span>"
                f"<span class='kpi-delta' style='color:{pnl_color};'>DD {cur_dd:+.1f}</span></div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(_sparkline_fig(trace.pnls[sl], p["orange"]), width="stretch", config={"displayModeBar": False})

    with k2:
        with st.container(border=True):
            _card_header("Episode Sharpe (√252)", f"Seed {seed}")
            sh_color = p["buy"] if cur_sharpe >= 0 else p["sell"]
            st.markdown(
                f"<div class='kpi-row'><span class='kpi-val'>{cur_sharpe:.2f}</span>"
                f"<span class='kpi-delta' style='color:{sh_color};'>{len(buy_x) + len(sell_x)} fills</span></div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(_sparkline_fig(trace.spreads[sl], p["sell"]), width="stretch", config={"displayModeBar": False})

    with k3:
        with st.container(border=True):
            _card_header("Toxicity Score", trace.reasons[idx])
            tox_color = p["sell"] if cur_tox > 0.58 else (p["orange"] if cur_tox > 0.35 else p["buy"])
            st.markdown(
                f"<div class='kpi-row'><span class='kpi-val'>{cur_tox:.2f}</span>"
                f"<span class='kpi-delta' style='color:{tox_color};'>Inv {cur_inv:+d}/50</span></div>",
                unsafe_allow_html=True,
            )
            st.plotly_chart(_sparkline_fig(trace.toxicities[sl], p["cyan"]), width="stretch", config={"displayModeBar": False})

    with k4:
        with st.container(border=True):
            n_buys, n_sells = len(buy_x), len(sell_x)
            tot_fills = n_buys + n_sells
            _card_header("Fill Balance", f"Tick {idx}/{max_t}")
            fig_d1 = go.Figure(
                go.Pie(
                    labels=["Buy", "Sell"],
                    values=[max(1, n_buys), max(1, n_sells)] if tot_fills == 0 else [n_buys, n_sells],
                    hole=0.68,
                    marker=dict(colors=[p["buy"], p["sell"]], line=dict(color=p["card"], width=2)),
                    textinfo="none",
                )
            )
            fig_d1.update_layout(
                **_base_layout(p, height=88, show_legend=False, margin=dict(l=4, r=4, t=2, b=2)),
                annotations=[
                    dict(text=f"<b>{tot_fills}</b>", x=0.5, y=0.5, showarrow=False, font=dict(size=14, color=p["text"]))
                ],
            )
            st.plotly_chart(fig_d1, width="stretch", config={"displayModeBar": False})
            st.markdown(
                f"<div class='legend-pills'><span style='color:{p['buy']};'>● Buy: {n_buys}</span>"
                f"<span style='color:{p['sell']};'>● Sell: {n_sells}</span></div>",
                unsafe_allow_html=True,
            )

    # ROW 2: Real-Time Telemetry | Price, Quotes & Executions | Order Book Depth
    m_left, m_mid, m_right = st.columns([1.0, 2.0, 1.0])

    with m_left:
        with st.container(border=True):
            _card_header("Real-time Telemetry", "Playing" if is_playing else "Paused")
            fill_rate = (len(buy_x) + len(sell_x)) / max(1, idx + 1)
            bars_html = (
                _progress_item("Inventory |q|/50", f"{abs(cur_inv)} / 50", (abs(cur_inv) / 50.0) * 100.0, p["accent"])
                + _progress_item("OFI Imbalance", f"{cur_ofi:+.2f}", abs(cur_ofi) * 100.0, p["cyan"])
                + _progress_item("VPIN Flow", f"{cur_vpin:.2f}", cur_vpin * 100.0, p["orange"])
                + _progress_item("Adverse Markout", f"{cur_mk:.2f}", cur_mk * 100.0, p["sell"])
                + _progress_item("Fill Intensity", f"{fill_rate:.2f}/tick", min(100.0, fill_rate * 50.0), p["buy"])
            )
            st.markdown(bars_html, unsafe_allow_html=True)

    with m_mid:
        with st.container(border=True):
            _card_header("Price, Quotes & Executions", f"Mid ${mids[-1]:.2f}")
            fig_px = go.Figure()
            fig_px.add_trace(go.Scatter(x=ts, y=mids, name="Mid", line=dict(color=p["accent"], width=2.2, shape="spline")))
            fig_px.add_trace(go.Scatter(x=ts, y=bids, name="Bid", line=dict(color=p["buy"], width=1.4, dash="dot")))
            fig_px.add_trace(go.Scatter(x=ts, y=asks, name="Ask", line=dict(color=p["sell"], width=1.4, dash="dot")))
            if buy_x:
                fig_px.add_trace(
                    go.Scatter(
                        x=buy_x, y=buy_y, mode="markers", name="Buy Fill",
                        marker=dict(symbol="triangle-up", size=8, color=p["buy"]),
                    )
                )
            if sell_x:
                fig_px.add_trace(
                    go.Scatter(
                        x=sell_x, y=sell_y, mode="markers", name="Sell Fill",
                        marker=dict(symbol="triangle-down", size=8, color=p["sell"]),
                    )
                )
            fig_px.update_layout(**_base_layout(p, height=255, show_legend=True))
            st.plotly_chart(fig_px, width="stretch")

    with m_right:
        with st.container(border=True):
            _card_header("Order Book Depth", "L2 Top 4")
            snap_bids, snap_asks = [], []
            if trace.depth_snapshots and idx < len(trace.depth_snapshots):
                _, snap_bids, snap_asks = trace.depth_snapshots[idx]
            your_bid = trace.bid_prices[idx]
            your_ask = trace.ask_prices[idx]
            max_sz = max([sz for _, sz in snap_asks[:4] + snap_bids[:4]] + [1])

            depth_rows = []
            for px, sz in reversed(snap_asks[:4]):
                tag = " ◀" if (your_ask is not None and abs(px - your_ask) < 1e-6) else ""
                w = (sz / max_sz) * 100.0
                depth_rows.append(
                    f"<div class='depth-row'>"
                    f"<span style='color:{p['sell']};font-weight:700;width:74px;'>ASK {px:6.2f}</span>"
                    f"<span style='flex:1;margin:0 8px;background:{p['input_bg']};height:6px;border-radius:4px;overflow:hidden;'>"
                    f"<span style='display:block;width:{w:.0f}%;height:100%;background:{p['sell']};'></span></span>"
                    f"<span style='color:{p['text']};width:42px;text-align:right;'>{sz:3d}{tag}</span></div>"
                )
            cur_spr = trace.spreads[idx]
            depth_rows.append(
                f"<div style='text-align:center;color:{p['muted']};font-size:0.75rem;font-weight:700;padding:4px 0;"
                f"border-top:1px dashed {p['border']};border-bottom:1px dashed {p['border']};margin:5px 0;'>"
                f"spread {cur_spr:.2f}</div>"
            )
            for px, sz in snap_bids[:4]:
                tag = " ◀" if (your_bid is not None and abs(px - your_bid) < 1e-6) else ""
                w = (sz / max_sz) * 100.0
                depth_rows.append(
                    f"<div class='depth-row'>"
                    f"<span style='color:{p['buy']};font-weight:700;width:74px;'>BID {px:6.2f}</span>"
                    f"<span style='flex:1;margin:0 8px;background:{p['input_bg']};height:6px;border-radius:4px;overflow:hidden;'>"
                    f"<span style='display:block;width:{w:.0f}%;height:100%;background:{p['buy']};'></span></span>"
                    f"<span style='color:{p['text']};width:42px;text-align:right;'>{sz:3d}{tag}</span></div>"
                )
            st.markdown("".join(depth_rows), unsafe_allow_html=True)

    # ROW 3: Toxicity Decomposition Donut | Equity Curve & Drawdown
    b_left, b_right = st.columns([1.0, 2.5])

    with b_left:
        with st.container(border=True):
            _card_header("Toxicity Breakdown", "Weights")
            ofi_c = max(0.01, abs(cur_ofi) * 0.45)
            vpin_c = max(0.01, cur_vpin * 0.30)
            mk_c = max(0.01, cur_mk * 0.25)
            fig_d2 = go.Figure(
                go.Pie(
                    labels=["OFI", "VPIN", "Markout"],
                    values=[ofi_c, vpin_c, mk_c],
                    hole=0.66,
                    marker=dict(colors=[p["accent"], p["cyan"], p["orange"]], line=dict(color=p["card"], width=2)),
                    textinfo="none",
                )
            )
            fig_d2.update_layout(
                **_base_layout(p, height=195, show_legend=False, margin=dict(l=8, r=8, t=6, b=6)),
                annotations=[
                    dict(
                        text=f"<b>{cur_tox * 100:.0f}%</b><br>Tox",
                        x=0.5,
                        y=0.5,
                        showarrow=False,
                        font=dict(size=13, color=p["text"]),
                    )
                ],
            )
            st.plotly_chart(fig_d2, width="stretch", config={"displayModeBar": False})
            st.markdown(
                f"<div class='legend-pills'><span style='color:{p['accent']};'>● OFI</span>"
                f"<span style='color:{p['cyan']};'>● VPIN</span>"
                f"<span style='color:{p['orange']};'>● Markout</span></div>",
                unsafe_allow_html=True,
            )

    with b_right:
        with st.container(border=True):
            _card_header("Equity Curve & Drawdown", f"PnL {cur_pnl:+,.2f}")
            fig_eq = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.08)
            fig_eq.add_trace(
                go.Scatter(
                    x=ts,
                    y=trace.pnls[sl],
                    name="Equity",
                    line=dict(color=p["cyan"], width=2.2, shape="spline"),
                    fill="tozeroy",
                    fillcolor=_hex_to_rgba(p["cyan"], 0.14),
                ),
                row=1,
                col=1,
            )
            fig_eq.add_trace(
                go.Bar(x=ts, y=trace.drawdowns[sl], name="Drawdown", marker_color=p["accent"]),
                row=2,
                col=1,
            )
            fig_eq.update_layout(**_base_layout(p, height=225, show_legend=True))
            st.plotly_chart(fig_eq, width="stretch")

    if st.session_state["arena_playing"] and idx < max_t:
        time.sleep(0.09)
        st.rerun()


def _render_risk_inventory(p: dict[str, str]) -> None:
    h1, h2, h3 = st.columns([2.2, 1.2, 0.8])
    h1.markdown(
        "<div class='page-title'>Risk & Inventory</div><div class='page-sub'>Hard inventory caps, drawdown & feed guardrails</div>",
        unsafe_allow_html=True,
    )
    scenario = h2.selectbox("Scenario", list(SCENARIOS.keys()), index=3, key="risk_sc", label_visibility="collapsed")
    seed = int(h3.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, key="risk_seed", label_visibility="collapsed"))
    trace = run_cached_episode(scenario, seed, n_ticks=350)

    with st.container(border=True):
        _card_header("Inventory Trajectory vs Hard +/-50 Limits", f"{scenario} • seed {seed}")
        fig_inv = go.Figure()
        fig_inv.add_trace(
            go.Scatter(
                x=trace.timestamps,
                y=trace.inventories,
                name="Inventory",
                line=dict(color=p["accent"], width=2.4, shape="spline"),
                fill="tozeroy",
                fillcolor=_hex_to_rgba(p["accent"], 0.14),
            )
        )
        fig_inv.add_hline(y=50, line_dash="dash", line_color=p["sell"], annotation_text="+50 limit")
        fig_inv.add_hline(y=-50, line_dash="dash", line_color=p["sell"], annotation_text="-50 limit")
        fig_inv.add_hline(y=0, line_dash="dot", line_color=p["muted"])
        fig_inv.update_layout(**_base_layout(p, height=290, show_legend=True))
        st.plotly_chart(fig_inv, width="stretch")

    max_inv_seen = max(abs(q) for q in trace.inventories)
    min_dd_seen = min(trace.drawdowns)
    crossed_cnt = sum(
        1 for b, a in zip(trace.bid_prices, trace.ask_prices) if b is not None and a is not None and b >= a
    )
    stale_cnt = sum(1 for _, r in trace.risk_events if "STALE" in r)

    r_left, r_right = st.columns([1.0, 1.5])
    with r_left:
        with st.container(border=True):
            _card_header("Guardrail Status", "Hard Overrides")
            inv_ok = "OK" if max_inv_seen <= 50 else "BREACH"
            dd_ok = "OK" if min_dd_seen > -500 else "TRIPPED"
            feed_ok = "OK" if stale_cnt == 0 else "STALE"
            st.markdown(
                _progress_item("Peak |Inventory|", f"{max_inv_seen} / 50 ({inv_ok})", (max_inv_seen / 50.0) * 100.0, p["buy"])
                + _progress_item("Max Drawdown", f"{min_dd_seen:.2f} / -500 ({dd_ok})", min(100.0, abs(min_dd_seen) / 5.0), p["orange"])
                + f"<div style='margin-top:10px;font-size:0.86rem;font-weight:700;'>• Feed Status: <b style='color:{p['buy']};'>{feed_ok}</b></div>"
                + f"<div style='font-size:0.86rem;font-weight:700;'>• Crossed Quotes: <b style='color:{p['buy']};'>{'none' if crossed_cnt == 0 else crossed_cnt}</b></div>",
                unsafe_allow_html=True,
            )
    with r_right:
        with st.container(border=True):
            _card_header("Kill-Switch & Cooldown Log", f"{len(trace.risk_events)} events")
            if trace.risk_events:
                df_ev = pd.DataFrame(trace.risk_events, columns=["Tick", "Event"])
                _render_table(df_ev.head(10), p)
            else:
                st.info("No risk or cooldown triggers fired during this episode.")


def _render_adversary_lab(p: dict[str, str]) -> None:
    st.markdown(
        "<div class='page-title'>Adversary Lab</div><div class='page-sub'>Isolate Informed, Sniper & Spoofer order flow</div>",
        unsafe_allow_html=True,
    )
    c1, c2, c3 = st.columns([1.8, 1.1, 0.8])
    adv_choice = c1.radio("Adversary", ["Informed", "Sniper", "Spoofer", "All"], horizontal=True)
    scenario = c2.selectbox("Scenario", ["flash_jump", "toxic_burst", "thin_liquidity", "high_vol"], index=0, key="adv_sc")
    seed = int(c3.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, key="adv_seed"))

    mode = adv_choice.lower()
    our_trace = run_cached_episode(scenario, seed, n_ticks=350, adversary_mode=mode, use_toxicity=True)
    naive_trace = run_cached_naive(scenario, seed, n_ticks=350, adversary_mode=mode)

    col_l, col_r = st.columns(2)
    with col_l:
        with st.container(border=True):
            _card_header("Toxicity vs Spread", "Monotonic Widening")
            fig_sc = go.Figure()
            fig_sc.add_trace(
                go.Scatter(
                    x=our_trace.toxicities,
                    y=our_trace.spreads,
                    mode="markers",
                    marker=dict(color=our_trace.toxicities, colorscale="Viridis", size=7, opacity=0.8),
                    name="Quotes",
                )
            )
            fig_sc.update_layout(**_base_layout(p, height=280, show_legend=False))
            fig_sc.update_xaxes(title_text="Toxicity [0, 1]")
            fig_sc.update_yaxes(title_text="Spread ($)")
            st.plotly_chart(fig_sc, width="stretch")

    with col_r:
        with st.container(border=True):
            markouts = compute_fill_markouts(our_trace.fills, our_trace.mids, agent_id="yubi_mm", horizon=5)
            mean_mk = float(np.mean(markouts)) if markouts else 0.0
            _card_header("Post-Fill Markout Distribution", f"Mean {mean_mk:+.4f}")
            fig_mk = go.Figure()
            fig_mk.add_trace(go.Histogram(x=markouts, nbinsx=24, marker_color=p["accent"], name="Markout"))
            fig_mk.add_vline(x=0.0, line_color=p["muted"], line_dash="dot")
            fig_mk.add_vline(x=mean_mk, line_color=p["buy"], line_dash="dash")
            fig_mk.update_layout(**_base_layout(p, height=280, show_legend=False))
            st.plotly_chart(fig_mk, width="stretch")

    our_pnl = our_trace.pnls[-1]
    naive_pnl = naive_trace.pnls[-1]
    st.markdown(
        f"<div class='banner-box'>Your agent vs Naive: PnL <b style='color:{p['buy']};'>{our_pnl:+,.2f}</b> vs "
        f"<b style='color:{p['sell']};'>{naive_pnl:+,.2f}</b> under <b>{adv_choice}</b> flow ({scenario}, seed {seed})</div>",
        unsafe_allow_html=True,
    )


def _render_benchmarks(p: dict[str, str]) -> None:
    st.markdown(
        "<div class='page-title'>Benchmarks & Toxicity Ablation</div><div class='page-sub'>Out-of-sample evaluation across 5 market regimes</div>",
        unsafe_allow_html=True,
    )
    res_dir = Path("results")
    summary_file = res_dir / "benchmark_summary.csv"
    scenario_file = res_dir / "scenario_summary.csv"
    ablation_file = res_dir / "ablation.csv"

    if not (summary_file.exists() and scenario_file.exists() and ablation_file.exists()):
        st.warning("No precomputed benchmark CSVs found in `results/`.")
        if st.button("Run Quick Benchmark (10 held-out seeds)"):
            with st.spinner("Running benchmark suite..."):
                run_benchmark(n_seeds=10, seed_start=1000, n_ticks=350, out_dir=res_dir)
            st.rerun()
        return

    summary_df = pd.read_csv(summary_file)
    scenario_df = pd.read_csv(scenario_file)
    ablation_df = pd.read_csv(ablation_file)

    with st.container(border=True):
        _card_header("Overall Agent Comparison", f"{int(summary_df['episodes'].iloc[0])} episodes/agent")
        _render_table(summary_df.rename(columns={"sharpe": "sharpe_sqrt252"}), p)

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            _card_header("Mean PnL by Scenario", "Held-Out Seeds")
            fig_bar = go.Figure()
            colors = {"Naive": p["sell"], "PlainAS": p["orange"], "AdversarialMM": p["accent"]}
            for agent_name in ["Naive", "PlainAS", "AdversarialMM"]:
                sub = scenario_df[scenario_df["agent_name"] == agent_name]
                fig_bar.add_trace(
                    go.Bar(
                        x=sub["scenario"],
                        y=sub["mean_pnl"],
                        name=agent_name,
                        marker_color=colors.get(agent_name, p["cyan"]),
                    )
                )
            fig_bar.update_layout(**_base_layout(p, height=280, show_legend=True), barmode="group")
            st.plotly_chart(fig_bar, width="stretch")

    with c2:
        with st.container(border=True):
            _card_header("Ablation: Toxicity OFF vs ON", "PlainAS vs AdversarialMM")
            _render_table(
                ablation_df[["scenario", "pnl_tox_off", "pnl_tox_on", "delta_pnl", "adverse_cost_off", "adverse_cost_on"]],
                p,
            )

    sens_file = res_dir / "sensitivity.csv"
    s1, s2 = st.columns(2)
    with s1:
        with st.container(border=True):
            _card_header("Parameter Sensitivity Grid", "Same Held-Out Seeds")
            if sens_file.exists():
                sens_df = pd.read_csv(sens_file)
                piv = sens_df.pivot(index="gamma_base", columns="spread_tox_mult", values="mean_pnl")
                fig_hm = go.Figure(
                    go.Heatmap(
                        z=piv.values,
                        x=[f"a={c}" for c in piv.columns],
                        y=[f"γ={r}" for r in piv.index],
                        colorscale="Viridis",
                        text=np.round(piv.values, 1),
                        texttemplate="%{text}",
                    )
                )
                fig_hm.update_layout(**_base_layout(p, height=250, show_legend=False))
                st.plotly_chart(fig_hm, width="stretch")
            else:
                st.info("Run `python -m src.benchmark --seeds 50` to generate sensitivity grid.")

    with s2:
        with st.container(border=True):
            _card_header("Per-Tick Decision Latency (us)", "p50 vs p99")
            fig_lat = go.Figure()
            fig_lat.add_trace(
                go.Bar(x=summary_df["agent_name"], y=summary_df["p50_us"], name="p50 (us)", marker_color=p["cyan"])
            )
            fig_lat.add_trace(
                go.Bar(x=summary_df["agent_name"], y=summary_df["p99_us"], name="p99 (us)", marker_color=p["accent"])
            )
            fig_lat.update_layout(**_base_layout(p, height=250, show_legend=True), barmode="group")
            st.plotly_chart(fig_lat, width="stretch")


def _render_leaderboard(p: dict[str, str]) -> None:
    h1, h2, h3 = st.columns([2.2, 1.2, 0.8])
    h1.markdown(
        "<div class='page-title'>Live Tournament Leaderboard</div><div class='page-sub'>Head-to-head trading in a shared order book</div>",
        unsafe_allow_html=True,
    )
    scenario = h2.selectbox("Scenario", list(SCENARIOS.keys()), index=2, key="lb_sc", label_visibility="collapsed")
    seed = int(h3.number_input("Seed", min_value=0, max_value=99999, value=42, step=1, key="lb_seed", label_visibility="collapsed"))

    tourn_file = Path("results") / "tournament_summary.csv"
    if tourn_file.exists():
        with st.container(border=True):
            t_df = pd.read_csv(tourn_file)
            _card_header("Multi-Seed Shared-Book Championship", f"{int(t_df['rounds'].iloc[0])} held-out rounds")
            _render_table(t_df.rename(columns={"sharpe": "sharpe_sqrt252"}), p)

    res = run_cached_tournament(scenario, seed, n_ticks=350)
    rows = []
    for aid, pnls in res.pnl_series.items():
        rows.append(
            {
                "Agent": aid,
                "PnL": pnls[-1],
                "Sharpe (√252)": compute_sharpe(pnls),
                "MaxDD": compute_max_drawdown(pnls),
                "Final Inv": res.inv_series[aid][-1],
                "Fills": res.fill_counts[aid],
            }
        )
    lb_df = pd.DataFrame(rows).sort_values("PnL", ascending=False).reset_index(drop=True)
    lb_df.insert(0, "#", range(1, len(lb_df) + 1))

    with st.container(border=True):
        _card_header("Single-Round Shared-Book Standings", f"{scenario} • seed {seed}")
        _render_table(lb_df, p)

    with st.container(border=True):
        _card_header("Simultaneous Tournament Equity Curves", "Shared Order Book")
        fig = go.Figure()
        line_colors = [p["buy"], p["cyan"], p["accent"], p["sell"]]
        for (aid, pnls), col in zip(res.pnl_series.items(), line_colors):
            fig.add_trace(go.Scatter(x=res.timestamps, y=pnls, name=aid, line=dict(color=col, width=2.3, shape="spline")))
        fig.update_layout(**_base_layout(p, height=290, show_legend=True))
        st.plotly_chart(fig, width="stretch")


PAGES = {
    "live": ("◈  Live Arena", _render_live_arena),
    "risk": ("⛨  Risk & Inventory", _render_risk_inventory),
    "adv": ("⚡  Adversary Lab", _render_adversary_lab),
    "bench": ("▤  Benchmarks", _render_benchmarks),
    "lb": ("🏆  Leaderboard", _render_leaderboard),
}

if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = True
if "active_page" not in st.session_state:
    st.session_state["active_page"] = "live"

with st.sidebar:
    st.markdown(
        """
        <div class='brand-wrap'>
            <div class='brand-logo'>S</div>
            <div>
                <div class='brand-title'>SENTINEL MM</div>
                <div class='brand-sub'>Adversarial Market Maker</div>
            </div>
        </div>
        <div class='sidebar-divider'></div>
        <div class='nav-section'>Workspace</div>
        """,
        unsafe_allow_html=True,
    )

    for key, (label, _) in PAGES.items():
        is_active = st.session_state["active_page"] == key
        if st.button(
            label,
            key=f"nav_{key}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state["active_page"] = key
            st.rerun()

    st.markdown("<div class='sidebar-divider'></div><div class='nav-section'>Appearance</div>", unsafe_allow_html=True)
    dark_mode = st.toggle("🌙 Dark Mode", value=st.session_state["dark_mode"], key="theme_toggle")
    st.session_state["dark_mode"] = dark_mode

palette = _get_palette(st.session_state["dark_mode"])
_inject_theme_css(palette)
_, render_fn = PAGES[st.session_state["active_page"]]
render_fn(palette)
