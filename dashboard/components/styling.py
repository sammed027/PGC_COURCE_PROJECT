"""Centralized dark-first SaaS styling (Linear / Vercel / Raycast aesthetic) and UI components."""

import html
from typing import Dict, Optional, Sequence, Tuple
import pandas as pd
import streamlit as st

from dashboard.components.icons import lucide_data_uri, lucide_svg


NAV_ICON_MAP: Dict[str, str] = {
    "nav_dashboard": "layout-dashboard",
    "nav_project_demo": "play-circle",
    "nav_model_explorer": "box",
    "nav_live_monitor": "activity",
    "nav_scheduler_configuration": "sliders",
    "nav_queue_management": "layers",
    "nav_performance_analysis": "bar-chart-2",
    "nav_fairness_analysis": "scale",
    "nav_experiment_history": "history",
    "nav_hardware_information": "hard-drive",
    "nav_review_prep": "book-open",
    "nav_about_project": "info",
}


def _build_nav_icon_css() -> str:
    rules = []
    for key, icon_name in NAV_ICON_MAP.items():
        uri = lucide_data_uri(icon_name, stroke_width=1.9)
        rules.append(
            f"""
            .st-key-{key} button p::before {{
                content: "";
                display: inline-block;
                width: 15px;
                height: 15px;
                margin-right: 9px;
                vertical-align: -2px;
                background-color: currentColor;
                -webkit-mask-image: url("{uri}");
                mask-image: url("{uri}");
                -webkit-mask-repeat: no-repeat;
                mask-repeat: no-repeat;
                -webkit-mask-size: contain;
                mask-size: contain;
                flex-shrink: 0;
            }}
            """
        )
    return "\n".join(rules)


def _build_css() -> str:
    nav_icons_css = _build_nav_icon_css()
    return f"""
<style>
    :root {{
        --bg-main: #0B0D12;
        --bg-sidebar: #10131A;
        --bg-card: #151922;
        --bg-secondary: #1B202B;
        --accent-purple: #8B7CFF;
        --accent-teal: #39C6A5;
        --text-main: #F1F3F8;
        --text-muted: #929AAA;
        --border-subtle: #272D39;
        --status-green: #39C6A5;
        --status-amber: #F59E0B;
        --status-red: #EF4444;
    }}

    .stApp {{
        background-color: #0B0D12;
        color: #F1F3F8;
        font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
        font-size: 14.5px;
    }}

    section[data-testid="stSidebar"] {{
        background-color: #10131A;
        border-right: 1px solid #272D39;
        transition: width 180ms ease, transform 180ms ease;
    }}

    section[data-testid="stSidebar"] > div {{
        padding-top: 1.15rem;
        padding-bottom: 1rem;
    }}

    header[data-testid="stHeader"] {{
        background-color: rgba(11, 13, 18, 0.85) !important;
        backdrop-filter: blur(8px);
    }}

    .block-container {{
        padding-top: 3.4rem !important;
        padding-bottom: 2.75rem;
        max-width: 1280px;
        animation: fadeInSoft 180ms ease-out;
    }}

    @keyframes fadeInSoft {{
        from {{ opacity: 0.72; transform: translateY(3px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}

    h1, h2, h3 {{
        color: #F1F3F8 !important;
        letter-spacing: -0.02em;
    }}

    p, li, span, label {{
        color: #F1F3F8;
    }}

    /* Sidebar grouped nav headers */
    .nav-group-label {{
        font-size: 0.69rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #929AAA;
        margin: 0.85rem 0 0.32rem 0.25rem;
    }}

    /* Sidebar nav buttons */
    section[data-testid="stSidebar"] .stButton > button {{
        justify-content: flex-start !important;
        text-align: left !important;
        border-radius: 7px !important;
        padding: 0.42rem 0.7rem !important;
        font-size: 0.86rem !important;
        font-weight: 500 !important;
        min-height: 2.15rem !important;
        transition: background-color 140ms ease, border-color 140ms ease, color 140ms ease !important;
        margin-bottom: 0.12rem !important;
    }}

    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] {{
        background-color: transparent !important;
        border: 1px solid transparent !important;
        color: #929AAA !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"] p {{
        color: #929AAA !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover {{
        background-color: #1B202B !important;
        color: #F1F3F8 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover p {{
        color: #F1F3F8 !important;
    }}

    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background-color: rgba(139, 124, 255, 0.14) !important;
        border: 1px solid rgba(139, 124, 255, 0.45) !important;
        box-shadow: inset 3px 0 0 #8B7CFF !important;
        color: #F1F3F8 !important;
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] p {{
        color: #F1F3F8 !important;
        font-weight: 600 !important;
    }}

    /* Main area buttons */
    .stMain .stButton > button[kind="primary"],
    .stMain .stFormSubmitButton > button {{
        background-color: #8B7CFF !important;
        border: 1px solid #8B7CFF !important;
        color: #0B0D12 !important;
        font-weight: 600 !important;
        border-radius: 8px !important;
        transition: filter 140ms ease, transform 120ms ease !important;
    }}
    .stMain .stButton > button[kind="primary"] p,
    .stMain .stFormSubmitButton > button p {{
        color: #0B0D12 !important;
    }}
    .stMain .stButton > button[kind="primary"]:hover,
    .stMain .stFormSubmitButton > button:hover {{
        filter: brightness(1.08);
    }}
    .stMain .stButton > button[kind="secondary"] {{
        background-color: #1B202B !important;
        border: 1px solid #272D39 !important;
        color: #F1F3F8 !important;
        border-radius: 8px !important;
        transition: border-color 140ms ease, background-color 140ms ease !important;
    }}
    .stMain .stButton > button[kind="secondary"]:hover {{
        border-color: #8B7CFF !important;
        background-color: #202634 !important;
    }}

    /* Page header */
    .saas-header {{
        display: flex;
        flex-wrap: wrap;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        border-bottom: 1px solid #272D39;
        padding-bottom: 0.9rem;
        margin-bottom: 1.25rem;
    }}
    .saas-title {{
        font-size: 1.55rem;
        font-weight: 650;
        color: #F1F3F8;
        margin: 0;
        line-height: 1.25;
        letter-spacing: -0.02em;
    }}
    .saas-subtitle {{
        font-size: 0.9rem;
        color: #929AAA;
        margin-top: 0.25rem;
    }}

    /* Cards */
    .saas-card {{
        background-color: #151922;
        border: 1px solid #272D39;
        border-radius: 10px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.85rem;
        transition: border-color 160ms ease, background-color 160ms ease, transform 160ms ease;
    }}
    .kpi-card-equal {{
        min-height: 126px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }}
    .saas-card:hover {{
        border-color: #363E4F;
    }}
    .saas-card-selected {{
        border-color: rgba(139, 124, 255, 0.75) !important;
        background-color: rgba(139, 124, 255, 0.06);
    }}

    .kpi-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.55rem;
    }}
    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 500;
        color: #929AAA;
    }}
    .kpi-icon {{
        width: 28px;
        height: 28px;
        border-radius: 7px;
        background-color: #1B202B;
        border: 1px solid #272D39;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #8B7CFF;
    }}
    .kpi-value {{
        font-size: 1.55rem;
        font-weight: 650;
        color: #F1F3F8;
        line-height: 1.2;
        font-variant-numeric: tabular-nums;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: #929AAA;
        margin-top: 0.32rem;
    }}

    /* Status badges */
    .badge {{
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 0.24rem 0.62rem;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 550;
        line-height: 1.2;
        white-space: nowrap;
        border: 1px solid #272D39;
        background-color: #1B202B;
        color: #F1F3F8;
    }}
    .badge-dot {{
        width: 7px;
        height: 7px;
        border-radius: 999px;
        display: inline-block;
    }}
    .badge-green {{
        background-color: rgba(57, 198, 165, 0.12);
        border-color: rgba(57, 198, 165, 0.35);
        color: #39C6A5;
    }}
    .badge-purple {{
        background-color: rgba(139, 124, 255, 0.14);
        border-color: rgba(139, 124, 255, 0.42);
        color: #C4BCFF;
    }}
    .badge-amber {{
        background-color: rgba(245, 158, 11, 0.12);
        border-color: rgba(245, 158, 11, 0.35);
        color: #FBBF24;
    }}
    .badge-red {{
        background-color: rgba(239, 68, 68, 0.12);
        border-color: rgba(239, 68, 68, 0.35);
        color: #F87171;
    }}
    .badge-muted {{
        background-color: #1B202B;
        border-color: #272D39;
        color: #929AAA;
    }}

    /* Queue card progress bar */
    .q-progress-track {{
        width: 100%;
        height: 6px;
        background-color: #1B202B;
        border-radius: 999px;
        overflow: hidden;
        margin-top: 0.55rem;
        border: 1px solid #272D39;
    }}
    .q-progress-fill {{
        height: 100%;
        border-radius: 999px;
        transition: width 220ms ease;
    }}

    /* Subtle callout */
    .saas-note {{
        background-color: #151922;
        border: 1px solid #272D39;
        border-left: 3px solid #8B7CFF;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin: 0.65rem 0 1rem 0;
        font-size: 0.88rem;
        line-height: 1.55;
        color: #CBD5E1;
    }}
    .saas-note strong {{
        color: #F1F3F8;
    }}

    /* Clean SaaS Table */
    .saas-table-wrap {{
        width: 100%;
        overflow-x: auto;
        border: 1px solid #272D39;
        border-radius: 10px;
        background-color: #151922;
        margin-bottom: 1rem;
    }}
    table.saas-table {{
        width: 100%;
        border-collapse: collapse;
        font-size: 0.86rem;
        color: #F1F3F8;
        font-variant-numeric: tabular-nums;
    }}
    table.saas-table th {{
        background-color: #10131A;
        color: #929AAA;
        text-align: left;
        font-weight: 600;
        font-size: 0.76rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        padding: 0.68rem 0.9rem;
        border-bottom: 1px solid #272D39;
        white-space: nowrap;
    }}
    table.saas-table td {{
        padding: 0.62rem 0.85rem;
        border-bottom: 1px solid #1E2430;
        color: #F1F3F8;
        white-space: normal;
        word-break: break-word;
        line-height: 1.4;
    }}
    table.saas-table tr:last-child td {{
        border-bottom: none;
    }}
    table.saas-table tbody tr:hover td {{
        background-color: #1B202B;
    }}

    /* Section divider label */
    .section-kicker {{
        font-size: 0.82rem;
        font-weight: 600;
        color: #F1F3F8;
        margin: 0.9rem 0 0.5rem 0;
    }}

    /* Empty state */
    .empty-state {{
        background-color: #151922;
        border: 1px dashed #272D39;
        border-radius: 10px;
        padding: 1.6rem 1.2rem;
        text-align: center;
        color: #929AAA;
        font-size: 0.88rem;
        margin: 0.6rem 0 1rem 0;
    }}
    .empty-state-title {{
        color: #F1F3F8;
        font-weight: 600;
        font-size: 0.95rem;
        margin-bottom: 0.25rem;
    }}

    /* Responsive adjustments */
    @media (max-width: 900px) {{
        .block-container {{
            padding-left: 1rem;
            padding-right: 1rem;
        }}
        .kpi-value {{
            font-size: 1.32rem;
        }}
    }}
    @media (max-width: 640px) {{
        .saas-title {{
            font-size: 1.3rem;
        }}
        .saas-card {{
            padding: 0.85rem 0.9rem;
        }}
    }}

    {nav_icons_css}
</style>
"""


def inject_custom_css() -> None:
    """Inject centralized dark SaaS CSS into Streamlit."""
    st.markdown(_build_css(), unsafe_allow_html=True)


def render_page_header(title: str, subtitle: str, right_html: str = "") -> None:
    """Render a clean Linear/Vercel-inspired page header."""
    right_block = f'<div style="display:flex; align-items:center; gap:0.5rem; flex-wrap:wrap;">{right_html}</div>' if right_html else ""
    st.markdown(
        f"""
        <div class="saas-header">
            <div>
                <h1 class="saas-title">{html.escape(title)}</h1>
                <div class="saas-subtitle">{html.escape(subtitle)}</div>
            </div>
            {right_block}
        </div>
        """,
        unsafe_allow_html=True,
    )


def badge_html(label: str, variant: str = "muted", dot: bool = False) -> str:
    """Return HTML for a compact semantic status badge."""
    dot_colors = {
        "green": "#39C6A5",
        "purple": "#8B7CFF",
        "amber": "#F59E0B",
        "red": "#EF4444",
        "muted": "#929AAA",
    }
    dot_el = (
        f'<span class="badge-dot" style="background:{dot_colors.get(variant, "#929AAA")};"></span>'
        if dot
        else ""
    )
    return f'<span class="badge badge-{variant}">{dot_el}{html.escape(label)}</span>'


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    icon: str = "activity",
    accent_color: str = "#8B7CFF",
) -> None:
    """Render a compact dark KPI card with Lucide icon."""
    icon_svg = lucide_svg(icon, size=15, color=accent_color)
    sub_html = f'<div class="kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    st.markdown(
        f"""
        <div class="saas-card kpi-card-equal">
            <div class="kpi-top">
                <span class="kpi-label">{html.escape(label)}</span>
                <span class="kpi-icon">{icon_svg}</span>
            </div>
            <div>
                <div class="kpi-value">{html.escape(value)}</div>
                {sub_html}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_note(title: str, body: str) -> None:
    """Render a subtle purple-bordered insight/explanation block."""
    st.markdown(
        f'<div class="saas-note"><strong>{html.escape(title)}</strong> {html.escape(body)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a clean empty state instead of fabricated metrics or blank charts."""
    st.markdown(
        f"""
        <div class="empty-state">
            <div class="empty-state-title">{html.escape(title)}</div>
            <div>{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_clean_table(df: pd.DataFrame, max_rows: int = 30) -> None:
    """Render a responsive, tabular-nums dark HTML table."""
    if df is None or df.empty:
        render_empty_state("No records available", "Run an experiment or live batch to populate this table.")
        return

    display_df = df.head(max_rows)
    headers = "".join(f"<th>{html.escape(str(col))}</th>" for col in display_df.columns)
    rows_html = []
    for _, row in display_df.iterrows():
        cells = []
        for col, val in zip(display_df.columns, row.values):
            val_str = str(val)
            if str(col).lower() == "status":
                upper = val_str.upper()
                if upper in ("COMPLETED", "COMPILED", "OK", "READY"):
                    cells.append(f"<td>{badge_html(val_str, 'green', dot=True)}</td>")
                    continue
                if upper in ("FAILED", "ERROR"):
                    cells.append(f"<td>{badge_html(val_str, 'red', dot=True)}</td>")
                    continue
                if upper in ("PENDING", "RUNNING", "DISPATCHED"):
                    cells.append(f"<td>{badge_html(val_str, 'purple', dot=True)}</td>")
                    continue
            cells.append(f"<td>{html.escape(val_str)}</td>")
        rows_html.append(f"<tr>{''.join(cells)}</tr>")

    table_html = (
        '<div class="saas-table-wrap"><table class="saas-table">'
        f"<thead><tr>{headers}</tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody>"
        "</table></div>"
    )
    st.markdown(table_html, unsafe_allow_html=True)
