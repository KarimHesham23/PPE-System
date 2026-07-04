"""Design tokens + CSS injection for the industrial safety monitoring theme.

Committed to a single dark "control room" theme (see .streamlit/config.toml)
rather than following the OS light/dark toggle -- standard practice for a
dedicated monitoring dashboard. All hex values come from the dataviz skill's
dark-surface palette so charts, KPI tiles, and status badges share one
validated set of tokens.
"""

import streamlit as st

COLORS = {
    "page": "#0d0d0d",
    "surface": "#1a1a19",
    "surface_raised": "#232322",
    "ink_primary": "#ffffff",
    "ink_secondary": "#c3c2b7",
    "ink_muted": "#898781",
    "gridline": "#2c2c2a",
    "baseline": "#383835",
    "border": "rgba(255,255,255,0.10)",
    # categorical (fixed order -- never cycled/reassigned)
    "cat_blue": "#3987e5",
    "cat_aqua": "#199e70",
    "cat_yellow": "#c98500",
    "cat_green": "#008300",
    "cat_violet": "#9085e9",
    "cat_red": "#e66767",
    "cat_magenta": "#d55181",
    "cat_orange": "#d95926",
    # status (fixed roles -- never reused as series colors)
    "good": "#0ca30c",
    "warning": "#fab219",
    "serious": "#ec835a",
    "critical": "#d03b3b",
}

CATEGORICAL_ORDER = [
    COLORS["cat_blue"], COLORS["cat_aqua"], COLORS["cat_yellow"], COLORS["cat_green"],
    COLORS["cat_violet"], COLORS["cat_red"], COLORS["cat_magenta"], COLORS["cat_orange"],
]


def status_for_rate(rate: float) -> str:
    """Map a 0-1 compliance rate to a status role."""
    if rate >= 0.9:
        return "good"
    if rate >= 0.7:
        return "warning"
    if rate >= 0.4:
        return "serious"
    return "critical"


def inject_css():
    c = COLORS
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {c['page']};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {c['surface']};
            border-right: 1px solid {c['border']};
        }}
        h1, h2, h3, h4 {{
            font-weight: 600;
            letter-spacing: -0.01em;
        }}
        .ppe-header {{
            display: flex;
            align-items: center;
            gap: 0.75rem;
            padding: 0.25rem 0 1.25rem 0;
            border-bottom: 1px solid {c['border']};
            margin-bottom: 1.5rem;
        }}
        .ppe-header .badge {{
            font-size: 0.7rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            text-transform: uppercase;
            color: {c['ink_primary']};
            background: {c['cat_blue']};
            padding: 0.2rem 0.55rem;
            border-radius: 999px;
        }}
        .ppe-header .subtitle {{
            color: {c['ink_secondary']};
            font-size: 0.9rem;
        }}
        .kpi-row {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
            gap: 0.75rem;
            margin-bottom: 1.25rem;
        }}
        .kpi-tile {{
            background: {c['surface']};
            border: 1px solid {c['border']};
            border-radius: 10px;
            padding: 0.9rem 1rem;
        }}
        .kpi-tile .kpi-label {{
            color: {c['ink_muted']};
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }}
        .kpi-tile .kpi-value {{
            color: {c['ink_primary']};
            font-size: 1.9rem;
            font-weight: 700;
            line-height: 1.1;
        }}
        .kpi-tile .kpi-sub {{
            margin-top: 0.3rem;
            font-size: 0.78rem;
            color: {c['ink_secondary']};
        }}
        .status-dot {{
            display: inline-block;
            width: 9px;
            height: 9px;
            border-radius: 50%;
            margin-right: 6px;
            vertical-align: middle;
        }}
        .status-good {{ color: {c['good']}; }}
        .status-warning {{ color: {c['warning']}; }}
        .status-serious {{ color: {c['serious']}; }}
        .status-critical {{ color: {c['critical']}; }}
        .dot-good {{ background: {c['good']}; }}
        .dot-warning {{ background: {c['warning']}; }}
        .dot-serious {{ background: {c['serious']}; }}
        .dot-critical {{ background: {c['critical']}; }}
        .video-frame-container {{
            background: {c['surface']};
            border: 1px solid {c['border']};
            border-radius: 10px;
            padding: 0.5rem;
        }}
        .empty-state {{
            color: {c['ink_muted']};
            text-align: center;
            padding: 3rem 1rem;
            border: 1px dashed {c['border']};
            border-radius: 10px;
            background: {c['surface']};
        }}
        section[data-testid="stSidebar"] .stButton button {{
            width: 100%;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, badge: str = "LIVE SYSTEM"):
    st.markdown(
        f"""
        <div class="ppe-header">
            <span class="badge">{badge}</span>
            <div>
                <div style="font-size:1.35rem; font-weight:700;">{title}</div>
                <div class="subtitle">{subtitle}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
