"""Plotly charts for the analytics view: violations over time and the most
common missing-PPE items. Styled to match the dashboard's dark theme tokens:
thin marks, muted gridlines, one axis, fixed categorical color order.
"""

from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components.theme import COLORS, CATEGORICAL_ORDER

_LAYOUT_BASE = dict(
    paper_bgcolor=COLORS["surface"],
    plot_bgcolor=COLORS["surface"],
    font=dict(color=COLORS["ink_secondary"], size=12),
    margin=dict(l=10, r=10, t=40, b=10),
    hoverlabel=dict(bgcolor=COLORS["surface_raised"], font_color=COLORS["ink_primary"]),
)

_AXIS_BASE = dict(
    gridcolor=COLORS["gridline"],
    zerolinecolor=COLORS["baseline"],
    linecolor=COLORS["baseline"],
    tickfont=dict(color=COLORS["ink_muted"]),
)


def render_violations_over_time(violations: list[dict]):
    st.markdown("##### Violations Over Time")
    if not violations:
        st.markdown(
            '<div class="empty-state">No violations logged in this period.</div>',
            unsafe_allow_html=True,
        )
        return

    df = pd.DataFrame(violations)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date
    counts = df.groupby("date").size().reset_index(name="count")

    fig = go.Figure(
        go.Bar(
            x=counts["date"],
            y=counts["count"],
            marker=dict(color=COLORS["cat_blue"], line=dict(width=0)),
            hovertemplate="%{x|%b %d, %Y}<br><b>%{y} violation(s)</b><extra></extra>",
        )
    )
    fig.update_layout(**_LAYOUT_BASE, height=300, bargap=0.35)
    fig.update_xaxes(**_AXIS_BASE, title=None)
    fig.update_yaxes(**_AXIS_BASE, title="Violations", rangemode="tozero")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_missing_ppe_breakdown(violations: list[dict], ppe_items: list[str]):
    st.markdown("##### Most Common Missing PPE")
    if not violations:
        st.markdown(
            '<div class="empty-state">No violations logged in this period.</div>',
            unsafe_allow_html=True,
        )
        return

    color_map = {item: CATEGORICAL_ORDER[i % len(CATEGORICAL_ORDER)] for i, item in enumerate(ppe_items)}

    counter = Counter()
    for v in violations:
        for item in v["missing_ppe"].split(","):
            item = item.strip()
            if item:
                counter[item] += 1

    items = sorted(counter.items(), key=lambda kv: kv[1], reverse=True)
    labels = [i.replace("_", " ").title() for i, _ in items]
    values = [c for _, c in items]
    colors = [color_map.get(i, COLORS["cat_blue"]) for i, _ in items]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="<b>%{y}</b>: %{x} occurrence(s)<extra></extra>",
        )
    )
    fig.update_layout(**_LAYOUT_BASE, height=max(220, 60 * len(labels)))
    fig.update_xaxes(**_AXIS_BASE, title="Occurrences", rangemode="tozero")
    fig.update_yaxes(**_AXIS_BASE, title=None, autorange="reversed")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def render_violation_timeline(violations: list[dict]):
    st.markdown("##### Violation Timeline")
    if not violations:
        st.markdown(
            '<div class="empty-state">No violations logged for this analysis.</div>',
            unsafe_allow_html=True,
        )
        return

    df = pd.DataFrame(violations)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp")

    fig = go.Figure(
        go.Scatter(
            x=df["timestamp"],
            y=[f"#{w}" for w in df["worker_id"]],
            mode="markers",
            marker=dict(color=COLORS["cat_red"], size=10, line=dict(width=0)),
            text=df["missing_ppe"],
            hovertemplate="%{x|%b %d, %H:%M:%S}<br>Worker %{y}<br>Missing: %{text}<extra></extra>",
        )
    )
    fig.update_layout(**_LAYOUT_BASE, height=max(220, 40 * df["worker_id"].nunique()))
    fig.update_xaxes(**_AXIS_BASE, title=None)
    fig.update_yaxes(**_AXIS_BASE, title="Worker")
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
