"""Reusable KPI stat-tile row for the live monitoring view."""

import streamlit as st

from app.components.theme import status_for_rate
from src.pipeline import FrameStats


def _tile(label: str, value: str, sub: str = "", status: str | None = None) -> str:
    dot = f'<span class="status-dot dot-{status}"></span>' if status else ""
    sub_html = f'<div class="kpi-sub">{dot}{sub}</div>' if sub else ""
    return (
        f'<div class="kpi-tile">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{sub_html}"
        f"</div>"
    )


def render_kpi_row(stats: FrameStats | None):
    if stats is None:
        tiles = [
            _tile("Active Workers", "--"),
            _tile("Compliant", "--"),
            _tile("Non-Compliant", "--"),
            _tile("Zone Violations", "--"),
            _tile("Compliance Rate", "--"),
        ]
    else:
        rate_pct = stats.compliance_rate * 100
        status = status_for_rate(stats.compliance_rate)
        tiles = [
            _tile("Active Workers", str(stats.active_workers)),
            _tile("Compliant", str(stats.compliant_workers), status="good"),
            _tile(
                "Non-Compliant", str(stats.non_compliant_workers),
                status="critical" if stats.non_compliant_workers else "good",
            ),
            _tile(
                "Zone Violations", str(stats.zone_violations),
                status="critical" if stats.zone_violations else "good",
            ),
            _tile("Compliance Rate", f"{rate_pct:.0f}%", status=status),
        ]

    st.markdown(f'<div class="kpi-row">{"".join(tiles)}</div>', unsafe_allow_html=True)


def render_analysis_summary(analysis: dict):
    """KPI tile row for a single stored video analysis (Video Details page)."""
    duration = analysis.get("duration_seconds") or 0
    rate = analysis.get("compliance_rate")
    status = analysis.get("status", "pending")
    tiles = [
        _tile("Status", status.title()),
        _tile("Violations", str(analysis.get("violation_count", 0))),
        _tile(
            "Compliance Rate",
            f"{rate * 100:.0f}%" if rate is not None else "--",
            status=status_for_rate(rate) if rate is not None else None,
        ),
        _tile("Duration", f"{duration / 60:.1f} min"),
        _tile(
            "Sampling",
            "Every frame" if not analysis.get("sample_interval_frames") or analysis["sample_interval_frames"] <= 1
            else f"Every {analysis['sample_interval_frames']} frames",
        ),
    ]
    st.markdown(f'<div class="kpi-row">{"".join(tiles)}</div>', unsafe_allow_html=True)
