"""Detail view for a single stored video analysis: summary, violations,
detection stats, screenshots, timeline, metadata, and processing config."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.components import charts, metrics, theme  # noqa: E402
from app.pipeline_state import get_pipeline  # noqa: E402
from src.settings import get_settings  # noqa: E402

st.set_page_config(
    page_title="Video Details - PPE Compliance Monitor",
    page_icon="\U0001F9BA",
    layout="wide",
)
theme.inject_css()
theme.page_header("Video Details", "Full breakdown of a single video analysis", badge="DETAILS")

pipeline = get_pipeline()
db = pipeline.db
settings = get_settings()

analyses = db.get_analyses()
if not analyses:
    st.markdown(
        '<div class="empty-state">No analyses yet. Start a monitoring session on the '
        '<b>Live Monitoring</b> page to get started.</div>',
        unsafe_allow_html=True,
    )
    st.stop()

analysis_ids = [a["id"] for a in analyses]
selected_id = st.session_state.get("selected_analysis_id")
default_index = analysis_ids.index(selected_id) if selected_id in analysis_ids else 0

labels = {a["id"]: f"{a['filename']} ({a['id']}) - {a['uploaded_at']}" for a in analyses}
chosen_id = st.selectbox(
    "Analysis", analysis_ids, index=default_index, format_func=lambda i: labels[i]
)
st.session_state["selected_analysis_id"] = chosen_id

analysis = db.get_analysis(chosen_id)
if analysis is None:
    st.error("This analysis no longer exists.")
    st.stop()

metrics.render_analysis_summary(analysis)

violations = db.get_violations(analysis_id=chosen_id)

tab_violations, tab_stats, tab_screenshots, tab_meta = st.tabs(
    ["Violations", "Detection Stats & Timeline", "Screenshots", "Metadata & Config"]
)

with tab_violations:
    if not violations:
        st.markdown(
            '<div class="empty-state">No violations logged for this analysis.</div>',
            unsafe_allow_html=True,
        )
    else:
        rows = [
            {
                "Worker ID": f"#{v['worker_id']}",
                "Missing PPE": v["missing_ppe"],
                "Zone": v["zone"] or "-",
                "Timestamp": v["timestamp"],
                "Duration (s)": round(v["duration"], 1),
            }
            for v in violations
        ]
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

with tab_stats:
    col1, col2 = st.columns(2)
    with col1:
        charts.render_missing_ppe_breakdown(violations, settings.ppe_logic.required_ppe)
    with col2:
        charts.render_violation_timeline(violations)

with tab_screenshots:
    snapshot_paths = [v["snapshot_path"] for v in violations if v.get("snapshot_path")]
    if not snapshot_paths:
        st.markdown(
            '<div class="empty-state">No screenshots captured for this analysis.</div>',
            unsafe_allow_html=True,
        )
    else:
        cols = st.columns(4)
        for i, path in enumerate(snapshot_paths):
            if Path(path).exists():
                cols[i % 4].image(path, width="stretch", caption=Path(path).name)

with tab_meta:
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("##### Video Metadata")
        resolution = (
            f"{analysis['width']}x{analysis['height']}" if analysis["width"] and analysis["height"] else "-"
        )
        video_path_note = analysis.get("video_path") or "not recorded (live source)"
        interval = analysis["sample_interval_frames"]
        interval_label = "Every frame" if interval <= 1 else f"Every {interval} frames"
        st.markdown(
            f"- **Filename:** {analysis['filename']}\n"
            f"- **Video file:** {video_path_note}\n"
            f"- **Uploaded:** {analysis['uploaded_at']}\n"
            f"- **Duration:** {(analysis['duration_seconds'] or 0):.1f} s\n"
            f"- **FPS:** {analysis['fps'] or '-'}\n"
            f"- **Resolution:** {resolution}\n"
            f"- **Total frames:** {analysis['total_frames'] or '-'}\n"
            f"- **Processed frames:** {analysis['processed_frames'] or '-'}\n"
            f"- **Sampling interval:** {interval_label}\n"
        )
        if analysis.get("error_message"):
            st.error(f"Last error: {analysis['error_message']}")
    with col2:
        st.markdown("##### Processing Configuration Used")
        if analysis.get("settings_json"):
            st.json(json.loads(analysis["settings_json"]))
        else:
            st.caption("No configuration snapshot recorded for this analysis.")
