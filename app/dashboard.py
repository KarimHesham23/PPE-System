"""Streamlit presentation layer for the PPE compliance monitoring system.

All detection/tracking/logic lives in src/pipeline.py and friends -- this
file only wires UI components to that pipeline. Run with:

    streamlit run app/dashboard.py

Live Monitoring is a single staged wizard shared by all four sources (Local
Path, RTSP, Webcam, Upload Video): pick a source -> pick a sampling interval
-> Continue -> optionally create zones -> Start Monitoring. Every source runs
through the same live frame-by-frame loop (one frame per Streamlit rerun),
so uploaded/local video plays back with the same real-time preview as
webcam/RTSP, and Stop works identically for all of them. When a session
finishes (source exhausted or Stop clicked), it finalizes into the analyses
table, so Video History shows every source the same way.
"""

import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.components import charts, metrics, sidebar, theme, video_feed, worker_table  # noqa: E402
from app.pipeline_state import get_pipeline  # noqa: E402
from src import analysis  # noqa: E402
from src.settings import get_settings  # noqa: E402
from reports.export import export_csv, export_pdf  # noqa: E402

st.set_page_config(
    page_title="PPE Compliance Monitor",
    page_icon="\U0001F9BA",
    layout="wide",
    initial_sidebar_state="expanded",
)
theme.inject_css()


def _init_state():
    defaults = {
        "running": False,
        "gen": None,
        "last_stats": None,
        "last_frame": None,
        "active_source": None,
        "just_finished_analysis_id": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _finalize(pipeline, analysis_id: str, compliance_rate: float, processed_frames: int):
    """Single place every source reports a finished monitoring session."""
    start_time = st.session_state.workflow_start_time or time.time()
    elapsed = time.time() - start_time
    analysis.finalize_session(pipeline.db, analysis_id, compliance_rate, processed_frames, elapsed)
    st.session_state.just_finished_analysis_id = analysis_id
    sidebar.reset_workflow()
    st.session_state.running = False
    st.session_state.gen = None
    st.session_state.last_frame = None
    st.session_state.last_stats = None


def _fail(pipeline, analysis_id: str, error: Exception):
    pipeline.db.update_analysis(analysis_id, status="failed", error_message=str(error))
    st.session_state.running = False
    st.session_state.gen = None
    st.error(f"Monitoring failed: {error}")


@st.fragment(run_every="0.03s")
def _render_live_frame(pipeline, analysis_id: str):
    """Pulls one frame from the running generator and renders it.

    This is a fragment (not the manual sleep()+st.rerun() loop the app used
    to have) so only this piece of the page re-executes on a timer -- the
    sidebar's Start/Stop buttons live outside it and stay fully responsive
    to clicks instead of racing a self-triggered full-page rerun every
    frame, which is why Stop used to be unreliable.
    """
    if st.session_state.running and st.session_state.gen is not None:
        try:
            frame, stats = next(st.session_state.gen)
            st.session_state.last_frame = frame
            st.session_state.last_stats = stats
        except StopIteration:
            last_stats = st.session_state.last_stats
            compliance_rate = last_stats.compliance_rate if last_stats else 1.0
            processed_frames = (last_stats.frame_index + 1) if last_stats else 0
            _finalize(pipeline, analysis_id, compliance_rate, processed_frames)
            st.rerun()  # default scope="app": refresh the sidebar/stage too
        except Exception as e:
            _fail(pipeline, analysis_id, e)
            st.rerun()

    metrics.render_kpi_row(st.session_state.last_stats)

    video_col, table_col = st.columns([2, 1])
    with video_col:
        caption = (
            f"Source: {st.session_state.active_source}" if st.session_state.active_source else ""
        )
        video_feed.render_frame(st.session_state.last_frame, caption=caption)
    with table_col:
        st.markdown("##### Tracked Workers")
        worker_table.render_worker_table(st.session_state.last_stats)


_init_state()
pipeline = get_pipeline()
settings = get_settings()

theme.page_header(
    "PPE Compliance Monitor",
    "Real-time detection, tracking, and danger-zone compliance for site workers",
)

tab_live, tab_analytics = st.tabs(["Live Monitoring", "Analytics & Reports"])

with tab_live:
    result = sidebar.render_sidebar(settings, pipeline, st.session_state.running)

    pipeline.detector.confidence_threshold = result.confidence
    pipeline.lost_track_timeout_frames = result.lost_track_timeout

    if result.reload_zones_clicked:
        pipeline.reload_zones()
        st.sidebar.success(f"Reloaded {len(pipeline.zones)} zone(s).")

    stage = st.session_state.workflow_stage

    if stage == "select":
        just_finished = st.session_state.pop("just_finished_analysis_id", None)
        if just_finished:
            st.success(
                f"Session saved to Video History (`{just_finished}`). "
                "Open the **Video History** page to review it."
            )
        st.markdown(
            '<div class="empty-state">Choose a source in the sidebar, then '
            'click <b>Continue</b> to begin.</div>',
            unsafe_allow_html=True,
        )

    elif stage == "zone_prompt":
        st.markdown("### Would you like to create detection zones?")
        existing_zone_count = len(pipeline.zones)
        if existing_zone_count:
            zone_note = (
                f"{existing_zone_count} zone(s) from a previous source are currently loaded. "
                "Open the editor to review/adjust them for this source, or skip to monitor with them as-is."
            )
        else:
            zone_note = "No danger zones are configured yet. You can draw them now, or skip and add them later."
        st.caption(zone_note)
        col_yes, col_skip = st.columns(2)
        if col_yes.button("Yes, edit zones", type="primary", width="stretch"):
            st.session_state.zone_editor_return = True
            # Advance past zone_prompt now, so returning from the Zone Editor
            # lands on "ready" (waiting for Start Monitoring) instead of
            # showing this same prompt again.
            st.session_state.workflow_stage = "ready"
            st.switch_page("pages/3_Zone_Editor.py")
        if col_skip.button("Skip", width="stretch"):
            st.session_state.workflow_stage = "ready"
            st.rerun()

    elif stage == "ready":
        analysis_id = st.session_state.workflow_analysis_id
        source = st.session_state.workflow_source
        interval = st.session_state.workflow_interval

        if result.start_clicked:
            pipeline.db.update_analysis(analysis_id, status="processing")
            st.session_state.workflow_start_time = time.time()
            st.session_state.running = True
            st.session_state.active_source = st.session_state.workflow_source_label
            st.session_state.gen = pipeline.run(
                source, sample_interval_frames=interval, analysis_id=analysis_id,
            )
            st.rerun()

        if result.stop_clicked and st.session_state.running:
            last_stats = st.session_state.last_stats
            compliance_rate = last_stats.compliance_rate if last_stats else 1.0
            processed_frames = (last_stats.frame_index + 1) if last_stats else 0
            _finalize(pipeline, analysis_id, compliance_rate, processed_frames)
            st.rerun()

        _render_live_frame(pipeline, analysis_id)

with tab_analytics:
    st.markdown("##### Report Period")
    range_choice = st.radio(
        "Date range", ["Last 24 hours", "Last 7 days", "Last 30 days", "All time"],
        horizontal=True, label_visibility="collapsed",
    )
    now = datetime.now(timezone.utc)
    range_map = {
        "Last 24 hours": now - timedelta(days=1),
        "Last 7 days": now - timedelta(days=7),
        "Last 30 days": now - timedelta(days=30),
        "All time": None,
    }
    start = range_map[range_choice]
    start_iso = start.isoformat() if start else None

    db = pipeline.db
    violations = db.get_violations(start=start_iso)
    stats_summary = db.compliance_stats(start=start_iso)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Monitored Workers", stats_summary["total_workers"])
    s2.metric("Workers With Violations", stats_summary["workers_with_violations"])
    s3.metric("Compliance Rate", f"{stats_summary['compliance_rate'] * 100:.0f}%")
    s4.metric("Total Violation Time", f"{stats_summary['total_violation_seconds'] / 60:.1f} min")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        charts.render_violations_over_time(violations)
    with chart_col2:
        charts.render_missing_ppe_breakdown(violations, settings.ppe_logic.required_ppe)

    st.markdown("##### Export")
    exp_col1, exp_col2 = st.columns(2)
    if exp_col1.button("Export CSV", width="stretch"):
        csv_path = export_csv(db, start=start_iso)
        with open(csv_path, "rb") as f:
            st.download_button(
                "Download CSV", f, file_name=csv_path.name, mime="text/csv",
                width="stretch",
            )
    if exp_col2.button("Export PDF Summary", width="stretch"):
        pdf_path = export_pdf(db, start=start_iso, period_label=range_choice)
        with open(pdf_path, "rb") as f:
            st.download_button(
                "Download PDF", f, file_name=pdf_path.name, mime="application/pdf",
                width="stretch",
            )
