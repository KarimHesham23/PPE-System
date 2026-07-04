"""Sidebar: staged monitoring wizard (source -> interval -> continue -> ready)
plus live-adjustable detection/tracking controls.

The wizard state (workflow_stage, workflow_source, ...) lives in
st.session_state so it survives navigation to the Zone Editor page and back
-- the user never has to re-upload a video or reselect settings mid-workflow.
"""

from dataclasses import dataclass

import streamlit as st

from src.analysis import new_analysis_id, persist_upload, probe_video
from src.settings import Settings
from src.zones import save_zones

SAMPLE_PRESETS = {
    "Every frame": 1,
    "Every 5 frames": 5,
    "Every 15 frames": 15,
    "Every 30 frames": 30,
}
LOST_TRACK_PRESETS = [15, 30, 60, 90, 150]

_SOURCE_TYPE_KEYS = {
    "Local Path / RTSP": "local_path",
    "Webcam": "webcam",
    "Upload Video": "upload",
}


@dataclass
class SidebarResult:
    confidence: float
    lost_track_timeout: int
    start_clicked: bool
    stop_clicked: bool
    reload_zones_clicked: bool


def init_workflow_state():
    defaults = {
        "workflow_stage": "select",
        "workflow_source_type": None,
        "workflow_source": None,
        "workflow_source_label": None,
        "workflow_interval": 1,
        "workflow_analysis_id": None,
        "workflow_start_time": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_workflow():
    st.session_state.workflow_stage = "select"
    st.session_state.workflow_source_type = None
    st.session_state.workflow_source = None
    st.session_state.workflow_source_label = None
    st.session_state.workflow_interval = 1
    st.session_state.workflow_analysis_id = None
    st.session_state.workflow_start_time = None


def render_sidebar(settings: Settings, pipeline, is_running: bool) -> SidebarResult:
    init_workflow_state()
    stage = st.session_state.workflow_stage

    st.sidebar.markdown("### Source")
    if stage == "select":
        _render_source_selection(settings, pipeline)
    elif stage == "zone_prompt":
        st.sidebar.info("Choose whether to create detection zones in the main panel to continue.")
    else:
        _render_ready_summary(is_running)
        if not is_running and st.sidebar.button("Change source", width="stretch"):
            reset_workflow()
            st.rerun()

    st.sidebar.markdown("### Detection")
    confidence = st.sidebar.slider(
        "Confidence threshold", min_value=0.05, max_value=0.95,
        value=float(settings.model.confidence_threshold), step=0.05,
    )
    required = ", ".join(settings.ppe_logic.required_ppe)
    st.sidebar.caption(f"Required PPE: **{required}**")

    st.sidebar.markdown("### Tracking")
    default_timeout = int(settings.tracker.lost_track_timeout_frames)
    if default_timeout not in LOST_TRACK_PRESETS:
        default_timeout = min(LOST_TRACK_PRESETS, key=lambda v: abs(v - default_timeout))
    lost_track_timeout = st.sidebar.select_slider(
        "Lost Track Timeout", options=LOST_TRACK_PRESETS, value=default_timeout,
        format_func=lambda f: f"{f} frames",
    )
    st.sidebar.caption("How many consecutive frames a temporarily lost/occluded worker keeps their ID and history for.")

    st.sidebar.markdown("### Controls")
    col1, col2 = st.sidebar.columns(2)
    start_clicked = col1.button(
        "Start Monitoring", disabled=is_running or stage != "ready", width="stretch"
    )
    stop_clicked = col2.button("Stop", disabled=not is_running, width="stretch")

    st.sidebar.markdown("### Zones")
    zones_snapshot = list(pipeline.zones)
    if not zones_snapshot:
        st.sidebar.caption("No danger zones loaded. Create them on the **Zone Editor** page.")
    else:
        for i, zone in enumerate(zones_snapshot):
            zcol_name, zcol_remove = st.sidebar.columns([3, 1])
            zcol_name.caption(zone.name)
            if zcol_remove.button("Remove", key=f"sidebar_remove_zone_{i}", width="stretch"):
                remaining = [z for j, z in enumerate(pipeline.zones) if j != i]
                save_zones(remaining)
                pipeline.reload_zones()
                st.rerun()
    reload_zones_clicked = st.sidebar.button("Reload Zones", width="stretch")

    return SidebarResult(
        confidence=confidence,
        lost_track_timeout=int(lost_track_timeout),
        start_clicked=start_clicked,
        stop_clicked=stop_clicked,
        reload_zones_clicked=reload_zones_clicked,
    )


def _render_source_selection(settings: Settings, pipeline):
    source_type = st.sidebar.radio(
        "Input source", list(_SOURCE_TYPE_KEYS), label_visibility="collapsed",
    )

    text_value: str | None = None
    webcam_index: int | None = None
    uploaded = None

    if source_type == "Local Path / RTSP":
        text_value = st.sidebar.text_input(
            "File path or RTSP URL", placeholder="rtsp://... or C:\\videos\\clip.mp4",
        ) or None
    elif source_type == "Webcam":
        webcam_index = st.sidebar.number_input("Webcam index", min_value=0, max_value=10, value=0, step=1)
    else:
        st.sidebar.markdown("**Upload Video**")
        uploaded = st.sidebar.file_uploader("Choose File", type=["mp4", "avi", "mov", "mkv"])

    st.sidebar.markdown("##### Sampling Interval")
    preset_label = st.sidebar.selectbox(
        "Processing interval", list(SAMPLE_PRESETS), index=0, label_visibility="collapsed"
    )
    interval = SAMPLE_PRESETS[preset_label]
    st.sidebar.caption(f"Selected: **{preset_label}**")

    ready_to_continue = text_value is not None or webcam_index is not None or uploaded is not None
    if not st.sidebar.button("Continue", disabled=not ready_to_continue, type="primary", width="stretch"):
        return

    analysis_id = new_analysis_id()
    type_key = _SOURCE_TYPE_KEYS[source_type]

    source: str | int
    source_label: str
    video_path = fps = width = height = duration_seconds = total_frames = None

    if type_key == "upload":
        dest = persist_upload(uploaded.getbuffer(), uploaded.name, analysis_id, settings)
        meta = probe_video(dest)
        video_path, source = str(dest), str(dest)
        source_label = uploaded.name
        fps, width, height = meta.fps, meta.width, meta.height
        duration_seconds, total_frames = meta.duration_seconds, meta.total_frames
    elif type_key == "webcam":
        source = int(webcam_index)
        source_label = f"Webcam #{webcam_index}"
    else:  # local_path (file or RTSP/stream URL)
        source = text_value
        source_label = text_value
        try:
            meta = probe_video(source)
            fps, width, height = meta.fps, meta.width, meta.height
            duration_seconds, total_frames = meta.duration_seconds, meta.total_frames
            video_path = source
        except Exception:
            pass  # unreachable path/stream: proceed without probed metadata

    pipeline.db.create_analysis(
        id=analysis_id,
        filename=source_label,
        video_path=video_path,
        sample_interval_frames=interval,
        fps=fps, width=width, height=height,
        duration_seconds=duration_seconds, total_frames=total_frames,
        settings_json=settings.model_dump_json(),
        status="pending",
    )

    st.session_state.workflow_source_type = type_key
    st.session_state.workflow_source = source
    st.session_state.workflow_source_label = source_label
    st.session_state.workflow_interval = interval
    st.session_state.workflow_analysis_id = analysis_id
    # Always offer the zone step for a new source -- zones drawn for a
    # previous camera/video shouldn't get silently reused without a chance
    # to confirm/adjust them for this one.
    st.session_state.workflow_stage = "zone_prompt"
    st.rerun()


def _render_ready_summary(is_running: bool):
    st.sidebar.caption(f"**Source:** {st.session_state.workflow_source_label}")
    interval = st.session_state.workflow_interval
    interval_label = "Every frame" if interval <= 1 else f"Every {interval} frames"
    st.sidebar.caption(f"**Sampling:** {interval_label}")
    if is_running:
        st.sidebar.caption("**Status:** Monitoring in progress...")
