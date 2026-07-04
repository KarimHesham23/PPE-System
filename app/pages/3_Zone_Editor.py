"""Embedded danger-zone editor: draw, edit, save, and delete zones directly
in the dashboard, over a frame grabbed from a previous analysis or an
uploaded reference image. Replaces the old standalone tools/draw_zones.py."""

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.components import theme  # noqa: E402
from app.components.zone_canvas import render_zone_editor, reset_editor_state  # noqa: E402
from app.pipeline_state import get_pipeline  # noqa: E402
from src.zones import grab_frame, load_zones, save_zones  # noqa: E402

st.set_page_config(
    page_title="Zone Editor - PPE Compliance Monitor",
    page_icon="\U0001F9BA",
    layout="wide",
)
theme.inject_css()
theme.page_header(
    "Zone Editor",
    "Draw and manage danger zones without leaving the dashboard",
    badge="ZONES",
)

pipeline = get_pipeline()
db = pipeline.db

return_to_dashboard = bool(st.session_state.get("zone_editor_return"))
pending_source = st.session_state.get("workflow_source")

frame: np.ndarray | None = None

if return_to_dashboard and pending_source is not None:
    st.caption(f"Using a frame from the source you just selected: **{st.session_state.get('workflow_source_label')}**")
    try:
        frame = grab_frame(str(pending_source))
    except Exception as e:
        st.error(f"Could not grab a frame from the selected source: {e}")

if frame is None:
    st.markdown("##### Reference Frame")
    frame_source = st.radio(
        "Frame source", ["From a previous analysis", "Upload a reference image"],
        horizontal=True, label_visibility="collapsed",
    )

    if frame_source == "From a previous analysis":
        analyses = [a for a in db.get_analyses() if a.get("video_path")]
        if not analyses:
            st.info("No stored analyses yet. Start a monitoring session from the Live "
                     "Monitoring page first, or use a reference image instead.")
        else:
            labels = {a["id"]: f"{a['filename']} ({a['id']})" for a in analyses}
            chosen_id = st.selectbox("Analysis", [a["id"] for a in analyses], format_func=lambda i: labels[i])
            chosen = next(a for a in analyses if a["id"] == chosen_id)
            total_frames = chosen.get("total_frames") or 1
            frame_index = st.slider("Frame index", min_value=0, max_value=max(0, total_frames - 1), value=0)
            try:
                frame = grab_frame(chosen["video_path"], frame_index)
            except Exception as e:
                st.error(f"Could not read frame: {e}")
    else:
        uploaded_image = st.file_uploader("Reference image", type=["jpg", "jpeg", "png", "bmp"])
        if uploaded_image is not None:
            file_bytes = np.frombuffer(uploaded_image.getbuffer(), dtype=np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

if frame is None:
    st.stop()

if "zone_editor_zones" not in st.session_state:
    st.session_state.zone_editor_zones = load_zones()

working_zones = render_zone_editor(frame, st.session_state.zone_editor_zones)

st.divider()
col_save, col_reload = st.columns(2)
if col_save.button("Save zones", type="primary", width="stretch"):
    save_zones(working_zones)
    pipeline.reload_zones()
    reset_editor_state()
    if return_to_dashboard:
        st.session_state.zone_editor_return = False
        st.switch_page("dashboard.py")
    else:
        st.success(f"Saved {len(working_zones)} zone(s). Live Monitoring will use them immediately.")
        st.rerun()
if col_reload.button("Discard changes / reload from disk", width="stretch"):
    reset_editor_state()
    st.rerun()
