"""Embedded zone editor: click on the reference frame to add polygon
vertices, mirroring the old desktop tool's click/undo/finish/save workflow
directly in the browser (streamlit-drawable-canvas doesn't work against the
installed Streamlit version, so this uses streamlit-image-coordinates
instead -- see plan notes).
"""

import cv2
import numpy as np
import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

from src.zones import Zone, draw_zones_overlay

POINT_COLOR = (0, 255, 255)
LINE_COLOR = (0, 200, 255)


def _frame_to_pil(frame: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def render_zone_editor(frame: np.ndarray, zones: list[Zone]) -> list[Zone]:
    """Renders the click-to-draw editor over `frame` and returns the
    (possibly updated) working zone list. Callers persist it with
    src.zones.save_zones() when the user clicks Save."""
    if "zone_editor_points" not in st.session_state:
        st.session_state.zone_editor_points = []
    if "zone_editor_zones" not in st.session_state:
        st.session_state.zone_editor_zones = list(zones)
    if "zone_editor_last_click" not in st.session_state:
        st.session_state.zone_editor_last_click = None

    zones_state: list[Zone] = st.session_state.zone_editor_zones
    points: list[tuple[int, int]] = st.session_state.zone_editor_points

    preview = draw_zones_overlay(frame, zones_state)
    for i, (x, y) in enumerate(points):
        cv2.circle(preview, (x, y), 5, POINT_COLOR, -1)
        if i > 0:
            cv2.line(preview, points[i - 1], (x, y), LINE_COLOR, 2)
    if len(points) > 2:
        cv2.line(preview, points[-1], points[0], LINE_COLOR, 1)

    pil_image = _frame_to_pil(preview)
    coords = streamlit_image_coordinates(pil_image, key="zone_editor_canvas", width=pil_image.width)

    if coords is not None:
        click_token = (coords.get("x"), coords.get("y"))
        if click_token != st.session_state.zone_editor_last_click:
            st.session_state.zone_editor_last_click = click_token
            points.append((int(coords["x"]), int(coords["y"])))
            st.rerun()

    st.caption(f"Points in progress: {len(points)}. Click on the image above to add a vertex.")

    col_undo, col_clear, col_finish = st.columns(3)
    if col_undo.button("Undo last point", disabled=not points, width="stretch"):
        points.pop()
        st.rerun()
    if col_clear.button("Clear current polygon", disabled=not points, width="stretch"):
        st.session_state.zone_editor_points = []
        st.rerun()
    finish_clicked = col_finish.button("Finish polygon", disabled=len(points) < 3, width="stretch")

    if finish_clicked:
        st.session_state.zone_editor_pending_finish = True

    if st.session_state.get("zone_editor_pending_finish"):
        with st.form("zone_name_form", clear_on_submit=True):
            name = st.text_input("Zone name", value=f"zone_{len(zones_state) + 1}")
            submitted = st.form_submit_button("Add zone")
            if submitted:
                zones_state.append(Zone(name=name or f"zone_{len(zones_state) + 1}", points=list(points)))
                st.session_state.zone_editor_points = []
                st.session_state.zone_editor_pending_finish = False
                st.rerun()

    if zones_state:
        st.markdown("##### Existing Zones")
        for i, zone in enumerate(zones_state):
            col_name, col_delete = st.columns([4, 1])
            col_name.markdown(f"**{zone.name}** — {len(zone.points)} point(s)")
            if col_delete.button("Delete", key=f"delete_zone_{i}", width="stretch"):
                zones_state.pop(i)
                st.rerun()

    return zones_state


def reset_editor_state():
    st.session_state.pop("zone_editor_points", None)
    st.session_state.pop("zone_editor_zones", None)
    st.session_state.pop("zone_editor_last_click", None)
    st.session_state.pop("zone_editor_pending_finish", None)
