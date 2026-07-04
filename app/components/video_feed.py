"""Live annotated video feed display."""

import cv2
import numpy as np
import streamlit as st


def render_frame(frame: np.ndarray | None, caption: str = ""):
    if frame is None:
        st.markdown(
            '<div class="empty-state">No active feed. Choose a source and '
            'press <b>Start Monitoring</b> in the sidebar.</div>',
            unsafe_allow_html=True,
        )
        return
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    st.markdown('<div class="video-frame-container">', unsafe_allow_html=True)
    st.image(rgb, caption=caption, width="stretch")
    st.markdown("</div>", unsafe_allow_html=True)
