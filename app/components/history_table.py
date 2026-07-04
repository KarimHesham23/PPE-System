"""Video History table: overview grid + per-row view/delete actions."""

import pandas as pd
import streamlit as st

STATUS_LABELS = {
    "pending": "Pending",
    "processing": "Processing",
    "completed": "Completed",
    "failed": "Failed",
}


def render_overview_table(analyses: list[dict]) -> None:
    if not analyses:
        st.markdown(
            '<div class="empty-state">No analyses yet. Start a monitoring session on the '
            '<b>Live Monitoring</b> page to get started.</div>',
            unsafe_allow_html=True,
        )
        return

    rows = [
        {
            "ID": a["id"],
            "Filename": a["filename"],
            "Uploaded": a["uploaded_at"],
            "Status": STATUS_LABELS.get(a["status"], a["status"]),
            "Violations": a["violation_count"],
            "Duration (s)": round(a["duration_seconds"], 1) if a["duration_seconds"] else None,
            "Sampling": "Every frame" if a["sample_interval_frames"] <= 1 else f"Every {a['sample_interval_frames']} frames",
        }
        for a in analyses
    ]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


def render_row_actions(analyses: list[dict], on_delete) -> None:
    if not analyses:
        return
    st.markdown("##### Manage")
    for a in analyses:
        col_label, col_view, col_delete = st.columns([4, 1, 1])
        col_label.markdown(f"**{a['filename']}** — `{a['id']}` — {STATUS_LABELS.get(a['status'], a['status'])}")
        if col_view.button("View", key=f"view_{a['id']}", width="stretch"):
            st.session_state["selected_analysis_id"] = a["id"]
            st.switch_page("pages/2_Video_Details.py")
        confirm_key = f"confirm_delete_{a['id']}"
        if col_delete.button("Delete", key=f"delete_{a['id']}", width="stretch"):
            st.session_state[confirm_key] = True
        if st.session_state.get(confirm_key):
            st.warning(f"Delete analysis `{a['id']}` and its stored video/screenshots? This cannot be undone.")
            c1, c2 = st.columns(2)
            if c1.button("Confirm delete", key=f"confirm_yes_{a['id']}", type="primary", width="stretch"):
                on_delete(a["id"])
                st.session_state[confirm_key] = False
                st.rerun()
            if c2.button("Cancel", key=f"confirm_no_{a['id']}", width="stretch"):
                st.session_state[confirm_key] = False
                st.rerun()
