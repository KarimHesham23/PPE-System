"""Live table of currently-tracked workers."""

import pandas as pd
import streamlit as st

from src.pipeline import FrameStats


def render_worker_table(stats: FrameStats | None):
    if not stats or not stats.workers:
        st.markdown(
            '<div class="empty-state">No workers currently tracked.</div>',
            unsafe_allow_html=True,
        )
        return

    rows = [
        {
            "Worker ID": f"#{w.track_id}",
            "Status": "Compliant" if w.compliant else "Non-Compliant",
            "Missing PPE": ", ".join(w.missing_ppe) if w.missing_ppe else "-",
            "Zone": w.zone or "-",
            "Zone Violation": "Yes" if w.zone_violation else "No",
            "Violation Streak (s)": round(w.current_violation_seconds, 1),
        }
        for w in stats.workers
    ]
    df = pd.DataFrame(rows)

    def highlight_status(row):
        if row["Zone Violation"] == "Yes":
            color = "rgba(208,59,59,0.28)"
        elif row["Status"] == "Non-Compliant":
            color = "rgba(250,178,25,0.18)"
        else:
            color = "rgba(12,163,12,0.15)"
        return [f"background-color: {color}"] * len(row)

    st.dataframe(
        df.style.apply(highlight_status, axis=1),
        width="stretch",
        hide_index=True,
    )
