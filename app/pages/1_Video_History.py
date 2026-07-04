"""Browse, search, and manage previously analyzed videos."""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.components import theme  # noqa: E402
from app.components.history_table import render_overview_table, render_row_actions  # noqa: E402
from app.pipeline_state import get_pipeline  # noqa: E402
from src.analysis import delete_analysis  # noqa: E402

st.set_page_config(
    page_title="Video History - PPE Compliance Monitor",
    page_icon="\U0001F9BA",
    layout="wide",
)
theme.inject_css()
theme.page_header(
    "Video History",
    "Search, review, and manage previously analyzed videos",
    badge="HISTORY",
)

pipeline = get_pipeline()
db = pipeline.db

col_search, col_status = st.columns([3, 1])
search = col_search.text_input("Search by filename", placeholder="e.g. site_entrance.mp4")
status_filter = col_status.selectbox("Status", ["All", "Completed", "Processing", "Pending", "Failed"])
status_value = None if status_filter == "All" else status_filter.lower()

analyses = db.get_analyses(search=search or None, status=status_value)

render_overview_table(analyses)
render_row_actions(analyses, on_delete=lambda analysis_id: delete_analysis(db, analysis_id))
