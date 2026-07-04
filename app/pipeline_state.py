"""Shared cached Pipeline resource, imported by dashboard.py and every page
so they all reuse the same loaded model/tracker/db instead of each page
re-loading its own copy."""

import streamlit as st

from src.pipeline import Pipeline


@st.cache_resource(show_spinner="Loading detection model...")
def get_pipeline() -> Pipeline:
    return Pipeline()
