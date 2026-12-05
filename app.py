"""Streamlit entry point: `streamlit run app.py`."""

import streamlit as st

from visualization.dashboard import render_dashboard


render_dashboard(st)
