"""SlopeSense — Main Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from app_pages import (
    alerts,
    cross_section,
    displacement,
    forecast,
    gallery,
    geomap_page,
    hotspots,
    overview,
    rain_temp_sim,
    scenarios,
    sensor_forecast,
    terrain,
)
from config.settings import PAGES
from src.ui.components import inject_global_css


st.set_page_config(
    page_title="SlopeSense | Geospatial Intelligence",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def main() -> None:
    inject_global_css()

    if "active_page" not in st.session_state:
        st.session_state.active_page = PAGES[0][0]

    def navigate_to(page_name: str) -> None:
        st.session_state.active_page = page_name
        st.rerun()

    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 8px 4px 14px 4px; border-bottom: 1px solid rgba(255,255,255,0.08); margin-bottom: 12px;">
                <div style="font-size: 20px; font-weight: 700; color: #FFFFFF; letter-spacing: -0.02em;">
                    🛰️ SlopeSense
                </div>
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 11px; color: #42C6D9; margin-top: 2px;">
                    GEOSPATIAL INTELLIGENCE
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page_labels = [f"{icon}  {name}" for name, icon in PAGES]
        page_names = [name for name, _ in PAGES]
        current_idx = page_names.index(st.session_state.active_page)

        selected_label = st.radio(
            "Navigation",
            page_labels,
            index=current_idx,
            label_visibility="collapsed",
        )
        st.session_state.active_page = page_names[page_labels.index(selected_label)]

    active = st.session_state.active_page
    if active == "Overview":
        overview.render(navigate_to)
    elif active == "Geospatial Map":
        geomap_page.render()
    elif active == "3D Terrain & Movement":
        terrain.render()
    elif active == "Displacement Analysis":
        displacement.render()
    elif active == "Cross-Section":
        cross_section.render()
    elif active == "Hotspots":
        hotspots.render()
    elif active == "AI Forecast":
        forecast.render()
    elif active == "Real Sensor Forecast":
        sensor_forecast.render()
    elif active == "Rain & Temp Prediction Lab":
        rain_temp_sim.render()
    elif active == "What-If Scenarios":
        scenarios.render()
    elif active == "Prediction & Alerts":
        alerts.render()
    elif active == "Visualization Gallery":
        gallery.render()


if __name__ == "__main__":
    main()
