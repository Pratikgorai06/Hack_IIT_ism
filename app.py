"""SlopeSense — Main Streamlit Application Entry Point."""

from __future__ import annotations

import streamlit as st

from app_pages import (
    about,
    alerts,
    cross_section,
    displacement,
    forecast,
    gallery,
    hotspots,
    overview,
    scenarios,
    sensor_forecast,
    terrain,
)
from config.settings import PAGES
from src.ui.components import inject_global_css, render_provenance_banner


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

        st.markdown(
            """
            <div style="margin-top: 24px; padding: 12px; background: rgba(23, 36, 56, 0.7);
                        border: 1px solid rgba(214, 168, 79, 0.35); border-radius: 10px;">
                <div style="font-family: 'JetBrains Mono', monospace; font-size: 10.5px; color: #D6A84F; font-weight: 600;">
                    DATA STATUS
                </div>
                <div style="font-size: 12px; color: #CBD5E1; margin-top: 4px; line-height: 1.4;">
                    SIMULATED DEMONSTRATION DATA<br>
                    60×60 Grid · 10 Dates · 3 ML Models
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_provenance_banner()

    active = st.session_state.active_page
    if active == "Overview":
        overview.render(navigate_to)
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
    elif active == "What-If Scenarios":
        scenarios.render()
    elif active == "Prediction & Alerts":
        alerts.render()
    elif active == "Visualization Gallery":
        gallery.render()
    elif active == "About the Data":
        about.render()


if __name__ == "__main__":
    main()
