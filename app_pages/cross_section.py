"""Page 4: Cross-Section — Interactive Transect Profiling & 3D Time-Distance Surface."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.analysis.cross_section import sample_transect
from src.data.loader import extract_grid_matrices, get_displacement_dates, load_displacement_data
from src.ui.components import render_page_header
from src.visualization.charts import make_cross_section_profile_chart
from src.visualization.heatmaps import make_heatmap
from src.visualization.surfaces import make_time_distance_3d_surface


def render() -> None:
    disp_df = load_displacement_data()
    dates = get_displacement_dates(disp_df)

    render_page_header(
        "Cross-Section Analysis",
        "Select any transect across the 60×60 spatial grid to inspect elevation, multi-date profiles, and 3D time–distance evolution.",
        f"{dates[0]} → {dates[-1]}",
    )

    c1, c2, c3, c4, c5 = st.columns([1.2, 1.0, 1.0, 1.0, 1.0])
    with c1:
        preset = st.selectbox(
            "Transect Mode",
            ["Custom Line", "Horizontal (Fixed Row)", "Vertical (Fixed Column)", "Main Diagonal"],
        )

    if preset == "Horizontal (Fixed Row)":
        row_fixed = st.slider("Row Index (0–59)", 0, 59, 30)
        start_rc, end_rc = (row_fixed, 0), (row_fixed, 59)
    elif preset == "Vertical (Fixed Column)":
        col_fixed = st.slider("Column Index (0–59)", 0, 59, 30)
        start_rc, end_rc = (0, col_fixed), (59, col_fixed)
    elif preset == "Main Diagonal":
        start_rc, end_rc = (0, 0), (59, 59)
    else:
        with c2:
            r0 = st.number_input("Start Row", 0, 59, 10)
        with c3:
            c0 = st.number_input("Start Col", 0, 59, 10)
        with c4:
            r1 = st.number_input("End Row", 0, 59, 50)
        with c5:
            c1_val = st.number_input("End Col", 0, 59, 50)
        start_rc, end_rc = (int(r0), int(c0)), (int(r1), int(c1_val))

    selected_dates = st.multiselect(
        "Timestamps to Compare",
        dates,
        default=[dates[0], dates[2], dates[4], dates[6], dates[-1]],
    )
    if not selected_dates:
        selected_dates = [dates[-1]]

    distances_m, profile_df, time_dist_matrix = sample_transect(
        disp_df, dates, start_rc, end_rc, n_samples=80
    )

    x_grid, y_grid, _, latest_disp = extract_grid_matrices(disp_df, dates[-1])

    col_left, col_right = st.columns([1.0, 1.35])
    with col_left:
        fig_map = make_heatmap(
            x_grid,
            y_grid,
            latest_disp,
            title=f"Transect Location on {dates[-1]} Displacement",
            colorbar_title="Disp (cm)",
            height=400,
        )
        fig_map.add_trace(
            go.Scatter(
                x=profile_df["x_m"],
                y=profile_df["y_m"],
                mode="lines",
                name="Selected Transect",
                line=dict(color="#FFFFFF", width=3, dash="dash"),
            )
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_right:
        fig_prof = make_cross_section_profile_chart(profile_df, selected_dates)
        st.plotly_chart(fig_prof, use_container_width=True)

    st.plotly_chart(
        make_time_distance_3d_surface(distances_m, dates, time_dist_matrix),
        use_container_width=True,
    )

    with st.expander("Point-Level Transect Data", expanded=False):
        st.dataframe(profile_df.round(3), use_container_width=True, hide_index=True)
