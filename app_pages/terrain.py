"""Page 2: 3D Terrain & Movement — Signature Interactive 3D Surface Explorer."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from src.data.loader import (
    extract_grid_matrices,
    extract_interval_grid,
    get_displacement_dates,
    load_displacement_data,
)
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.surfaces import (
    CAMERA_PRESETS,
    make_displacement_3d_surface,
    make_overlay_3d_surfaces,
)
from src.visualization.threejs_dem import build_threejs_dem_html


def render() -> None:
    disp_df = load_displacement_data()
    dates = get_displacement_dates(disp_df)

    render_page_header(
        "3D Terrain & Movement",
        "Interactive Plotly 3D displacement & elevation surfaces with Date A / Date B comparison (SIMULATED DEMONSTRATION DATA).",
        f"{dates[0]} → {dates[-1]}",
    )

    c1, c2, c3, c4, c5 = st.columns([1.1, 1.1, 1.3, 1.0, 1.0])
    with c1:
        date_a = st.selectbox("Date A (Baseline)", dates, index=0)
    with c2:
        date_b = st.selectbox("Date B (Comparison)", dates, index=len(dates) - 1)
    with c3:
        view_mode = st.selectbox(
            "Surface Mode",
            [
                "Date B Cumulative Displacement",
                "Date A Cumulative Displacement",
                "Overlay Comparison (Date A vs Date B)",
                "Interval Displacement (Date B - Date A)",
                "Terrain Elevation colored by Date B Disp",
            ],
        )
    with c4:
        camera_preset = st.selectbox("Camera Preset", list(CAMERA_PRESETS.keys()), index=0)
    with c5:
        vert_exag = st.slider("Vertical Exaggeration", 0.5, 3.0, 1.2, 0.1)

    x_grid, y_grid, elev_grid, grid_a = extract_grid_matrices(disp_df, date_a)
    _, _, _, grid_b = extract_grid_matrices(disp_df, date_b)
    interval_grid = extract_interval_grid(disp_df, date_a, date_b)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(f"Max Disp ({date_a})", f"{grid_a.max():.2f} cm", f"Mean: {grid_a.mean():.2f} cm")
    with k2:
        render_kpi_card(f"Max Disp ({date_b})", f"{grid_b.max():.2f} cm", f"Mean: {grid_b.mean():.2f} cm")
    with k3:
        render_kpi_card("Max Interval Δ (B - A)", f"{interval_grid.max():.2f} cm", f"Mean Δ: {interval_grid.mean():.3f} cm")
    with k4:
        render_kpi_card("Elevation Span", f"{elev_grid.min():.0f}–{elev_grid.max():.0f} m", "60×60 grid (50 m spacing)")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    tab_plotly, tab_webgl = st.tabs(["📊 Plotly 3D Numerical Surfaces", "🎮 WebGL 3D DEM & Failure Simulator (Three.js)"])

    with tab_plotly:
        if view_mode == "Date B Cumulative Displacement":
            fig = make_displacement_3d_surface(
                x_grid, y_grid, grid_b,
                title=f"3D Cumulative Displacement Surface — {date_b} (SIMULATED)",
                z_label="Cumulative Displacement (cm)",
                vertical_exaggeration=vert_exag,
                camera_preset=camera_preset,
                height=610,
            )
        elif view_mode == "Date A Cumulative Displacement":
            fig = make_displacement_3d_surface(
                x_grid, y_grid, grid_a,
                title=f"3D Cumulative Displacement Surface — {date_a} (SIMULATED)",
                z_label="Cumulative Displacement (cm)",
                vertical_exaggeration=vert_exag,
                camera_preset=camera_preset,
                height=610,
            )
        elif view_mode == "Overlay Comparison (Date A vs Date B)":
            fig = make_overlay_3d_surfaces(
                x_grid, y_grid, grid_a, grid_b,
                label_a=date_a,
                label_b=date_b,
                vertical_exaggeration=vert_exag,
                camera_preset=camera_preset,
                height=610,
            )
        elif view_mode == "Interval Displacement (Date B - Date A)":
            fig = make_displacement_3d_surface(
                x_grid, y_grid, interval_grid,
                title=f"3D Interval Displacement ({date_a} → {date_b}) (SIMULATED)",
                z_label="Interval Displacement (cm)",
                colorbar_title="Interval Δ (cm)",
                vertical_exaggeration=vert_exag,
                camera_preset=camera_preset,
                height=610,
            )
        else:
            fig = make_displacement_3d_surface(
                x_grid, y_grid, elev_grid, color_grid=grid_b,
                title=f"3D Terrain Elevation (m) Colored by {date_b} Displacement (cm) (SIMULATED)",
                z_label="Elevation (m)",
                colorbar_title="Disp (cm)",
                vertical_exaggeration=vert_exag,
                camera_preset=camera_preset,
                height=610,
            )

        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Vertical exaggeration is a visual aspect-ratio control only and does not alter underlying numerical measurements (cm / m)."
        )

    with tab_webgl:
        dem_html = build_threejs_dem_html(elev_grid=elev_grid, disp_grid=grid_b, date_label=date_b, height_px=590)
        components.html(dem_html, height=600, scrolling=False)
        st.caption(
            "Interactive Three.js WebGL DEM: Switch between the Stepped Opencast Bench Failure & Runout simulator and the Sindri 60×60 elevation/displacement mesh. All animations are illustrative simulations."
        )
