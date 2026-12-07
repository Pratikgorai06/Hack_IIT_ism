"""Page 1: Overview — Executive Geospatial Intelligence Landing Page."""

from __future__ import annotations

import numpy as np
import streamlit as st

from src.data.loader import (
    extract_grid_matrices,
    get_displacement_dates,
    load_displacement_data,
    load_environment_data,
    load_reference_images,
    load_pil_image,
)
from src.data.validation import validate_datasets
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.charts import make_rainfall_displacement_timeline
from src.visualization.geomap import build_geospatial_prediction_map


def render(navigate_to) -> None:
    disp_df = load_displacement_data()
    env_df = load_environment_data()
    dates = get_displacement_dates(disp_df)
    val = validate_datasets(disp_df, env_df, dates)

    render_page_header(
        "SlopeSense Geospatial Intelligence",
        "Simulated ground displacement exploration, environmental correlation, and ML scenario forecasting (BIT Sindri study grid).",
        f"{dates[0]} → {dates[-1]} ({len(dates)} timestamps)",
    )

    latest_date = dates[-1]
    prev_date = dates[-2]
    x_grid, y_grid, elev_grid, latest_disp = extract_grid_matrices(disp_df, latest_date)
    _, _, _, prev_disp = extract_grid_matrices(disp_df, prev_date)
    latest_interval = latest_disp - prev_disp
    latest_env = env_df.iloc[-1]

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Grid Points", f"{val['n_points']:,}", f"{val['grid_shape'][0]}×{val['grid_shape'][1]} @ 50 m")
    with c2:
        render_kpi_card("Timestamps", str(len(dates)), "12-day cadence (108 days)")
    with c3:
        render_kpi_card("Max Cumulative Disp", f"{latest_disp.max():.2f} cm", f"As of {latest_date} (Sim)")
    with c4:
        render_kpi_card("Mean Cumulative Disp", f"{latest_disp.mean():.2f} cm", f"Latest Δ: {latest_interval.mean():+.3f} cm")
    with c5:
        render_kpi_card(
            "Latest Env (Sim)",
            f"{latest_env['rainfall_previous_12d_mm']:.0f} mm",
            f"{latest_env['temperature_c']:.1f}°C · SM {latest_env['soil_moisture_pct']:.0f}%",
        )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    col_left, col_right = st.columns([1.15, 1.0])
    with col_left:
        fig_map = build_geospatial_prediction_map(
            disp_df=disp_df,
            values=latest_disp,
            colorbar_title="Disp (cm)",
            title=f"Study Area Map ({latest_date}) — 23.751556° N, 86.420333° E",
            basemap="Satellite Imagery",
            height=420,
        )
        st.plotly_chart(fig_map, use_container_width=True)

    with col_right:
        mean_series = []
        max_series = []
        for d in dates:
            _, _, _, g = extract_grid_matrices(disp_df, d)
            mean_series.append(float(g.mean()))
            max_series.append(float(g.max()))

        fig_timeline = make_rainfall_displacement_timeline(
            dates=dates,
            mean_disp=mean_series,
            max_disp=max_series,
            rainfall_12d=env_df["rainfall_previous_12d_mm"].tolist(),
            soil_moisture=env_df["soil_moisture_pct"].tolist(),
        )
        st.plotly_chart(fig_timeline, use_container_width=True)

    # Quick navigation & Reference image preview
    st.markdown("### Explore Analysis Modules")
    n1, n2, n3, n4 = st.columns(4)
    with n1:
        if st.button("🏔️ Open 3D Terrain & Movement", use_container_width=True):
            navigate_to("3D Terrain & Movement")
    with n2:
        if st.button("🤖 Open AI Forecast", use_container_width=True):
            navigate_to("AI Forecast")
    with n3:
        if st.button("🎛️ Open What-If Scenarios", use_container_width=True):
            navigate_to("What-If Scenarios")
    with n4:
        if st.button("🖼️ Open Visualisation Gallery", use_container_width=True):
            navigate_to("Visualization Gallery")

    with st.expander("Study Area Geographic Reference & Data Validation Status", expanded=False):
        r1, r2 = st.columns([1.2, 1.0])
        with r1:
            st.markdown(
                f"""
                - **Data Status:** `SIMULATED DEMONSTRATION DATA`
                - **Geographic Bounds (Reference Grid):** Lat `{disp_df['lat'].min():.4f}°` to `{disp_df['lat'].max():.4f}°`, Lon `{disp_df['lon'].min():.4f}°` to `{disp_df['lon'].max():.4f}°`
                - **Elevation Range:** `{elev_grid.min():.1f} m` to `{elev_grid.max():.1f} m`
                - **Timestamp Alignment:** `{'Verified' if val['timestamps_aligned'] else 'Mismatch'}` ({len(dates)} dates)
                - **Missing Values:** `{val['missing_values_disp']}` displacement, `{val['missing_values_env']}` environment
                - **Important Note:** The satellite-style PNG maps in the data pack are rendered from the numerical displacement arrays above; they are not raw Sentinel-1 acquisitions or SNAP outputs.
                """
            )
        with r2:
            imgs = load_reference_images()
            if "preview_montage" in imgs:
                st.image(
                    load_pil_image(imgs["preview_montage"]),
                    caption="Rendered preview montage from simulated numerical arrays (SIMULATED DEMONSTRATION DATA)",
                    use_container_width=True,
                )
