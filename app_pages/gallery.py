"""Page 9 (Gallery): Visualization Gallery — Interactive 10-View Scientific Showcase."""

from __future__ import annotations

import streamlit as st
import streamlit.components.v1 as components

from src.analysis.cross_section import sample_transect
from src.data.loader import (
    extract_grid_matrices,
    extract_interval_grid,
    get_displacement_dates,
    load_displacement_data,
    load_environment_data,
)
from src.data.preprocessing import build_showcase_feature_matrix
from src.models.prediction import predict_displacement_grid
from src.ui.components import render_page_header
from src.visualization.contours import make_contour_plot
from src.visualization.heatmaps import make_heatmap
from src.visualization.surfaces import (
    make_3d_bar_chart,
    make_3d_point_cloud,
    make_displacement_3d_surface,
    make_overlay_3d_surfaces,
    make_time_distance_3d_surface,
)
from src.visualization.threejs_dem import build_threejs_dem_html


def render() -> None:
    disp_df = load_displacement_data()
    env_df = load_environment_data()
    dates = get_displacement_dates(disp_df)

    render_page_header(
        "Scientific Visualization Gallery",
        "10 interactive Plotly visualizations derived from the numerical displacement arrays and trained ML pipeline (SIMULATED DEMONSTRATION DATA).",
        f"{dates[0]} → {dates[-1]}",
    )

    x_grid, y_grid, elev_grid, latest_disp = extract_grid_matrices(disp_df, dates[-1])
    _, _, _, first_disp = extract_grid_matrices(disp_df, dates[0])
    _, _, _, mid_disp = extract_grid_matrices(disp_df, dates[len(dates) // 2])
    interval_grid = extract_interval_grid(disp_df, dates[-2], dates[-1])

    gallery_choice = st.selectbox(
        "Select Visualization (1–10)",
        [
            "1. 3D Cumulative Displacement Surface",
            "2. Date A vs Date B Overlay Surface",
            "3. Interval Change Surface",
            "4. 3D Displacement Bar / Pillar Chart",
            "5. 3D Time–Distance Surface",
            "6. 3D Spatial Point Cloud (Elevation vs Disp)",
            "7. Displacement Time-Lapse Explorer",
            "8. Filled Contour Map",
            "9. Predicted Future Surface (AI Forecast)",
            "10. What-If Scenario Comparison",
            "11. WebGL 3D DEM & Failure Simulator (Three.js)",
        ],
    )

    if gallery_choice.startswith("1."):
        st.plotly_chart(
            make_displacement_3d_surface(x_grid, y_grid, latest_disp, title=f"3D Cumulative Displacement ({dates[-1]})", height=580),
            use_container_width=True,
        )
    elif gallery_choice.startswith("2."):
        st.plotly_chart(
            make_overlay_3d_surfaces(x_grid, y_grid, mid_disp, latest_disp, dates[len(dates) // 2], dates[-1], height=580),
            use_container_width=True,
        )
    elif gallery_choice.startswith("3."):
        st.plotly_chart(
            make_displacement_3d_surface(x_grid, y_grid, interval_grid, title=f"3D Interval Change ({dates[-2]} → {dates[-1]})", z_label="Interval Δ (cm)", height=580),
            use_container_width=True,
        )
    elif gallery_choice.startswith("4."):
        st.plotly_chart(make_3d_bar_chart(x_grid, y_grid, latest_disp, step=4, height=580), use_container_width=True)
    elif gallery_choice.startswith("5."):
        dists, _, mat = sample_transect(disp_df, dates, (0, 0), (59, 59), n_samples=60)
        st.plotly_chart(make_time_distance_3d_surface(dists, dates, mat, height=580), use_container_width=True)
    elif gallery_choice.startswith("6."):
        st.plotly_chart(make_3d_point_cloud(x_grid, y_grid, elev_grid, latest_disp, height=580), use_container_width=True)
    elif gallery_choice.startswith("7."):
        tl_date = st.select_slider("Time-Lapse Date", options=dates, value=dates[-1])
        _, _, _, tl_grid = extract_grid_matrices(disp_df, tl_date)
        st.plotly_chart(
            make_heatmap(x_grid, y_grid, tl_grid, title=f"Time-Lapse Frame: {tl_date}", zmin=0.0, zmax=float(latest_disp.max()), height=540),
            use_container_width=True,
        )
    elif gallery_choice.startswith("8."):
        st.plotly_chart(make_contour_plot(x_grid, y_grid, latest_disp, title=f"Filled Contour Map ({dates[-1]})", filled=True, height=560), use_container_width=True)
    elif gallery_choice.startswith("9."):
        feats = build_showcase_feature_matrix(disp_df, env_df, dates, target_idx=-1)
        pred_inc, _ = predict_displacement_grid("Gradient Boosting Regressor", feats)
        st.plotly_chart(
            make_displacement_3d_surface(x_grid, y_grid, latest_disp + pred_inc, color_grid=pred_inc, title="Predicted Future Surface (+12d)", z_label="Projected Disp (cm)", colorbar_title="Pred Δ (cm)", height=580),
            use_container_width=True,
        )
    elif gallery_choice.startswith("10."):
        feats_base = build_showcase_feature_matrix(disp_df, env_df, dates, target_idx=-1)
        feats_high = build_showcase_feature_matrix(disp_df, env_df, dates, target_idx=-1, rainfall_12d_override=160.0, soil_moisture_override=75.0)
        p_base, _ = predict_displacement_grid("Gradient Boosting Regressor", feats_base)
        p_high, _ = predict_displacement_grid("Gradient Boosting Regressor", feats_high)
        st.plotly_chart(
            make_heatmap(x_grid, y_grid, p_high - p_base, title="What-If Difference: High Rainfall (160 mm) vs Baseline", colorbar_title="Δ (cm)", colorscale="RdBu_r", height=540),
            use_container_width=True,
        )
    else:
        dem_html = build_threejs_dem_html(elev_grid=elev_grid, disp_grid=latest_disp, date_label=dates[-1], height_px=590)
        components.html(dem_html, height=600, scrolling=False)
