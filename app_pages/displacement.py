"""Page 3: Displacement Analysis — Heatmaps, Contours, Histograms & Date Comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.data.loader import (
    extract_grid_matrices,
    extract_interval_grid,
    get_displacement_dates,
    load_displacement_data,
    load_environment_data,
)
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.charts import make_displacement_histogram
from src.visualization.contours import make_contour_plot
from src.visualization.geotech_3d import build_geotech_block_3d_html
from src.visualization.heatmaps import make_heatmap
from src.visualization.surfaces import (
    CAMERA_PRESETS,
    make_animated_interval_3d_surface,
    make_displacement_3d_surface,
    make_overlay_3d_surfaces,
)


def render() -> None:
    disp_df = load_displacement_data()
    dates = get_displacement_dates(disp_df)

    render_page_header(
        "Displacement Analysis",
        "Heatmaps, contour maps, distributions, and date-wise numerical comparisons (SIMULATED DEMONSTRATION DATA).",
        f"{dates[0]} → {dates[-1]}",
    )

    c1, c2, c3 = st.columns([1.0, 1.0, 1.2])
    with c1:
        date_a = st.selectbox("Start Date (A)", dates, index=0)
    with c2:
        date_b = st.selectbox("Target Date (B)", dates, index=len(dates) - 1)
    with c3:
        contour_style = st.radio("Contour Style", ["Filled Contours", "Line Contours"], horizontal=True)

    x_grid, y_grid, elev_grid, grid_a = extract_grid_matrices(disp_df, date_a)
    _, _, _, grid_b = extract_grid_matrices(disp_df, date_b)
    interval_grid = extract_interval_grid(disp_df, date_a, date_b)
    env_df = load_environment_data()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(f"Max Cumulative ({date_b})", f"{grid_b.max():.2f} cm", f"95th pct: {np.percentile(grid_b, 95):.2f} cm")
    with k2:
        render_kpi_card(f"Mean Cumulative ({date_b})", f"{grid_b.mean():.2f} cm", f"Std: {grid_b.std():.2f} cm")
    with k3:
        render_kpi_card("Max Interval Δ (B - A)", f"{interval_grid.max():.2f} cm", f"Min Δ: {interval_grid.min():.2f} cm")
    with k4:
        render_kpi_card("Mean Interval Δ (B - A)", f"{interval_grid.mean():.3f} cm", f"Active cells (>1 cm): {int((grid_b > 1.0).sum())}")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Signature 3D Date-Range Displacement Simulation
    st.markdown("### 3D Total Displacement Between Selected Dates")
    s1, s2, s3 = st.columns([1.4, 1.0, 1.0])
    with s1:
        sim_mode = st.selectbox(
            "3D Visualization Mode",
            [
                "3D Solid Block & Slip-Surface Animation (Date A → Date B)",
                "Animated Growth Simulation (Plotly 3D Surface)",
                "Total Interval 3D Surface (Date B − Date A)",
                "3D Overlay Comparison (Date A vs Date B)",
            ],
        )
    with s2:
        cam_preset = st.selectbox("3D Camera", list(CAMERA_PRESETS.keys()), index=0)
    with s3:
        v_exag = st.slider("3D Vertical Exaggeration", 0.5, 3.0, 1.3, 0.1)

    idx_a = dates.index(date_a)
    idx_b = dates.index(date_b)
    lo, hi = min(idx_a, idx_b), max(idx_a, idx_b)
    sub_dates = dates[lo : hi + 1]

    if sim_mode == "3D Solid Block & Slip-Surface Animation (Date A → Date B)":
        base_g = extract_grid_matrices(disp_df, sub_dates[0])[3]
        rel_grids = [np.maximum(0.0, extract_grid_matrices(disp_df, d)[3] - base_g) for d in sub_dates]
        env_row = env_df.loc[env_df["timestamp"] == sub_dates[-1]].iloc[0]
        block_html = build_geotech_block_3d_html(
            elev_grid=elev_grid,
            disp_frames=rel_grids,
            frame_labels=sub_dates,
            rain_mm=float(env_row["rainfall_previous_12d_mm"]),
            temp_c=float(env_row["temperature_c"]),
            title=f"Interval Block ({sub_dates[0]} → {sub_dates[-1]})",
            height_px=610,
        )
        components.html(block_html, height=620, scrolling=False)
    elif sim_mode == "Animated Growth Simulation (Plotly 3D Surface)":
        base_g = extract_grid_matrices(disp_df, sub_dates[0])[3]
        rel_grids = [extract_grid_matrices(disp_df, d)[3] - base_g for d in sub_dates]
        fig_3d = make_animated_interval_3d_surface(
            x_grid,
            y_grid,
            sub_dates=sub_dates,
            date_grids=rel_grids,
            title=f"Animated 3D Displacement Growth ({sub_dates[0]} → {sub_dates[-1]}) (SIMULATED)",
            vertical_exaggeration=v_exag,
            camera_preset=cam_preset,
            height=580,
        )
        st.plotly_chart(fig_3d, use_container_width=True)
    elif sim_mode == "Total Interval 3D Surface (Date B − Date A)":
        fig_3d = make_displacement_3d_surface(
            x_grid,
            y_grid,
            interval_grid,
            title=f"3D Total Interval Displacement ({date_a} → {date_b}) (SIMULATED)",
            z_label="Interval Displacement (cm)",
            colorbar_title="Interval Δ (cm)",
            vertical_exaggeration=v_exag,
            camera_preset=cam_preset,
            height=580,
        )
        st.plotly_chart(fig_3d, use_container_width=True)
    else:
        fig_3d = make_overlay_3d_surfaces(
            x_grid,
            y_grid,
            grid_a,
            grid_b,
            label_a=date_a,
            label_b=date_b,
            vertical_exaggeration=v_exag,
            camera_preset=cam_preset,
            height=580,
        )
        st.plotly_chart(fig_3d, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            make_heatmap(
                x_grid, y_grid, grid_b,
                title=f"Cumulative Displacement Heatmap ({date_b})",
                colorbar_title="Disp (cm)",
            ),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            make_heatmap(
                x_grid, y_grid, interval_grid,
                title=f"Interval Displacement Heatmap ({date_a} → {date_b})",
                colorbar_title="Interval Δ (cm)",
            ),
            use_container_width=True,
        )

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(
            make_contour_plot(
                x_grid, y_grid, grid_b,
                title=f"{contour_style} — Cumulative ({date_b})",
                filled=(contour_style == "Filled Contours"),
            ),
            use_container_width=True,
        )
    with col4:
        st.plotly_chart(
            make_displacement_histogram(
                grid_b,
                title=f"Cumulative Displacement Distribution ({date_b})",
                x_label="Cumulative Displacement (cm)",
            ),
            use_container_width=True,
        )

    with st.expander("Date-Wise Summary Statistics Table (All 10 Simulated Timestamps)", expanded=False):
        rows = []
        prev = None
        for d in dates:
            _, _, _, g = extract_grid_matrices(disp_df, d)
            inc = g - prev if prev is not None else np.zeros_like(g)
            rows.append(
                {
                    "Date": d,
                    "Min (cm)": round(float(g.min()), 3),
                    "Mean (cm)": round(float(g.mean()), 3),
                    "95th Pct (cm)": round(float(np.percentile(g, 95)), 3),
                    "Max (cm)": round(float(g.max()), 3),
                    "Mean Interval Δ (cm)": round(float(inc.mean()), 3),
                    "Max Interval Δ (cm)": round(float(inc.max()), 3),
                }
            )
            prev = g
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
