"""Page 3: Displacement Analysis — Heatmaps, Contours, Histograms & Date Comparisons."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.data.loader import (
    extract_grid_matrices,
    extract_interval_grid,
    get_displacement_dates,
    load_displacement_data,
)
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.charts import make_displacement_histogram
from src.visualization.contours import make_contour_plot
from src.visualization.heatmaps import make_heatmap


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

    x_grid, y_grid, _, grid_a = extract_grid_matrices(disp_df, date_a)
    _, _, _, grid_b = extract_grid_matrices(disp_df, date_b)
    interval_grid = extract_interval_grid(disp_df, date_a, date_b)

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
