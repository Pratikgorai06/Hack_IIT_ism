"""Page 5: Hotspots — Connected-Component Spatial Clustering & Temporal Tracking."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config.settings import COLORS
from src.analysis.hotspots import detect_hotspots
from src.data.loader import extract_grid_matrices, get_displacement_dates, load_displacement_data
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.heatmaps import make_heatmap


def render() -> None:
    disp_df = load_displacement_data()
    dates = get_displacement_dates(disp_df)

    render_page_header(
        "Displacement Hotspots",
        "Spatially connected high-displacement zones identified via 8-connected component clustering (SIMULATED DEMONSTRATION DATA).",
        f"Reference: {dates[-1]}",
    )

    c1, c2, c3 = st.columns([1.1, 1.1, 1.1])
    with c1:
        date_sel = st.selectbox("Analysis Date", dates, index=len(dates) - 1)
    with c2:
        threshold_cm = st.slider("Displacement Threshold (cm)", 1.0, 12.0, 4.0, 0.5)
    with c3:
        min_pixels = st.slider("Minimum Connected Cells", 3, 40, 8, 1)

    date_idx = dates.index(date_sel)
    labeled_grid, summary_df, history_df = detect_hotspots(
        disp_df, dates, date_idx=date_idx, threshold_cm=threshold_cm, min_pixels=min_pixels
    )
    x_grid, y_grid, _, disp_grid = extract_grid_matrices(disp_df, date_sel)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Detected Hotspots", str(len(summary_df)), f"Threshold ≥ {threshold_cm:.1f} cm")
    with k2:
        total_ha = summary_df["Area (ha)"].sum() if not summary_df.empty else 0.0
        render_kpi_card("Total Hotspot Area", f"{total_ha:.2f} ha", f"{int((labeled_grid > 0).sum())} grid cells")
    with k3:
        max_hs = summary_df["Max Disp (cm)"].max() if not summary_df.empty else 0.0
        render_kpi_card("Peak Hotspot Disp", f"{max_hs:.2f} cm", "Simulated grid peak")
    with k4:
        max_rate = summary_df["Latest Rate (cm/12d)"].max() if not summary_df.empty else 0.0
        render_kpi_card("Fastest Hotspot Rate", f"{max_rate:.3f} cm/12d", "Latest 12-day interval")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_hs = make_heatmap(
            x_grid,
            y_grid,
            disp_grid,
            title=f"Hotspot Zones Overlaid on {date_sel} Displacement",
            colorbar_title="Disp (cm)",
            height=440,
        )
        if not summary_df.empty:
            fig_hs.add_trace(
                go.Scatter(
                    x=summary_df["Centroid X (m)"],
                    y=summary_df["Centroid Y (m)"],
                    mode="markers+text",
                    text=summary_df["Hotspot ID"],
                    textposition="top center",
                    textfont=dict(color="#FFFFFF", size=12),
                    marker=dict(size=11, color=COLORS["gold"], symbol="x", line=dict(width=1.5, color="#0B1220")),
                    name="Hotspot Centroid",
                )
            )
        st.plotly_chart(fig_hs, use_container_width=True)

    with col2:
        if not history_df.empty:
            fig_hist = px.line(
                history_df,
                x="Date",
                y="Mean Displacement (cm)",
                color="Hotspot ID",
                markers=True,
                title="Hotspot Mean Displacement Evolution Over Time (SIMULATED)",
            )
            fig_hist.update_layout(
                paper_bgcolor=COLORS["panel_navy"],
                plot_bgcolor=COLORS["midnight_navy"],
                font=dict(family="Inter, sans-serif", color="#E2E8F0"),
                height=440,
            )
            st.plotly_chart(fig_hist, use_container_width=True)
        else:
            st.info("No hotspots exceed the selected threshold and minimum cell count. Lower the threshold to inspect zones.")

    if not summary_df.empty:
        st.markdown("### Hotspot Summary Table")
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.caption(
        "Note: Hotspot classifications are derived purely from connected-component clustering of simulated demonstration data."
    )
