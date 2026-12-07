"""Page 8: Prediction & Alerts — Configurable Demonstration Alert & Velocity Classification."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import COLORS
from src.analysis.alerts import (
    CRUDEN_VARNES_REFERENCE,
    classify_velocity_grid,
    compute_alert_timeline,
    estimate_threshold_crossing,
)
from src.data.loader import extract_grid_matrices, get_displacement_dates, load_displacement_data
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.heatmaps import make_alert_map


def render() -> None:
    disp_df = load_displacement_data()
    dates = get_displacement_dates(disp_df)

    render_page_header(
        "Demonstration Alert & Velocity Analysis",
        "Illustrative threshold comparison, noise-floor filtering, and Cruden & Varnes (1996) velocity reference. Not an operational warning system.",
        f"Latest Interval: {dates[-2]} → {dates[-1]}",
    )

    with st.expander("Configure Illustrative Velocity Thresholds & Noise Floor", expanded=True):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            noise_floor = st.slider("Noise Floor (cm/12d)", 0.0, 0.5, 0.15, 0.05)
        with c2:
            watch_th = st.slider("Watch Threshold (cm/12d)", 0.2, 1.5, 0.4, 0.05)
        with c3:
            elev_th = st.slider("Elevated Threshold (cm/12d)", 0.5, 3.0, 1.0, 0.1)
        with c4:
            crit_th = st.slider("Critical Threshold (cm/12d)", 1.0, 5.0, 1.8, 0.1)

    x_grid, y_grid, _, latest_disp = extract_grid_matrices(disp_df, dates[-1])
    _, _, _, prev_disp = extract_grid_matrices(disp_df, dates[-2])
    _, _, _, prev2_disp = extract_grid_matrices(disp_df, dates[-3])

    latest_vel = latest_disp - prev_disp
    prev_vel = prev_disp - prev2_disp
    latest_accel = latest_vel - prev_vel

    level_grid = classify_velocity_grid(latest_vel, noise_floor, watch_th, elev_th, crit_th)
    timeline_df = compute_alert_timeline(disp_df, dates, noise_floor, watch_th, elev_th, crit_th)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Peak Velocity", f"{latest_vel.max():.3f} cm/12d", f"Mean: {latest_vel.mean():.3f} cm/12d")
    with k2:
        render_kpi_card("Peak Acceleration", f"{latest_accel.max():+.3f} cm/12d²", "Latest interval change")
    with k3:
        render_kpi_card("Elevated + Critical Cells", str(int((level_grid >= 2).sum())), f"Critical: {int((level_grid == 3).sum())}")
    with k4:
        target_cum = st.number_input("Cumulative Ref (cm)", 5.0, 50.0, 20.0, 1.0)
        _, proj_text = estimate_threshold_crossing(float(latest_disp.max()), float(latest_vel.max()), float(target_cum))
        render_kpi_card("Linear Extrapolation", f"{target_cum:.0f} cm ref", proj_text[:46])

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            make_alert_map(x_grid, y_grid, level_grid, title=f"Spatial Alert Map ({dates[-1]}) — ILLUSTRATIVE"),
            use_container_width=True,
        )
    with col2:
        fig_tl = go.Figure()
        fig_tl.add_trace(go.Scatter(x=timeline_df["Date"], y=timeline_df["Watch Cells"], name="Watch", line=dict(color=COLORS["risk_watch"], width=2.2)))
        fig_tl.add_trace(go.Scatter(x=timeline_df["Date"], y=timeline_df["Elevated Cells"], name="Elevated", line=dict(color=COLORS["risk_elevated"], width=2.2)))
        fig_tl.add_trace(go.Scatter(x=timeline_df["Date"], y=timeline_df["Critical Cells"], name="Critical", line=dict(color=COLORS["risk_critical"], width=2.4)))
        fig_tl.update_layout(
            title="Historical Alert Cell Counts Over Time (SIMULATED)",
            paper_bgcolor=COLORS["panel_navy"],
            plot_bgcolor=COLORS["midnight_navy"],
            font=dict(family="Inter, sans-serif", color="#E2E8F0"),
            height=460,
            xaxis_title="Date",
            yaxis_title="Grid Cell Count",
        )
        st.plotly_chart(fig_tl, use_container_width=True)

    st.markdown("### Cruden & Varnes (1996) Velocity Classification Reference")
    st.dataframe(pd.DataFrame(CRUDEN_VARNES_REFERENCE), use_container_width=True, hide_index=True)
    st.warning(
        "Velocity classification describes movement rate only and must NOT be interpreted as a slope-failure prediction or operational early warning."
    )
