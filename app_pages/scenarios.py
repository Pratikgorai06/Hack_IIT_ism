"""Page 7: What-If Scenarios — Interactive ML Environmental Scenario Laboratory."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import COLORS
from src.data.loader import (
    extract_grid_matrices,
    get_displacement_dates,
    load_displacement_data,
    load_environment_data,
)
from src.data.preprocessing import build_showcase_feature_matrix
from src.models.prediction import MODEL_FILES, predict_displacement_grid
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.heatmaps import make_heatmap
from src.visualization.surfaces import make_displacement_3d_surface


def render() -> None:
    disp_df = load_displacement_data()
    env_df = load_environment_data()
    dates = get_displacement_dates(disp_df)
    latest_env = env_df.iloc[-1]

    base_rain = float(latest_env["rainfall_previous_12d_mm"])
    base_temp = float(latest_env["temperature_c"])
    base_sm = float(latest_env["soil_moisture_pct"])

    render_page_header(
        "What-If Scenario Laboratory",
        "Perturb environmental inputs, reconstruct the 14-feature matrix, and run the trained ML model to compare against baseline.",
        f"Base State: {dates[-1]}",
    )

    if "whatif_rain" not in st.session_state:
        st.session_state.whatif_rain = base_rain
        st.session_state.whatif_temp = base_temp
        st.session_state.whatif_sm = base_sm

    with st.container():
        c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.1, 0.9])
        with c1:
            rain_val = st.slider(
                "12-Day Rainfall (mm)",
                min_value=0.0,
                max_value=250.0,
                value=float(st.session_state.whatif_rain),
                step=2.0,
            )
        with c2:
            temp_val = st.slider(
                "Temperature (°C)",
                min_value=15.0,
                max_value=42.0,
                value=float(st.session_state.whatif_temp),
                step=0.5,
            )
        with c3:
            sm_val = st.slider(
                "Soil Moisture (%)",
                min_value=15.0,
                max_value=95.0,
                value=float(st.session_state.whatif_sm),
                step=1.0,
            )
        with c4:
            model_name = st.selectbox("ML Model", list(MODEL_FILES.keys()), index=0)
            if st.button("↺ Reset to Baseline", use_container_width=True):
                st.session_state.whatif_rain = base_rain
                st.session_state.whatif_temp = base_temp
                st.session_state.whatif_sm = base_sm
                st.rerun()

    st.session_state.whatif_rain = rain_val
    st.session_state.whatif_temp = temp_val
    st.session_state.whatif_sm = sm_val

    # Run trained ML model on baseline vs modified feature matrices
    base_features = build_showcase_feature_matrix(disp_df, env_df, dates, target_idx=-1)
    mod_features = build_showcase_feature_matrix(
        disp_df,
        env_df,
        dates,
        target_idx=-1,
        rainfall_12d_override=rain_val,
        temperature_override=temp_val,
        soil_moisture_override=sm_val,
    )

    base_pred, _ = predict_displacement_grid(model_name, base_features)
    mod_pred, _ = predict_displacement_grid(model_name, mod_features)
    diff_pred = mod_pred - base_pred

    x_grid, y_grid, _, _ = extract_grid_matrices(disp_df, dates[-1])

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Baseline Max Pred Δ", f"{base_pred.max():.3f} cm", f"Mean: {base_pred.mean():.3f} cm")
    with k2:
        render_kpi_card("Scenario Max Pred Δ", f"{mod_pred.max():.3f} cm", f"Mean: {mod_pred.mean():.3f} cm")
    with k3:
        render_kpi_card("Max Scenario Difference", f"{diff_pred.max():+.3f} cm", f"Min Diff: {diff_pred.min():+.3f} cm")
    with k4:
        render_kpi_card("Mean Scenario Difference", f"{diff_pred.mean():+.3f} cm", "Model-computed response")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    zmax_shared = float(max(base_pred.max(), mod_pred.max()))
    zmin_shared = float(min(base_pred.min(), mod_pred.min()))

    s1, s2 = st.columns(2)
    with s1:
        st.plotly_chart(
            make_displacement_3d_surface(
                x_grid, y_grid, base_pred,
                title=f"Baseline Scenario 3D Surface (Rain {base_rain:.0f} mm, SM {base_sm:.0f}%)",
                z_label="Predicted Increment (cm)",
                colorbar_title="Pred Δ (cm)",
                cmin=zmin_shared,
                cmax=zmax_shared,
                height=470,
            ),
            use_container_width=True,
        )
    with s2:
        st.plotly_chart(
            make_displacement_3d_surface(
                x_grid, y_grid, mod_pred,
                title=f"Modified Scenario 3D Surface (Rain {rain_val:.0f} mm, SM {sm_val:.0f}%)",
                z_label="Predicted Increment (cm)",
                colorbar_title="Pred Δ (cm)",
                cmin=zmin_shared,
                cmax=zmax_shared,
                height=470,
            ),
            use_container_width=True,
        )

    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(
            make_heatmap(
                x_grid, y_grid, diff_pred,
                title="Spatial Difference Heatmap (Modified − Baseline, cm)",
                colorbar_title="Δ Change (cm)",
                colorscale="RdBu_r",
                height=420,
            ),
            use_container_width=True,
        )
    with d2:
        comp_df = pd.DataFrame(
            {
                "Metric": ["Mean Predicted (cm)", "95th Percentile (cm)", "Max Predicted (cm)"],
                "Baseline": [float(base_pred.mean()), float(np.percentile(base_pred, 95)), float(base_pred.max())],
                "Modified": [float(mod_pred.mean()), float(np.percentile(mod_pred, 95)), float(mod_pred.max())],
            }
        )
        fig_bar = go.Figure(
            data=[
                go.Bar(name="Baseline", x=comp_df["Metric"], y=comp_df["Baseline"], marker_color=COLORS["slate"]),
                go.Bar(name="Modified Scenario", x=comp_df["Metric"], y=comp_df["Modified"], marker_color=COLORS["electric_cyan"]),
            ]
        )
        fig_bar.update_layout(
            barmode="group",
            title="Baseline vs Modified Scenario Statistics (cm / 12d)",
            paper_bgcolor=COLORS["panel_navy"],
            plot_bgcolor=COLORS["midnight_navy"],
            font=dict(family="Inter, sans-serif", color="#E2E8F0"),
            height=420,
            yaxis_title="Predicted Increment (cm)",
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    st.caption(
        "Simulated What-If Experiment: Predictions are computed live by passing the modified feature matrix through the trained ML model."
    )
