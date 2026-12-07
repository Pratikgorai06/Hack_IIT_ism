"""Page: Rain & Temp Prediction Lab — Animated 3D Rain, Thermal & ML Simulation."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from config.settings import COLORS
from src.data.loader import (
    extract_grid_matrices,
    get_displacement_dates,
    load_displacement_data,
    load_environment_data,
)
from src.data.preprocessing import build_showcase_feature_matrix
from src.models.prediction import MODEL_FILES, predict_displacement_grid
from src.models.sensor_forecast import (
    load_sensor_eval_summary,
    load_sensor_features_df,
    recursive_multistep_forecast,
)
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.geotech_3d import build_geotech_block_3d_html
from src.visualization.heatmaps import make_heatmap


def render() -> None:
    disp_df = load_displacement_data()
    env_df = load_environment_data()
    dates = get_displacement_dates(disp_df)
    latest_date = dates[-1]
    latest_env = env_df.iloc[-1]

    base_rain = float(latest_env["rainfall_previous_12d_mm"])
    base_temp = float(latest_env["temperature_c"])
    base_sm = float(latest_env["soil_moisture_pct"])

    render_page_header(
        "Rain & Temperature Prediction Lab",
        "Control rainfall, temperature, and soil moisture to drive live ML displacement predictions with 3D rain & slope-failure simulation.",
        f"Base: {latest_date} → +12d Forecast",
    )

    c1, c2, c3, c4 = st.columns([1.15, 1.15, 1.15, 1.0])
    with c1:
        rain_mm = st.slider("🌧️ 12-Day Rainfall (mm)", 0.0, 250.0, max(base_rain, 60.0), 2.0)
    with c2:
        temp_c = st.slider("🌡️ Temperature (°C)", 10.0, 42.0, base_temp, 0.5)
    with c3:
        soil_m = st.slider("💧 Soil Moisture (%)", 15.0, 95.0, max(base_sm, 45.0), 1.0)
    with c4:
        model_name = st.selectbox("ML Model", list(MODEL_FILES.keys()), index=0)

    base_feats = build_showcase_feature_matrix(disp_df, env_df, dates, target_idx=-1)
    sim_feats = build_showcase_feature_matrix(
        disp_df,
        env_df,
        dates,
        target_idx=-1,
        rainfall_12d_override=rain_mm,
        temperature_override=temp_c,
        soil_moisture_override=soil_m,
    )

    base_pred, _ = predict_displacement_grid(model_name, base_feats)
    sim_pred, _ = predict_displacement_grid(model_name, sim_feats)
    diff_pred = sim_pred - base_pred

    x_grid, y_grid, elev_grid, latest_disp = extract_grid_matrices(disp_df, latest_date)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Simulated Rain / Temp", f"{rain_mm:.0f} mm", f"{temp_c:.1f} °C · SM {soil_m:.0f}%")
    with k2:
        render_kpi_card("Max Predicted Δ (+12d)", f"{sim_pred.max():.3f} cm", f"Baseline: {base_pred.max():.3f} cm")
    with k3:
        render_kpi_card("Mean Predicted Δ (+12d)", f"{sim_pred.mean():.3f} cm", f"Diff vs Base: {diff_pred.mean():+.3f} cm")
    with k4:
        render_kpi_card("Peak Scenario Surge", f"{diff_pred.max():+.3f} cm", "ML-computed response")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Multi-step progression frames for the 3D block: Base -> 50% -> 100% of predicted scenario
    f0 = np.maximum(0.0, base_pred)
    f1 = np.maximum(0.0, base_pred + 0.5 * diff_pred)
    f2 = np.maximum(0.0, sim_pred)
    forecast_date = (datetime.strptime(latest_date, "%Y-%m-%d") + timedelta(days=12)).strftime("%Y-%m-%d")

    block_html = build_geotech_block_3d_html(
        elev_grid=elev_grid,
        disp_frames=[f0, f1, f2],
        frame_labels=[f"{latest_date} (Base)", f"Transition (+6d)", f"{forecast_date} (Rain {rain_mm:.0f}mm, {temp_c:.1f}°C)"],
        rain_mm=rain_mm,
        temp_c=temp_c,
        title="3D Rain & Temp ML Forecast Block",
        height_px=620,
    )
    components.html(block_html, height=630, scrolling=False)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            make_heatmap(
                x_grid, y_grid, sim_pred,
                title=f"Predicted +12d Displacement (Rain {rain_mm:.0f} mm, {temp_c:.1f}°C)",
                colorbar_title="Pred Δ (cm)",
                height=420,
            ),
            use_container_width=True,
        )
    with col2:
        st.plotly_chart(
            make_heatmap(
                x_grid, y_grid, diff_pred,
                title="Scenario Difference vs Baseline (cm)",
                colorbar_title="Δ Change (cm)",
                colorscale="RdBu_r",
                height=420,
            ),
            use_container_width=True,
        )

    st.caption(
        "SIMULATED DEMONSTRATION DATA — Predictions are computed live by the trained ML model from your Rainfall, Temperature, and Soil Moisture inputs."
    )

    st.markdown("---")
    st.markdown("### Real Sensor Model Reaction (`datalandslide.csv` — HistGradientBoosting / RF / XGBoost)")
    st.caption("Predict how a real monitoring station reacts over the next 1–14 days under your chosen Rainfall & Temperature conditions, and animate the 3D slope response.")

    s_summary = load_sensor_eval_summary()
    s_df = load_sensor_features_df()
    stations = s_summary["data_quality"]["stations"]

    rc1, rc2, rc3, rc4 = st.columns([1.0, 1.0, 1.0, 1.0])
    with rc1:
        st_id = st.selectbox("Sensor Station", stations, index=0, key="rt_station")
    with rc2:
        horizon = st.slider("Reaction Horizon (Days)", 3, 14, 7, 1, key="rt_horizon")
    with rc3:
        s_rain = st.slider("Sensor Rain Input", 0.0, 50000.0, 12000.0, 500.0, key="rt_srain")
    with rc4:
        s_model = st.selectbox("Sensor ML Model", ["Best Model", "XGBoost", "Random Forest", "HistGradientBoosting"], index=0, key="rt_smodel")

    st_hist = s_df[s_df["stationid"] == st_id].sort_values("dt").reset_index(drop=True)
    hum_def = float(st_hist["humidity"].tail(3).mean())
    frc_def = float(st_hist["forces"].tail(3).mean())

    base_fut = recursive_multistep_forecast(st_hist, st_id, horizon_days=horizon, model_choice=s_model)
    cond_fut = recursive_multistep_forecast(
        st_hist,
        st_id,
        horizon_days=horizon,
        model_choice=s_model,
        rain_override=s_rain,
        temp_override=temp_c,
        moisture_override=soil_m,
        humidity_override=hum_def,
        forces_override=frc_def,
    )

    rk1, rk2, rk3 = st.columns(3)
    with rk1:
        render_kpi_card(f"Station {st_id} Latest Disp", f"{st_hist['disp_mag'].iloc[-1]:.3f}", "Observed magnitude")
    with rk2:
        render_kpi_card("Baseline End Forecast", f"{base_fut['pred_disp_mag'].iloc[-1]:.3f}", f"+{horizon}d persistence")
    with rk3:
        delta_s = float(cond_fut["pred_disp_mag"].iloc[-1] - base_fut["pred_disp_mag"].iloc[-1])
        render_kpi_card("Condition End Forecast", f"{cond_fut['pred_disp_mag'].iloc[-1]:.3f}", f"Reaction vs base: {delta_s:+.3f}")

    fig_react = go.Figure()
    fig_react.add_trace(go.Scatter(x=st_hist["dates_iso"].tail(20), y=st_hist["disp_mag"].tail(20), name="Recent Observed", mode="lines+markers", line=dict(color=COLORS["electric_cyan"], width=2.2)))
    fig_react.add_trace(go.Scatter(x=base_fut["dates_iso"], y=base_fut["pred_disp_mag"], name="Baseline (Persistence)", mode="lines+markers", line=dict(color=COLORS["slate"], width=2.0, dash="dot")))
    fig_react.add_trace(go.Scatter(x=cond_fut["dates_iso"], y=cond_fut["pred_disp_mag"], name=f"Rain/Temp Condition ({s_rain:.0f}, {temp_c:.1f}°C)", mode="lines+markers", line=dict(color=COLORS["gold"], width=2.6, dash="dash"), marker=dict(symbol="diamond", size=7)))
    fig_react.update_layout(
        title=f"Station {st_id}: Predicted Slope Reaction to Rainfall & Temperature (+{horizon} Days, Hypothetical)",
        paper_bgcolor=COLORS["panel_navy"],
        plot_bgcolor=COLORS["midnight_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0"),
        height=380,
        xaxis_title="Date",
        yaxis_title="Displacement Magnitude (disp_mag)",
    )
    st.plotly_chart(fig_react, use_container_width=True)

    # Distinct 3D Vector Cone & Trajectory Reaction Graph for the Real Sensor Station
    fig_vec = go.Figure()
    fig_vec.add_trace(
        go.Scatter3d(
            x=st_hist["dispx"].tail(20),
            y=st_hist["dispy"].tail(20),
            z=st_hist["dispz"].tail(20),
            mode="lines+markers",
            name="Recent Observed (X, Y, Z)",
            line=dict(color=COLORS["electric_cyan"], width=4),
            marker=dict(size=4, color=COLORS["electric_cyan"]),
        )
    )
    fig_vec.add_trace(
        go.Scatter3d(
            x=np.concatenate([[st_hist["dispx"].iloc[-1]], cond_fut["pred_dispx"].to_numpy()]),
            y=np.concatenate([[st_hist["dispy"].iloc[-1]], cond_fut["pred_dispy"].to_numpy()]),
            z=np.concatenate([[st_hist["dispz"].iloc[-1]], cond_fut["pred_dispz"].to_numpy()]),
            mode="lines+markers",
            name=f"Predicted Reaction ({s_rain:.0f} rain, {temp_c:.1f}°C)",
            line=dict(color=COLORS["gold"], width=5, dash="dash"),
            marker=dict(size=6, color=COLORS["gold"], symbol="diamond"),
        )
    )
    # Add 3D directional cone at the final predicted position
    u = float(cond_fut["pred_dispx"].iloc[-1] - st_hist["dispx"].iloc[-1])
    v = float(cond_fut["pred_dispy"].iloc[-1] - st_hist["dispy"].iloc[-1])
    w = float(cond_fut["pred_dispz"].iloc[-1] - st_hist["dispz"].iloc[-1])
    fig_vec.add_trace(
        go.Cone(
            x=[float(cond_fut["pred_dispx"].iloc[-1])],
            y=[float(cond_fut["pred_dispy"].iloc[-1])],
            z=[float(cond_fut["pred_dispz"].iloc[-1])],
            u=[u], v=[v], w=[w],
            sizemode="scaled",
            sizeref=0.4,
            colorscale=[[0, COLORS["risk_critical"]], [1, COLORS["risk_critical"]]],
            showscale=False,
            name="Net Reaction Vector",
        )
    )
    fig_vec.update_layout(
        title=f"Station {st_id}: 3D Vector Cone & Trajectory Reaction (+{horizon} Days)",
        paper_bgcolor=COLORS["panel_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0"),
        height=490,
        scene=dict(
            xaxis=dict(title="dispx", backgroundcolor=COLORS["midnight_navy"]),
            yaxis=dict(title="dispy", backgroundcolor=COLORS["midnight_navy"]),
            zaxis=dict(title="dispz", backgroundcolor=COLORS["midnight_navy"]),
        ),
    )
    st.plotly_chart(fig_vec, use_container_width=True)
