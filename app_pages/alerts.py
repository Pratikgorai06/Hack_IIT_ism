"""Page 8: Prediction & Alerts — Configurable Demonstration Alert & Velocity Classification."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from scipy.ndimage import label

from config.settings import COLORS
from src.analysis.alerts import (
    CRUDEN_VARNES_REFERENCE,
    classify_velocity_grid,
    compute_alert_timeline,
    estimate_threshold_crossing,
)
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
from src.visualization.heatmaps import make_alert_map


def render() -> None:
    disp_df = load_displacement_data()
    env_df = load_environment_data()
    dates = get_displacement_dates(disp_df)

    render_page_header(
        "AI Slope Instability & Failure-Zone Detection",
        "Run your trained ML models to detect critical movement zones, connected instability clusters, and sensor station surges.",
        f"Latest Interval: {dates[-2]} → {dates[-1]}",
    )

    with st.expander("Configure ML Detection Model, Environmental Trigger & Thresholds", expanded=True):
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            model_name = st.selectbox("Trained Spatial ML Model", list(MODEL_FILES.keys()), index=0)
        with m2:
            rain_trigger = st.slider("Test 12d Rainfall (mm)", 0.0, 250.0, float(env_df.iloc[-1]["rainfall_previous_12d_mm"]), 5.0)
        with m3:
            temp_trigger = st.slider("Test Temperature (°C)", 10.0, 42.0, float(env_df.iloc[-1]["temperature_c"]), 0.5)
        with m4:
            sm_trigger = st.slider("Test Soil Moisture (%)", 15.0, 95.0, float(env_df.iloc[-1]["soil_moisture_pct"]), 1.0)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            noise_floor = st.slider("Noise Floor (cm/12d)", 0.0, 0.5, 0.15, 0.05)
        with c2:
            watch_th = st.slider("Watch Threshold (cm/12d)", 0.2, 1.5, 0.4, 0.05)
        with c3:
            elev_th = st.slider("Elevated Threshold (cm/12d)", 0.5, 3.0, 1.0, 0.1)
        with c4:
            crit_th = st.slider("Critical Threshold (cm/12d)", 1.0, 5.0, 1.8, 0.1)

    x_grid, y_grid, elev_grid, latest_disp = extract_grid_matrices(disp_df, dates[-1])
    _, _, _, prev_disp = extract_grid_matrices(disp_df, dates[-2])
    _, _, _, prev2_disp = extract_grid_matrices(disp_df, dates[-3])

    # Run trained ML model to predict next 12-day velocity grid
    feats = build_showcase_feature_matrix(
        disp_df,
        env_df,
        dates,
        target_idx=-1,
        rainfall_12d_override=rain_trigger,
        temperature_override=temp_trigger,
        soil_moisture_override=sm_trigger,
    )
    pred_vel_grid, _ = predict_displacement_grid(model_name, feats)

    latest_vel = latest_disp - prev_disp
    prev_vel = prev_disp - prev2_disp
    latest_accel = pred_vel_grid - latest_vel

    level_grid = classify_velocity_grid(pred_vel_grid, noise_floor, watch_th, elev_th, crit_th)
    timeline_df = compute_alert_timeline(disp_df, dates, noise_floor, watch_th, elev_th, crit_th)

    # Cluster connected Elevated/Critical cells (level >= 2)
    instability_mask = level_grid >= 2
    labeled_zones, n_zones = label(instability_mask, structure=np.ones((3, 3), dtype=int))
    zone_rows = []
    for zid in range(1, n_zones + 1):
        zm = labeled_zones == zid
        n_cells = int(zm.sum())
        if n_cells < 2:
            continue
        max_v = float(pred_vel_grid[zm].max())
        status = "CRITICAL" if max_v >= crit_th else "ELEVATED"
        zone_rows.append(
            {
                "Zone ID": f"FAIL-ZONE-{zid:02d}",
                "Status": status,
                "Grid Cells": n_cells,
                "Area (ha)": round(n_cells * 0.25, 2),
                "Peak Pred Rate (cm/12d)": round(max_v, 3),
                "Mean Pred Rate (cm/12d)": round(float(pred_vel_grid[zm].mean()), 3),
                "Centroid X (m)": round(float(x_grid[zm].mean()), 0),
                "Centroid Y (m)": round(float(y_grid[zm].mean()), 0),
            }
        )
    zones_df = pd.DataFrame(zone_rows)

    crit_cells = int((level_grid == 3).sum())
    elev_cells = int((level_grid == 2).sum())
    if crit_cells > 0:
        st.error(f"🚨 **ML DETECTOR ALERT:** `{crit_cells}` Critical cells and `{elev_cells}` Elevated cells detected by **{model_name}** under the selected conditions.")
    elif elev_cells > 0:
        st.warning(f"⚠️ **ML DETECTOR WATCH:** `{elev_cells}` Elevated movement cells detected by **{model_name}**.")
    else:
        st.success(f"✅ **ML DETECTOR STABLE:** No cells exceed the Elevated (`{elev_th:.2f} cm/12d`) or Critical (`{crit_th:.2f} cm/12d`) thresholds.")

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("ML Peak Pred Rate", f"{pred_vel_grid.max():.3f} cm/12d", f"Mean: {pred_vel_grid.mean():.3f} cm/12d")
    with k2:
        render_kpi_card("Predicted Acceleration", f"{latest_accel.max():+.3f} cm/12d²", "Pred vs latest rate")
    with k3:
        render_kpi_card("Detected Failure Zones", str(len(zones_df)), f"Critical: {crit_cells} · Elevated: {elev_cells}")
    with k4:
        target_cum = st.number_input("Cumulative Ref (cm)", 5.0, 50.0, 20.0, 1.0)
        _, proj_text = estimate_threshold_crossing(float(latest_disp.max()), float(pred_vel_grid.max()), float(target_cum))
        render_kpi_card("Linear Extrapolation", f"{target_cum:.0f} cm ref", proj_text[:46])

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            make_alert_map(x_grid, y_grid, level_grid, title=f"ML-Detected Spatial Instability Map ({model_name})"),
            use_container_width=True,
        )
    with col2:
        fig_tl = go.Figure()
        fig_tl.add_trace(go.Scatter(x=timeline_df["Date"], y=timeline_df["Watch Cells"], name="Watch", line=dict(color=COLORS["risk_watch"], width=2.2)))
        fig_tl.add_trace(go.Scatter(x=timeline_df["Date"], y=timeline_df["Elevated Cells"], name="Elevated", line=dict(color=COLORS["risk_elevated"], width=2.2)))
        fig_tl.add_trace(go.Scatter(x=timeline_df["Date"], y=timeline_df["Critical Cells"], name="Critical", line=dict(color=COLORS["risk_critical"], width=2.4)))
        fig_tl.update_layout(
            title="Historical Alert Cell Counts Over Time",
            paper_bgcolor=COLORS["panel_navy"],
            plot_bgcolor=COLORS["midnight_navy"],
            font=dict(family="Inter, sans-serif", color="#E2E8F0"),
            height=460,
            xaxis_title="Date",
            yaxis_title="Grid Cell Count",
        )
        st.plotly_chart(fig_tl, use_container_width=True)

    if not zones_df.empty:
        st.markdown("### Detected Instability / Failure-Prone Zones")
        st.dataframe(zones_df, use_container_width=True, hide_index=True)

    st.markdown("### 3D Model-Detected Instability Block Simulation")
    det_html = build_geotech_block_3d_html(
        elev_grid=elev_grid,
        disp_frames=[np.maximum(0.0, latest_vel), np.maximum(0.0, pred_vel_grid)],
        frame_labels=["Latest Observed Rate", f"ML Predicted ({model_name})"],
        rain_mm=rain_trigger,
        temp_c=temp_trigger,
        title="ML Failure-Zone 3D Block",
        height_px=520,
    )
    components.html(det_html, height=530, scrolling=False)

    st.markdown("### Real Sensor Station Instability Scan (`datalandslide.csv` — HistGradientBoosting)")
    s_summary = load_sensor_eval_summary()
    s_df = load_sensor_features_df()
    scan_rows = []
    for st_id in s_summary["data_quality"]["stations"]:
        st_hist = s_df[s_df["stationid"] == st_id].sort_values("dt").reset_index(drop=True)
        fut = recursive_multistep_forecast(st_hist, st_id, horizon_days=5, model_choice="Best Model")
        cur_mag = float(st_hist["disp_mag"].iloc[-1])
        fut_mag = float(fut["pred_disp_mag"].iloc[-1])
        max_step = float(fut["pred_step"].max())
        status = "CRITICAL SURGE" if max_step >= 0.5 or fut_mag >= 5.0 else ("WATCH" if max_step >= 0.15 or fut_mag >= 1.5 else "STABLE")
        scan_rows.append(
            {
                "Station": st_id,
                "Current disp_mag": round(cur_mag, 3),
                "5-Day Pred disp_mag": round(fut_mag, 3),
                "Max Pred Step": round(max_step, 3),
                "Detector Status": status,
            }
        )
    st.dataframe(pd.DataFrame(scan_rows), use_container_width=True, hide_index=True)

    st.markdown("### Cruden & Varnes (1996) Velocity Classification Reference")
    st.dataframe(pd.DataFrame(CRUDEN_VARNES_REFERENCE), use_container_width=True, hide_index=True)
    st.warning(
        "Velocity classification describes movement rate only and must NOT be interpreted as a slope-failure prediction or operational early warning."
    )
