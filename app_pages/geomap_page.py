"""Page: 360° Geospatial Map & Live ML Prediction around 23.751556° N, 86.420333° E."""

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
from src.models.sensor_forecast import (
    load_sensor_eval_summary,
    load_sensor_features_df,
    recursive_multistep_forecast,
)
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.charts import make_displacement_histogram
from src.visualization.geomap import (
    MAP_CAMERA_PRESETS,
    TARGET_LAT,
    TARGET_LON,
    build_geospatial_prediction_map,
    grid_to_target_latlon,
)


def render() -> None:
    disp_df = load_displacement_data()
    env_df = load_environment_data()
    dates = get_displacement_dates(disp_df)
    latest_env = env_df.iloc[-1]

    render_page_header(
        "360° Geospatial Map & Live Prediction",
        f"Full-scale satellite intelligence centered at {TARGET_LAT:.6f}° N, {TARGET_LON:.6f}° E (23°45′5.6″N 86°25′13.2″E).",
        f"Anchor: {TARGET_LAT:.4f}°N, {TARGET_LON:.4f}°E",
    )

    # Compact, organized Control Deck
    with st.expander("Map Camera, ML Model & Environmental Prediction Controls", expanded=True):
        r1c1, r1c2, r1c3, r1c4 = st.columns([1.1, 1.2, 1.1, 1.0])
        with r1c1:
            basemap = st.selectbox("Map Layer", ["Satellite Imagery", "OpenStreetMap", "Dark Geospatial"], index=0)
        with r1c2:
            layer_mode = st.selectbox(
                "Prediction / Data Overlay",
                [
                    "ML Predicted +12d Displacement (cm)",
                    "Latest Cumulative Displacement (cm)",
                    "Terrain Elevation (m)",
                ],
            )
        with r1c3:
            model_name = st.selectbox("Spatial ML Model", list(MODEL_FILES.keys()), index=0)
        with r1c4:
            cam_preset = st.selectbox("Camera Angle", list(MAP_CAMERA_PRESETS.keys()), index=0)

        preset_vals = MAP_CAMERA_PRESETS[cam_preset]
        r2c1, r2c2, r2c3, r2c4, r2c5 = st.columns([1.0, 1.0, 1.0, 1.0, 1.0])
        with r2c1:
            rain_mm = st.slider("12d Rainfall (mm)", 0.0, 250.0, float(latest_env["rainfall_previous_12d_mm"]), 5.0)
        with r2c2:
            temp_c = st.slider("Temperature (°C)", 10.0, 42.0, float(latest_env["temperature_c"]), 0.5)
        with r2c3:
            soil_m = st.slider("Soil Moisture (%)", 15.0, 95.0, float(latest_env["soil_moisture_pct"]), 1.0)
        with r2c4:
            pitch_val = st.slider("Tilt / Pitch (°)", 0, 60, int(preset_vals["pitch"]), 5)
        with r2c5:
            bearing_val = st.slider("360° Bearing (°)", -180, 180, int(preset_vals["bearing"]), 10)

    # Live ML predictions (both 60x60 spatial grid and 10 real sensor stations)
    feats = build_showcase_feature_matrix(
        disp_df,
        env_df,
        dates,
        target_idx=-1,
        rainfall_12d_override=rain_mm,
        temperature_override=temp_c,
        soil_moisture_override=soil_m,
    )
    pred_grid, _ = predict_displacement_grid(model_name, feats)
    _, _, elev_grid, latest_disp = extract_grid_matrices(disp_df, dates[-1])

    if layer_mode == "ML Predicted +12d Displacement (cm)":
        values, cb_title = pred_grid, "Pred Δ (cm)"
    elif layer_mode == "Latest Cumulative Displacement (cm)":
        values, cb_title = latest_disp, "Disp (cm)"
    else:
        values, cb_title = elev_grid, "Elev (m)"

    lats, lons = grid_to_target_latlon(disp_df["x_m"].to_numpy(), disp_df["y_m"].to_numpy())
    center_idx = int(np.argmin((lats - TARGET_LAT) ** 2 + (lons - TARGET_LON) ** 2))
    center_pred = float(pred_grid.ravel()[center_idx])
    center_cum = float(latest_disp.ravel()[center_idx])

    s_sum = load_sensor_eval_summary()
    s_feat = load_sensor_features_df()
    rows = []
    for st_id in s_sum["data_quality"]["stations"]:
        st_hist = s_feat[s_feat["stationid"] == st_id].sort_values("dt").reset_index(drop=True)
        fut = recursive_multistep_forecast(
            st_hist,
            st_id,
            horizon_days=5,
            model_choice="Best Model",
            rain_override=rain_mm * 100.0,
            temp_override=temp_c,
            moisture_override=soil_m,
        )
        cur_m = float(st_hist["disp_mag"].iloc[-1])
        fut_m = float(fut["pred_disp_mag"].iloc[-1])
        step_m = float(fut["pred_step"].max())
        status = "CRITICAL SURGE" if step_m >= 0.5 or fut_m >= 5.0 else ("WATCH" if step_m >= 0.15 or fut_m >= 1.5 else "STABLE")
        rows.append(
            {
                "Station": st_id,
                "Current disp_mag": round(cur_m, 3),
                "5-Day Pred disp_mag": round(fut_m, 3),
                "Net Change": round(fut_m - cur_m, 3),
                "Detector Status": status,
            }
        )
    station_df = pd.DataFrame(rows)

    # KPI Row
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Target Anchor", f"{TARGET_LAT:.4f}° N", f"{TARGET_LON:.4f}° E")
    with k2:
        render_kpi_card("Anchor Pred (+12d)", f"{center_pred:.3f} cm", f"Cumulative: {center_cum:.2f} cm")
    with k3:
        render_kpi_card("Grid Peak Pred (+12d)", f"{pred_grid.max():.3f} cm", f"Mean: {pred_grid.mean():.3f} cm")
    with k4:
        surge_cnt = int((station_df["Detector Status"] != "STABLE").sum())
        render_kpi_card("Stations Watch/Surge", f"{surge_cnt} / {len(station_df)}", "Live sensor ML forecast")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Large 760px Full-Width 360° Map
    fig_map = build_geospatial_prediction_map(
        disp_df=disp_df,
        values=values,
        colorbar_title=cb_title,
        title=f"{layer_mode} — Click '🔄 360° Orbit' or Right-Drag to Rotate",
        basemap=basemap,
        station_df=station_df,
        zoom=float(preset_vals["zoom"]),
        pitch=float(pitch_val),
        bearing=float(bearing_val),
        enable_360_orbit=True,
        height=760,
    )
    st.plotly_chart(fig_map, use_container_width=True)

    # Synchronized Live Analytics Below Map
    st.markdown("### Synchronized Live Prediction Analytics")
    g1, g2 = st.columns(2)
    with g1:
        fig_st = go.Figure(
            data=[
                go.Bar(name="Current disp_mag", x=station_df["Station"], y=station_df["Current disp_mag"], marker_color=COLORS["slate"]),
                go.Bar(name="5-Day Predicted disp_mag", x=station_df["Station"], y=station_df["5-Day Pred disp_mag"], marker_color=COLORS["electric_cyan"]),
            ]
        )
        fig_st.update_layout(
            barmode="group",
            title=f"Sensor Station Forecast Reaction (Rain {rain_mm:.0f} mm, {temp_c:.1f}°C, SM {soil_m:.0f}%)",
            paper_bgcolor=COLORS["panel_navy"],
            plot_bgcolor=COLORS["midnight_navy"],
            font=dict(family="Inter, sans-serif", color="#E2E8F0"),
            height=350,
            yaxis_title="disp_mag",
        )
        st.plotly_chart(fig_st, use_container_width=True)
    with g2:
        st.plotly_chart(
            make_displacement_histogram(
                values,
                title=f"Distribution of {layer_mode}",
                x_label=cb_title,
            ),
            use_container_width=True,
        )

    st.dataframe(station_df, use_container_width=True, hide_index=True)
