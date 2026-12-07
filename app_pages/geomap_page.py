"""Page: Geospatial Map & Local ML Prediction around 23.751556° N, 86.420333° E."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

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
        "Geospatial Satellite Map & Local Prediction",
        f"Interactive map centered at {TARGET_LAT:.6f}° N, {TARGET_LON:.6f}° E (23°45′5.6″N 86°25′13.2″E) connected to spatial & sensor ML predictions.",
        f"Center: {TARGET_LAT:.4f}°N, {TARGET_LON:.4f}°E",
    )

    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.0, 1.0])
    with c1:
        basemap = st.selectbox("Map Layer", ["Satellite Imagery", "OpenStreetMap", "Dark Geospatial"], index=0)
    with c2:
        layer_mode = st.selectbox(
            "Data / Prediction Overlay",
            [
                "ML Predicted +12d Displacement (cm)",
                "Latest Cumulative Displacement (cm)",
                "Terrain Elevation (m)",
            ],
        )
    with c3:
        model_name = st.selectbox("ML Model", list(MODEL_FILES.keys()), index=0)
    with c4:
        show_sensors = st.checkbox("Show Sensor Stations (t6–t15)", value=True)

    s1, s2, s3 = st.columns(3)
    with s1:
        rain_mm = st.slider("12-Day Rainfall (mm)", 0.0, 250.0, float(latest_env["rainfall_previous_12d_mm"]), 5.0)
    with s2:
        temp_c = st.slider("Temperature (°C)", 10.0, 42.0, float(latest_env["temperature_c"]), 0.5)
    with s3:
        soil_m = st.slider("Soil Moisture (%)", 15.0, 95.0, float(latest_env["soil_moisture_pct"]), 1.0)

    cam1, cam2, cam3 = st.columns([1.2, 1.0, 1.0])
    with cam1:
        cam_preset = st.selectbox("Map Camera Angle", list(MAP_CAMERA_PRESETS.keys()), index=0)
    preset_vals = MAP_CAMERA_PRESETS[cam_preset]
    with cam2:
        pitch_val = st.slider("Camera Tilt / Pitch (°)", 0, 60, int(preset_vals["pitch"]), 5)
    with cam3:
        bearing_val = st.slider("Camera Rotation / Bearing (°)", -180, 180, int(preset_vals["bearing"]), 10)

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
        values = pred_grid
        cb_title = "Pred Δ (cm)"
    elif layer_mode == "Latest Cumulative Displacement (cm)":
        values = latest_disp
        cb_title = "Disp (cm)"
    else:
        values = elev_grid
        cb_title = "Elev (m)"

    # Compute value right at center coordinate (row ~ 30, col ~ 30)
    lats, lons = grid_to_target_latlon(disp_df["x_m"].to_numpy(), disp_df["y_m"].to_numpy())
    dist2 = (lats - TARGET_LAT) ** 2 + (lons - TARGET_LON) ** 2
    center_idx = int(np.argmin(dist2))
    center_pred = float(pred_grid.ravel()[center_idx])
    center_cum = float(latest_disp.ravel()[center_idx])

    station_df = None
    if show_sensors:
        s_sum = load_sensor_eval_summary()
        s_feat = load_sensor_features_df()
        rows = []
        for st_id in s_sum["data_quality"]["stations"]:
            st_hist = s_feat[s_feat["stationid"] == st_id].sort_values("dt").reset_index(drop=True)
            fut = recursive_multistep_forecast(st_hist, st_id, horizon_days=5, model_choice="Best Model")
            cur_m = float(st_hist["disp_mag"].iloc[-1])
            fut_m = float(fut["pred_disp_mag"].iloc[-1])
            step_m = float(fut["pred_step"].max())
            status = "CRITICAL SURGE" if step_m >= 0.5 or fut_m >= 5.0 else ("WATCH" if step_m >= 0.15 or fut_m >= 1.5 else "STABLE")
            rows.append(
                {
                    "Station": st_id,
                    "Current disp_mag": cur_m,
                    "5-Day Pred disp_mag": fut_m,
                    "Detector Status": status,
                }
            )
        station_df = pd.DataFrame(rows)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Target Coordinates", f"{TARGET_LAT:.4f}° N", f"{TARGET_LON:.4f}° E")
    with k2:
        render_kpi_card("Center Pred (+12d)", f"{center_pred:.3f} cm", f"Cum: {center_cum:.2f} cm")
    with k3:
        render_kpi_card("Grid Peak Pred (+12d)", f"{pred_grid.max():.3f} cm", f"Mean: {pred_grid.mean():.3f} cm")
    with k4:
        render_kpi_card("Active Sensors", "10 Stations" if show_sensors else "Hidden", "t6–t15 (5d forecast)")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    fig_map = build_geospatial_prediction_map(
        disp_df=disp_df,
        values=values,
        colorbar_title=cb_title,
        title=f"{layer_mode} around {TARGET_LAT:.6f}° N, {TARGET_LON:.6f}° E",
        basemap=basemap,
        station_df=station_df,
        zoom=float(preset_vals["zoom"]),
        pitch=float(pitch_val),
        bearing=float(bearing_val),
        height=610,
    )
    st.plotly_chart(fig_map, use_container_width=True)

    if station_df is not None:
        with st.expander("Real Sensor Station Predictions Around Target Site", expanded=False):
            st.dataframe(station_df.round(3), use_container_width=True, hide_index=True)
