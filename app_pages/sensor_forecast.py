"""Real Sensor Data ML Evaluation, Recursive Multi-Step Forecast & Animated 3D Trajectory."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import COLORS
from src.models.sensor_forecast import (
    load_per_station_metrics,
    load_sensor_eval_summary,
    load_sensor_features_df,
    load_sensor_test_predictions,
    recursive_multistep_forecast,
)
from src.ui.components import render_kpi_card, render_page_header


def _movement_band(mag: float) -> tuple[str, str]:
    """Illustrative movement-magnitude band (NOT a calibrated landslide probability)."""
    if mag < 1.0:
        return "Low (< 1.0)", COLORS["risk_stable"]
    if mag < 5.0:
        return "Moderate (1.0–5.0)", COLORS["risk_watch"]
    return "High (≥ 5.0)", COLORS["risk_critical"]


def render() -> None:
    summary = load_sensor_eval_summary()
    feat_df = load_sensor_features_df()
    per_station_df = load_per_station_metrics()
    test_pred_df = load_sensor_test_predictions()
    dq = summary["data_quality"]

    render_page_header(
        "Real Sensor ML & 3D Trajectory Forecast",
        "Chronological training on datalandslide.csv (XGBoost, Random Forest, HistGradientBoosting) with recursive multi-step forecasting.",
        f"{dq['date_min']} → {dq['date_max']} · {len(dq['stations'])} Stations",
    )

    # Top KPIs
    best_model = summary["best_model"]
    best_test = summary["metrics"][best_model]["test"]
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Valid Sensor Rows", f"{dq['valid_rows']:,}", f"Dropped {dq['dropped_blank_rows']} blank rows")
    with k2:
        render_kpi_card("Best Model (Val RMSE)", best_model, f"Test R²: {best_test['r2']:.4f}")
    with k3:
        render_kpi_card("Best Test MAE", f"{best_test['mae']:.4f}", f"RMSE: {best_test['rmse']:.4f}")
    with k4:
        render_kpi_card("Forecasting Method", "Recursive", "Past-only lags & rolling3")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    # Station & Forecast Controls
    c1, c2, c3, c4 = st.columns([1.0, 1.0, 1.2, 1.2])
    with c1:
        station_id = st.selectbox("Select Station", dq["stations"], index=0)
    with c2:
        horizon_days = st.slider("Forecast Horizon (Days)", 1, 14, 7, 1)
    with c3:
        model_choice = st.selectbox(
            "Forecast Model",
            ["Best Model", "XGBoost", "Random Forest", "HistGradientBoosting"],
            index=0,
        )
    with c4:
        env_mode = st.radio(
            "Future Environmental Assumption",
            ["Persistence (Recent Observed)", "User-Specified Scenario"],
            horizontal=False,
        )

    st_df = feat_df[feat_df["stationid"] == station_id].sort_values("dt").reset_index(drop=True)
    recent_rain = float(st_df["rain"].tail(3).mean())
    recent_temp = float(st_df["temperature"].tail(3).mean())
    recent_moist = float(st_df["moisture"].tail(3).mean())
    recent_hum = float(st_df["humidity"].tail(3).mean())
    recent_force = float(st_df["forces"].tail(3).mean())

    if env_mode == "User-Specified Scenario":
        st.markdown("#### Hypothetical Future Environmental Scenario Inputs")
        s1, s2, s3, s4, s5 = st.columns(5)
        with s1:
            rain_in = st.slider("Rain", 0.0, 50000.0, min(50000.0, recent_rain), 250.0)
        with s2:
            temp_in = st.slider("Temp (°C)", 5.0, 35.0, recent_temp, 0.5)
        with s3:
            moist_in = st.slider("Moisture (%)", 0.0, 100.0, recent_moist, 1.0)
        with s4:
            hum_in = st.slider("Humidity (%)", 20.0, 100.0, recent_hum, 1.0)
        with s5:
            force_in = st.slider("Forces", 0.0, 35.0, min(35.0, recent_force), 0.2)
    else:
        rain_in = temp_in = moist_in = hum_in = force_in = None

    future_df = recursive_multistep_forecast(
        st_df,
        station_id=station_id,
        horizon_days=horizon_days,
        model_choice=model_choice,
        rain_override=rain_in,
        temp_override=temp_in,
        moisture_override=moist_in,
        humidity_override=hum_in,
        forces_override=force_in,
    )

    st.warning(
        f"**HYPOTHETICAL FUTURE FORECAST ({env_mode}):** Future rainfall and soil moisture are unknown. "
        "Predictions are generated via recursive multi-step forecasting and do NOT represent calibrated landslide failure probabilities."
    )

    # 1. Historical + Future Displacement Magnitude Chart
    fig_ts = go.Figure()
    fig_ts.add_trace(
        go.Scatter(
            x=st_df["dates_iso"],
            y=st_df["disp_mag"],
            mode="lines+markers",
            name="Historical Observed Magnitude",
            line=dict(color=COLORS["electric_cyan"], width=2.4),
            marker=dict(size=4),
        )
    )
    connect_x = [st_df["dates_iso"].iloc[-1]] + future_df["dates_iso"].tolist()
    connect_y = [float(st_df["disp_mag"].iloc[-1])] + future_df["pred_disp_mag"].tolist()
    fig_ts.add_trace(
        go.Scatter(
            x=connect_x,
            y=connect_y,
            mode="lines+markers",
            name=f"Hypothetical Forecast (+{horizon_days}d)",
            line=dict(color=COLORS["gold"], width=2.6, dash="dash"),
            marker=dict(size=8, symbol="diamond", color=COLORS["gold"]),
        )
    )
    fig_ts.update_layout(
        title=f"Station {station_id}: Historical Observations & Recursive Future Forecast",
        paper_bgcolor=COLORS["panel_navy"],
        plot_bgcolor=COLORS["midnight_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0"),
        height=400,
        xaxis_title="Date",
        yaxis_title="Displacement Magnitude (disp_mag)",
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    # Illustrative Movement-Magnitude Indicator (strictly separate from regression)
    end_mag = float(future_df["pred_disp_mag"].iloc[-1])
    band_label, band_color = _movement_band(end_mag)
    st.markdown(
        f"""
        <div class="section-card" style="border-left: 4px solid {band_color};">
            <div class="section-title">Illustrative Movement-Magnitude Indicator (Non-Probabilistic)</div>
            <div style="font-size: 13.5px; color: #CBD5E1;">
                Station <b>{station_id}</b> projected end-of-horizon magnitude: <b>{end_mag:.3f}</b>
                &nbsp;·&nbsp; Magnitude Band: <b style="color:{band_color};">{band_label}</b>
                <br><span class="mono-meta">Note: Threshold bands summarize displacement magnitude only; no verified landslide-failure outcome labels exist in datalandslide.csv.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 2. Animated 3D Station Displacement Trajectory (Actual X, Y, Z + Distinct Future Forecast)
    st.markdown(f"### Animated 3D Displacement Trajectory — Station {station_id}")
    hist_x = st_df["dispx"].to_numpy()
    hist_y = st_df["dispy"].to_numpy()
    hist_z = st_df["dispz"].to_numpy()
    hist_dates = st_df["dates_iso"].tolist()

    fut_x = future_df["pred_dispx"].to_numpy()
    fut_y = future_df["pred_dispy"].to_numpy()
    fut_z = future_df["pred_dispz"].to_numpy()
    fut_dates = future_df["dates_iso"].tolist()

    frames = []
    step_stride = max(1, len(hist_x) // 25)
    frame_indices = list(range(1, len(hist_x) + 1, step_stride))
    if frame_indices[-1] != len(hist_x):
        frame_indices.append(len(hist_x))

    for idx in frame_indices:
        frames.append(
            go.Frame(
                name=hist_dates[idx - 1],
                data=[
                    go.Scatter3d(
                        x=hist_x[:idx],
                        y=hist_y[:idx],
                        z=hist_z[:idx],
                        mode="lines+markers",
                        marker=dict(size=4, color=COLORS["electric_cyan"]),
                        line=dict(color=COLORS["electric_cyan"], width=4),
                    ),
                    go.Scatter3d(
                        x=[hist_x[idx - 1]],
                        y=[hist_y[idx - 1]],
                        z=[hist_z[idx - 1]],
                        mode="markers",
                        marker=dict(size=8, color="#FFFFFF", symbol="circle"),
                    ),
                ],
            )
        )

    fig_3d = go.Figure(
        data=[
            go.Scatter3d(
                x=hist_x,
                y=hist_y,
                z=hist_z,
                mode="lines+markers",
                name="Historical Trajectory (Actual X, Y, Z)",
                marker=dict(size=4, color=COLORS["electric_cyan"]),
                line=dict(color=COLORS["electric_cyan"], width=4),
                text=hist_dates,
                hovertemplate="Date: %{text}<br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}<extra></extra>",
            ),
            go.Scatter3d(
                x=[hist_x[-1]],
                y=[hist_y[-1]],
                z=[hist_z[-1]],
                mode="markers",
                name="Latest Observed Position",
                marker=dict(size=7, color="#FFFFFF"),
            ),
            go.Scatter3d(
                x=np.concatenate([[hist_x[-1]], fut_x]),
                y=np.concatenate([[hist_y[-1]], fut_y]),
                z=np.concatenate([[hist_z[-1]], fut_z]),
                mode="lines+markers",
                name="Future Predicted Positions (Hypothetical)",
                marker=dict(size=6, color=COLORS["gold"], symbol="diamond"),
                line=dict(color=COLORS["gold"], width=4, dash="dash"),
                text=[hist_dates[-1]] + fut_dates,
                hovertemplate="Forecast Date: %{text}<br>Pred X: %{x:.3f}<br>Pred Y: %{y:.3f}<br>Pred Z: %{z:.3f}<extra></extra>",
            ),
        ],
        frames=frames,
    )
    fig_3d.update_layout(
        title=f"Station {station_id}: 3D Sensor Displacement Trajectory (Actual vs Future Predicted)",
        paper_bgcolor=COLORS["panel_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0"),
        height=560,
        scene=dict(
            xaxis=dict(title="dispx", backgroundcolor=COLORS["midnight_navy"]),
            yaxis=dict(title="dispy", backgroundcolor=COLORS["midnight_navy"]),
            zaxis=dict(title="dispz", backgroundcolor=COLORS["midnight_navy"]),
        ),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.02,
                y=0.98,
                buttons=[
                    dict(label="▶ Play History", method="animate", args=[None, {"frame": {"duration": 120, "redraw": True}, "fromcurrent": True}]),
                    dict(label="⏸ Pause", method="animate", args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}]),
                ],
            )
        ],
    )
    st.plotly_chart(fig_3d, use_container_width=True)

    # 3. Model Comparison & Per-Station Actual vs Predicted
    st.markdown("### Chronological Model Evaluation (Validation & Held-Out Test Splits)")
    comp_rows = []
    for m_name, splits in summary["metrics"].items():
        if "(" in m_name:
            continue
        comp_rows.append(
            {
                "Model": m_name,
                "Val MAE": round(splits["validation"]["mae"], 4),
                "Val RMSE": round(splits["validation"]["rmse"], 4),
                "Val R²": round(splits["validation"]["r2"], 4),
                "Test MAE": round(splits["test"]["mae"], 4),
                "Test RMSE": round(splits["test"]["rmse"], 4),
                "Test R²": round(splits["test"]["r2"], 4),
            }
        )
    st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st_test = test_pred_df[test_pred_df["stationid"] == station_id]
        fig_avp = go.Figure()
        fig_avp.add_trace(go.Scatter(x=st_test["dates_iso"], y=st_test["disp_mag"], name="Actual (Test)", mode="lines+markers", line=dict(color=COLORS["electric_cyan"], width=2.4)))
        for m_col, clr in [("pred_XGBoost", COLORS["gold"]), ("pred_Random Forest", "#28A66A"), ("pred_HistGradientBoosting", "#ED8735")]:
            if m_col in st_test.columns:
                fig_avp.add_trace(go.Scatter(x=st_test["dates_iso"], y=st_test[m_col], name=m_col.replace("pred_", ""), mode="lines", line=dict(color=clr, width=1.8, dash="dot")))
        fig_avp.update_layout(
            title=f"Station {station_id}: Test Split Actual vs Predicted",
            paper_bgcolor=COLORS["panel_navy"],
            plot_bgcolor=COLORS["midnight_navy"],
            font=dict(family="Inter, sans-serif", color="#E2E8F0"),
            height=380,
            xaxis_title="Test Date",
            yaxis_title="disp_mag",
        )
        st.plotly_chart(fig_avp, use_container_width=True)

    with col_b:
        st.markdown(f"#### Per-Station Test Metrics (`{best_model}`)")
        st.dataframe(
            per_station_df[per_station_df["Model"] == best_model].round(4),
            use_container_width=True,
            hide_index=True,
        )

    with st.expander("Sensor Data Quality & External Reference (datalandslide_predictions.csv)", expanded=False):
        st.markdown(
            f"""
            - **Primary Source:** `data/datasets/datalandslide.csv` (`{dq['raw_rows']}` raw rows, `{dq['dropped_blank_rows']}` blank separator rows removed → `{dq['valid_rows']}` valid rows, `{dq['remaining_nulls']}` remaining nulls).
            - **Chronological Split:** Per-station 70% Train (`{summary['split_counts']['train']}`), 15% Validation (`{summary['split_counts']['validation']}`), 15% Test (`{summary['split_counts']['test']}`).
            - **External Reference (`datalandslide_predictions.csv` Test Metrics):**
              - Existing RF: MAE `{summary['reference_predictions_test_metrics']['Existing RF (ref)']['mae']:.4f}`, RMSE `{summary['reference_predictions_test_metrics']['Existing RF (ref)']['rmse']:.4f}`, R² `{summary['reference_predictions_test_metrics']['Existing RF (ref)']['r2']:.4f}`
              - Existing HGB: MAE `{summary['reference_predictions_test_metrics']['Existing HGB (ref)']['mae']:.4f}`, RMSE `{summary['reference_predictions_test_metrics']['Existing HGB (ref)']['rmse']:.4f}`, R² `{summary['reference_predictions_test_metrics']['Existing HGB (ref)']['r2']:.4f}`
            """
        )
