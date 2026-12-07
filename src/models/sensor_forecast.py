"""Cached loaders and recursive multi-step forecasting for real sensor models."""

from __future__ import annotations

import json
from datetime import timedelta
from typing import Dict, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.models.sensor_pipeline import ALL_FEATURES, SENSOR_MODELS_DIR


@st.cache_data(show_spinner=False)
def load_sensor_eval_summary() -> Dict:
    with open(SENSOR_MODELS_DIR / "sensor_eval_summary.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_sensor_features_df() -> pd.DataFrame:
    df = pd.read_csv(SENSOR_MODELS_DIR / "cleaned_sensor_features.csv")
    df["dt"] = pd.to_datetime(df["dates_iso"])
    return df.sort_values(["stationid", "dt"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_per_station_metrics() -> pd.DataFrame:
    return pd.read_csv(SENSOR_MODELS_DIR / "per_station_metrics.csv")


@st.cache_data(show_spinner=False)
def load_sensor_test_predictions() -> pd.DataFrame:
    return pd.read_csv(SENSOR_MODELS_DIR / "test_predictions.csv")


@st.cache_resource(show_spinner=False)
def load_sensor_pipeline(filename: str):
    return joblib.load(SENSOR_MODELS_DIR / filename)


def recursive_multistep_forecast(
    station_df: pd.DataFrame,
    station_id: str,
    horizon_days: int = 7,
    model_choice: str = "Best Model",
    rain_override: Optional[float] = None,
    temp_override: Optional[float] = None,
    moisture_override: Optional[float] = None,
    humidity_override: Optional[float] = None,
    forces_override: Optional[float] = None,
) -> pd.DataFrame:
    """Run recursive multi-step forecasting for a selected station.

    At each step h = 1..horizon_days:
    - Predicted disp_mag and (dispx, dispy, dispz) become lag1/lag2 for step h+1.
    - Rolling 3-observation environmental features update from the recent window
      plus the persistence or user-specified scenario inputs.
    """
    if model_choice == "Best Model":
        mag_pipe = load_sensor_pipeline("best_disp_mag_pipeline.joblib")
    else:
        safe = model_choice.lower().replace(" ", "_")
        mag_pipe = load_sensor_pipeline(f"sensor_{safe}_mag.joblib")

    x_pipe = load_sensor_pipeline("best_dispx_pipeline.joblib")
    y_pipe = load_sensor_pipeline("best_dispy_pipeline.joblib")
    z_pipe = load_sensor_pipeline("best_dispz_pipeline.joblib")

    g = station_df.sort_values("dt").reset_index(drop=True)
    last_row = g.iloc[-1]
    last_dt = pd.to_datetime(last_row["dates_iso"])

    # Recent history buffers for rolling & lags
    rain_hist = g["rain"].tail(3).tolist()
    temp_hist = g["temperature"].tail(3).tolist()
    moist_hist = g["moisture"].tail(3).tolist()
    hum_hist = g["humidity"].tail(3).tolist()
    force_hist = g["forces"].tail(3).tolist()

    disp_mag_lag1 = float(last_row["disp_mag"])
    disp_mag_lag2 = float(last_row["disp_mag_lag1"])
    disp_step_lag1 = float(last_row["disp_step"])
    dispx_lag1 = float(last_row["dispx"])
    dispy_lag1 = float(last_row["dispy"])
    dispz_lag1 = float(last_row["dispz"])
    pressure_val = float(last_row["pressure"])

    # Persistence defaults = mean of last 3 observed readings
    rain_val = float(np.mean(rain_hist)) if rain_override is None else float(rain_override)
    temp_val = float(np.mean(temp_hist)) if temp_override is None else float(temp_override)
    moist_val = float(np.mean(moist_hist)) if moisture_override is None else float(moisture_override)
    hum_val = float(np.mean(hum_hist)) if humidity_override is None else float(humidity_override)
    force_val = float(np.mean(force_hist)) if forces_override is None else float(forces_override)

    future_rows = []
    for h in range(1, horizon_days + 1):
        rain_hist = (rain_hist + [rain_val])[-3:]
        temp_hist = (temp_hist + [temp_val])[-3:]
        moist_hist = (moist_hist + [moist_val])[-3:]
        hum_hist = (hum_hist + [hum_val])[-3:]
        force_hist = (force_hist + [force_val])[-3:]

        row_dict = {
            "temperature": temp_val,
            "rain": rain_val,
            "humidity": hum_val,
            "pressure": pressure_val,
            "moisture": moist_val,
            "forces": force_val,
            "rain_roll3": float(np.mean(rain_hist)),
            "temp_roll3": float(np.mean(temp_hist)),
            "moisture_roll3": float(np.mean(moist_hist)),
            "humidity_roll3": float(np.mean(hum_hist)),
            "forces_roll3": float(np.mean(force_hist)),
            "disp_mag_lag1": disp_mag_lag1,
            "disp_mag_lag2": disp_mag_lag2,
            "disp_step_lag1": disp_step_lag1,
            "dispx_lag1": dispx_lag1,
            "dispy_lag1": dispy_lag1,
            "dispz_lag1": dispz_lag1,
            "stationid": station_id,
        }
        X_step = pd.DataFrame([row_dict])[ALL_FEATURES]

        pred_mag = float(max(0.0, mag_pipe.predict(X_step)[0]))
        pred_x = float(x_pipe.predict(X_step)[0])
        pred_y = float(y_pipe.predict(X_step)[0])
        pred_z = float(z_pipe.predict(X_step)[0])

        step_inc = float(
            np.sqrt((pred_x - dispx_lag1) ** 2 + (pred_y - dispy_lag1) ** 2 + (pred_z - dispz_lag1) ** 2)
        )
        step_date = (last_dt + timedelta(days=h)).strftime("%Y-%m-%d")

        future_rows.append(
            {
                "dates_iso": step_date,
                "horizon_step": h,
                "pred_disp_mag": pred_mag,
                "pred_dispx": pred_x,
                "pred_dispy": pred_y,
                "pred_dispz": pred_z,
                "pred_step": step_inc,
            }
        )

        # Recursive update for next step
        disp_mag_lag2 = disp_mag_lag1
        disp_mag_lag1 = pred_mag
        disp_step_lag1 = step_inc
        dispx_lag1 = pred_x
        dispy_lag1 = pred_y
        dispz_lag1 = pred_z

    return pd.DataFrame(future_rows)
