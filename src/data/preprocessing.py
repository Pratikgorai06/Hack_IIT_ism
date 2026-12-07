"""Feature construction for forecasting and interactive what-if scenarios."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd

from config.settings import FEATURE_COLUMNS
from src.data.loader import date_to_col


def build_showcase_feature_matrix(
    disp_df: pd.DataFrame,
    env_df: pd.DataFrame,
    dates: List[str],
    target_idx: int = -1,
    rainfall_12d_override: Optional[float] = None,
    rainfall_30d_override: Optional[float] = None,
    temperature_override: Optional[float] = None,
    soil_moisture_override: Optional[float] = None,
) -> pd.DataFrame:
    """Construct the exact 14-feature matrix expected by the trained ML pipeline.

    Uses the 3 most recent displacement dates up to `target_idx` (default: latest date)
    to compute lagged displacements, interval velocities, and acceleration, paired
    with environmental conditions and static terrain attributes.
    """
    if target_idx < 0:
        target_idx = len(dates) + target_idx
    if target_idx < 2:
        raise ValueError("Need at least 3 timestamps (target_idx >= 2) to compute velocity and acceleration.")

    d0 = date_to_col(dates[target_idx])
    d1 = date_to_col(dates[target_idx - 1])
    d2 = date_to_col(dates[target_idx - 2])

    disp_lag1 = disp_df[d0].to_numpy(dtype=float)
    disp_lag2 = disp_df[d1].to_numpy(dtype=float)
    disp_lag3 = disp_df[d2].to_numpy(dtype=float)

    vel_lag1 = disp_lag1 - disp_lag2
    vel_lag2 = disp_lag2 - disp_lag3
    accel = vel_lag1 - vel_lag2

    env_row = env_df.loc[env_df["timestamp"] == dates[target_idx]].iloc[0]

    rain_12d = float(rainfall_12d_override) if rainfall_12d_override is not None else float(env_row["rainfall_previous_12d_mm"])
    if rainfall_30d_override is not None:
        rain_30d = float(rainfall_30d_override)
    elif rainfall_12d_override is not None:
        # Adjust 30-day rolling rainfall consistently when user varies 12-day rainfall
        delta_rain = rain_12d - float(env_row["rainfall_previous_12d_mm"])
        rain_30d = max(0.0, float(env_row["rainfall_previous_30d_mm"]) + delta_rain)
    else:
        rain_30d = float(env_row["rainfall_previous_30d_mm"])

    temp_c = float(temperature_override) if temperature_override is not None else float(env_row["temperature_c"])
    soil_m = float(soil_moisture_override) if soil_moisture_override is not None else float(env_row["soil_moisture_pct"])

    n = len(disp_df)
    features = pd.DataFrame(
        {
            "disp_lag1_cm": disp_lag1,
            "disp_lag2_cm": disp_lag2,
            "disp_lag3_cm": disp_lag3,
            "velocity_lag1_cm_12d": vel_lag1,
            "velocity_lag2_cm_12d": vel_lag2,
            "acceleration_cm_12d2": accel,
            "rainfall_12d_mm": np.full(n, rain_12d, dtype=float),
            "rainfall_30d_mm": np.full(n, rain_30d, dtype=float),
            "temperature_c": np.full(n, temp_c, dtype=float),
            "soil_moisture_pct": np.full(n, soil_m, dtype=float),
            "elevation_m": disp_df["elevation_m"].to_numpy(dtype=float),
            "slope_deg": disp_df["slope_deg"].to_numpy(dtype=float),
            "aspect_deg": disp_df["aspect_deg"].to_numpy(dtype=float),
            "coherence": disp_df["coherence"].to_numpy(dtype=float),
        },
        columns=FEATURE_COLUMNS,
    )
    return features
