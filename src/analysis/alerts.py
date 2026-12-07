"""Illustrative velocity, acceleration, noise-floor, and alert classification logic."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from src.data.loader import extract_grid_matrices


CRUDEN_VARNES_REFERENCE = [
    {
        "Class": "1 — Extremely Slow",
        "Typical Rate": "< 16 mm/year (< 0.05 cm/12d)",
        "Demonstration Mapping": "Within / below measurement noise floor",
    },
    {
        "Class": "2 — Very Slow",
        "Typical Rate": "16 mm/year – 1.6 m/year (~0.05 – 5.2 cm/12d)",
        "Demonstration Mapping": "Stable to Elevated depending on local threshold",
    },
    {
        "Class": "3 — Slow",
        "Typical Rate": "1.6 m/year – 13 m/month (~5.2 – 520 cm/12d)",
        "Demonstration Mapping": "Critical demonstration alert zone",
    },
    {
        "Class": "4–7 — Moderate to Extremely Rapid",
        "Typical Rate": "> 13 m/month",
        "Demonstration Mapping": "Outside slow-deformation demonstration range",
    },
]


def classify_velocity_grid(
    vel_grid: np.ndarray,
    noise_floor_cm: float,
    watch_thresh_cm: float,
    elevated_thresh_cm: float,
    critical_thresh_cm: float,
) -> np.ndarray:
    """Classify each grid cell into 0=Stable, 1=Watch, 2=Elevated, 3=Critical."""
    effective_vel = np.where(np.abs(vel_grid) <= noise_floor_cm, 0.0, vel_grid)
    levels = np.zeros_like(effective_vel, dtype=int)
    levels = np.where(effective_vel >= watch_thresh_cm, 1, levels)
    levels = np.where(effective_vel >= elevated_thresh_cm, 2, levels)
    levels = np.where(effective_vel >= critical_thresh_cm, 3, levels)
    return levels


def compute_alert_timeline(
    disp_df: pd.DataFrame,
    dates: List[str],
    noise_floor_cm: float,
    watch_thresh_cm: float,
    elevated_thresh_cm: float,
    critical_thresh_cm: float,
) -> pd.DataFrame:
    """Compute interval velocity, acceleration, and alert cell counts across all dates."""
    rows = []
    prev_grid = None
    prev_vel = None

    for idx, d in enumerate(dates):
        _, _, _, cur_grid = extract_grid_matrices(disp_df, d)
        if prev_grid is None:
            vel_grid = np.zeros_like(cur_grid)
            accel_grid = np.zeros_like(cur_grid)
        else:
            vel_grid = cur_grid - prev_grid
            accel_grid = vel_grid - prev_vel if prev_vel is not None else np.zeros_like(cur_grid)

        levels = classify_velocity_grid(
            vel_grid, noise_floor_cm, watch_thresh_cm, elevated_thresh_cm, critical_thresh_cm
        )

        rows.append(
            {
                "Date": d,
                "Max Velocity (cm/12d)": float(vel_grid.max()),
                "Mean Velocity (cm/12d)": float(vel_grid.mean()),
                "Max Acceleration (cm/12d²)": float(accel_grid.max()),
                "Watch Cells": int((levels == 1).sum()),
                "Elevated Cells": int((levels == 2).sum()),
                "Critical Cells": int((levels == 3).sum()),
                "Max Alert Level": int(levels.max()),
            }
        )
        prev_vel = vel_grid if prev_grid is not None else None
        prev_grid = cur_grid

    return pd.DataFrame(rows)


def estimate_threshold_crossing(
    current_disp_cm: float,
    recent_vel_cm_12d: float,
    target_disp_cm: float,
) -> Tuple[bool, str]:
    """Mathematically extrapolate intervals to reach target_disp_cm if velocity > 0."""
    if current_disp_cm >= target_disp_cm:
        return True, "Already above cumulative reference threshold."
    if recent_vel_cm_12d <= 0.01:
        return False, "Current velocity is near or below zero; no upward crossing projected."
    intervals = (target_disp_cm - current_disp_cm) / recent_vel_cm_12d
    days = intervals * 12.0
    return True, f"~{intervals:.1f} intervals (~{days:.0f} days) at constant latest rate ({recent_vel_cm_12d:.2f} cm/12d)."
