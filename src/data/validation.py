"""Validation checks for displacement, environmental, and ML datasets."""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from config.settings import FEATURE_COLUMNS, TARGET_COLUMN


def validate_datasets(
    disp_df: pd.DataFrame, env_df: pd.DataFrame, disp_dates: List[str]
) -> Dict[str, object]:
    """Verify timestamp alignment, missing values, coordinate regularity, and provenance."""
    env_dates = env_df["timestamp"].tolist()
    timestamps_aligned = disp_dates == env_dates

    missing_disp = int(disp_df.isna().sum().sum())
    missing_env = int(env_df.isna().sum().sum())

    n_rows = int(disp_df["row"].nunique())
    n_cols = int(disp_df["col"].nunique())
    expected_points = n_rows * n_cols
    grid_complete = len(disp_df) == expected_points

    x_diffs = disp_df.sort_values(["row", "col"])["x_m"].diff().dropna()
    spacing_ok = bool((x_diffs[x_diffs > 0] == 50).all()) if not x_diffs.empty else False

    return {
        "timestamps_aligned": timestamps_aligned,
        "n_timestamps": len(disp_dates),
        "n_points": len(disp_df),
        "grid_shape": (n_rows, n_cols),
        "grid_complete": grid_complete,
        "spacing_m": 50 if spacing_ok else None,
        "missing_values_disp": missing_disp,
        "missing_values_env": missing_env,
        "data_source_disp": disp_df["data_source"].unique().tolist(),
        "data_source_env": env_df["data_source"].unique().tolist(),
    }


def validate_ml_schema(ml_df: pd.DataFrame) -> bool:
    """Confirm all required ML features and target column are present."""
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN, "scenario_id", "split_group"])
    return required.issubset(set(ml_df.columns))
