"""Evaluation and explainability helpers for SlopeSense ML models."""

from __future__ import annotations

from typing import Dict

import pandas as pd

from config.settings import FEATURE_LABELS


def format_metrics_table(summary: Dict) -> pd.DataFrame:
    """Convert evaluation_summary.json metrics into a clean comparison DataFrame."""
    rows = []
    for model_name, splits in summary["metrics"].items():
        train_m = splits.get("train", {})
        val_m = splits["validation"]
        test_m = splits["test"]
        overfit = splits.get("overfitting", {})

        row = {"Model": model_name}
        if train_m:
            row["Train RMSE (cm/12d)"] = round(train_m["rmse_cm"], 4)
            row["Train R²"] = round(train_m["r2"], 4)

        row["Val MAE (cm/12d)"] = round(val_m["mae_cm"], 4)
        row["Val RMSE (cm/12d)"] = round(val_m["rmse_cm"], 4)
        row["Val R²"] = round(val_m["r2"], 4)

        if overfit:
            row["Train–Val R² Gap"] = round(overfit["r2_gap_train_minus_val"], 4)

        row["Test MAE (cm/12d)"] = round(test_m["mae_cm"], 4)
        row["Test RMSE (cm/12d)"] = round(test_m["rmse_cm"], 4)
        row["Test R²"] = round(test_m["r2"], 4)
        rows.append(row)
    return pd.DataFrame(rows)


def format_tuned_params_table(summary: Dict) -> pd.DataFrame:
    """Build a display table of Optuna-selected hyperparameters and tuning stats."""
    optuna_info = summary.get("optuna_tuning", {}).get("models", {})
    rows = []
    for model_name, splits in summary["metrics"].items():
        params = splits.get("best_params", {})
        if not params:
            continue
        formatted_params = ", ".join(
            f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
            for k, v in params.items()
        )
        m_info = optuna_info.get(model_name, {})
        rows.append(
            {
                "Model": model_name,
                "Optuna Trials": m_info.get("n_trials", "-"),
                "Best Tuned Hyperparameters": formatted_params,
            }
        )
    return pd.DataFrame(rows)


def get_feature_importance_df(summary: Dict, source: str) -> pd.DataFrame:
    """Return sorted feature importance DataFrame with human-readable labels."""
    imp_dict = summary["feature_importances"][source]
    rows = [
        {
            "feature": k,
            "label": FEATURE_LABELS.get(k, k),
            "importance": v,
        }
        for k, v in imp_dict.items()
    ]
    df = pd.DataFrame(rows).sort_values("importance", ascending=True).reset_index(drop=True)
    return df
