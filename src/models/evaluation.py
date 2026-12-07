"""Evaluation and explainability helpers for SlopeSense ML models."""

from __future__ import annotations

from typing import Dict

import pandas as pd

from config.settings import FEATURE_LABELS


def format_metrics_table(summary: Dict) -> pd.DataFrame:
    """Convert evaluation_summary.json metrics into a clean comparison DataFrame."""
    rows = []
    for model_name, splits in summary["metrics"].items():
        rows.append(
            {
                "Model": model_name,
                "Val MAE (cm/12d)": round(splits["validation"]["mae_cm"], 4),
                "Val RMSE (cm/12d)": round(splits["validation"]["rmse_cm"], 4),
                "Val R²": round(splits["validation"]["r2"], 4),
                "Test MAE (cm/12d)": round(splits["test"]["mae_cm"], 4),
                "Test RMSE (cm/12d)": round(splits["test"]["rmse_cm"], 4),
                "Test R²": round(splits["test"]["r2"], 4),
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
