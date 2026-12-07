"""Model loading and spatial prediction utilities."""

from __future__ import annotations

import json
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from config.settings import MODELS_DIR


MODEL_FILES = {
    "Gradient Boosting Regressor": "gradient_boosting_regressor.joblib",
    "Random Forest Regressor": "random_forest_regressor.joblib",
    "Linear Baseline (Ridge)": "linear_baseline_ridge.joblib",
}


@st.cache_resource(show_spinner=False)
def load_trained_model(model_name: str):
    """Load a pre-fitted scikit-learn model or pipeline from models/."""
    filename = MODEL_FILES[model_name]
    path = MODELS_DIR / filename
    return joblib.load(path)


@st.cache_data(show_spinner=False)
def load_evaluation_summary() -> Dict:
    """Load saved scenario-split evaluation metrics and feature importances."""
    with open(MODELS_DIR / "evaluation_summary.json", "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_test_eval_samples() -> pd.DataFrame:
    """Load saved test-set actual vs predicted samples for plotting."""
    with open(MODELS_DIR / "test_eval_samples.json", "r", encoding="utf-8") as f:
        data = json.load(f)
    return pd.DataFrame(data)


def predict_displacement_grid(
    model_name: str,
    features_df: pd.DataFrame,
    grid_shape: Tuple[int, int] = (60, 60),
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Run trained model on 3,600-point feature matrix and reshape to (60, 60).

    Returns (predicted_increment_grid, uncertainty_std_grid_or_None).
    For Random Forest Regressor, per-tree standard deviation provides an
    illustrative ensemble spread across trees.
    """
    model = load_trained_model(model_name)
    preds = model.predict(features_df).reshape(grid_shape)

    uncertainty = None
    if model_name == "Random Forest Regressor" and hasattr(model, "estimators_"):
        tree_preds = np.stack([est.predict(features_df.to_numpy()) for est in model.estimators_], axis=0)
        uncertainty = np.std(tree_preds, axis=0).reshape(grid_shape)

    return preds, uncertainty
