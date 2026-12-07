"""Model training script using scenario-based train/validation/test splits."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config.settings import FEATURE_COLUMNS, ML_RECORDS_CSV, MODELS_DIR, TARGET_COLUMN


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE (cm/12d), and R2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae_cm": mae, "rmse_cm": rmse, "r2": r2}


def train_and_save_models() -> Dict:
    """Train Linear Baseline, Gradient Boosting, and Random Forest on scenario splits."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ML_RECORDS_CSV)

    train_df = df[df["split_group"] == "train"]
    val_df = df[df["split_group"] == "validation"]
    test_df = df[df["split_group"] == "test"]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy()
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN].to_numpy()
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].to_numpy()

    models = {
        "Linear Baseline (Ridge)": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("regressor", Ridge(alpha=1.0)),
            ]
        ),
        "Gradient Boosting Regressor": GradientBoostingRegressor(
            n_estimators=120,
            learning_rate=0.08,
            max_depth=4,
            subsample=0.8,
            random_state=42,
        ),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=60,
            max_depth=14,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=42,
        ),
    }

    results: Dict[str, Dict] = {}
    test_sample_idx = np.random.default_rng(42).choice(
        len(X_test), size=min(4000, len(X_test)), replace=False
    )
    eval_samples = {"y_test": y_test[test_sample_idx].tolist()}

    best_model_name = None
    best_val_rmse = float("inf")

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)

        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)

        val_metrics = compute_metrics(y_val, val_pred)
        test_metrics = compute_metrics(y_test, test_pred)

        results[name] = {
            "validation": val_metrics,
            "test": test_metrics,
        }
        eval_samples[name] = test_pred[test_sample_idx].tolist()

        if val_metrics["rmse_cm"] < best_val_rmse:
            best_val_rmse = val_metrics["rmse_cm"]
            best_model_name = name

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        joblib.dump(model, MODELS_DIR / f"{safe_name}.joblib", compress=3)

    # Feature importance for Gradient Boosting & Random Forest
    importances: Dict[str, Dict[str, float]] = {}
    for name in ["Gradient Boosting Regressor", "Random Forest Regressor"]:
        imp = models[name].feature_importances_
        importances[name] = {
            feat: float(val) for feat, val in zip(FEATURE_COLUMNS, imp)
        }

    # Permutation importance on validation subset for model-agnostic check
    perm_idx = np.random.default_rng(7).choice(
        len(X_val), size=min(5000, len(X_val)), replace=False
    )
    perm_res = permutation_importance(
        models[best_model_name],
        X_val.iloc[perm_idx],
        y_val[perm_idx],
        n_repeats=5,
        random_state=42,
        n_jobs=-1,
    )
    importances["Permutation (Validation)"] = {
        feat: float(val) for feat, val in zip(FEATURE_COLUMNS, perm_res.importances_mean)
    }

    summary = {
        "best_model": best_model_name,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "split_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "metrics": results,
        "feature_importances": importances,
        "note": "Evaluated on complete held-out synthetic scenarios (SCENARIO_15-17 val, SCENARIO_18-20 test).",
    }

    with open(MODELS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(MODELS_DIR / "test_eval_samples.json", "w", encoding="utf-8") as f:
        json.dump(eval_samples, f)

    print("Saved models and evaluation summary to", MODELS_DIR)
    print(json.dumps(results, indent=2))
    return summary


if __name__ == "__main__":
    train_and_save_models()
