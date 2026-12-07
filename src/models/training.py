"""Model training script using scenario-based train/validation/test splits and Optuna tuning."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import joblib
import numpy as np
import optuna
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

OVERFITTING_PENALTY_WEIGHT = 0.30


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute MAE, RMSE (cm/12d), and R2."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae_cm": mae, "rmse_cm": rmse, "r2": r2}


def compute_overfitting_diagnostics(
    train_metrics: Dict[str, float],
    val_metrics: Dict[str, float],
) -> Dict[str, float]:
    """Quantify train-vs-validation generalization gap."""
    rmse_gap = val_metrics["rmse_cm"] - train_metrics["rmse_cm"]
    r2_gap = train_metrics["r2"] - val_metrics["r2"]
    rmse_ratio = val_metrics["rmse_cm"] / max(train_metrics["rmse_cm"], 1e-8)
    return {
        "rmse_gap_val_minus_train": float(rmse_gap),
        "r2_gap_train_minus_val": float(r2_gap),
        "rmse_ratio_val_over_train": float(rmse_ratio),
    }


def _overfitting_aware_objective(
    train_metrics: Dict[str, float],
    val_metrics: Dict[str, float],
    penalty_weight: float = OVERFITTING_PENALTY_WEIGHT,
) -> float:
    """Balance validation RMSE against excessive train-validation overfitting gap."""
    rmse_gap = max(0.0, val_metrics["rmse_cm"] - train_metrics["rmse_cm"])
    return float(val_metrics["rmse_cm"] + penalty_weight * rmse_gap)


def _sample_scenario_balanced_subset(
    train_df: pd.DataFrame,
    rows_per_scenario: int = 3000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Draw a deterministic scenario-stratified subset for fast boosting tuning."""
    if "scenario_id" not in train_df.columns:
        sampled = train_df.sample(
            n=min(len(train_df), rows_per_scenario * 10),
            random_state=random_state,
        )
    else:
        parts = [
            grp.sample(n=min(len(grp), rows_per_scenario), random_state=random_state)
            for _, grp in train_df.groupby("scenario_id", sort=True)
        ]
        sampled = pd.concat(parts, ignore_index=True)
    return sampled[FEATURE_COLUMNS], sampled[TARGET_COLUMN].to_numpy()


def _run_optuna_study(
    study_name: str,
    objective_fn: Callable[[optuna.Trial], float],
    n_trials: int,
    seed: int = 42,
) -> optuna.Study:
    """Run an Optuna TPE study with suppressed trial-level noise."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    sampler = optuna.samplers.TPESampler(seed=seed)
    study = optuna.create_study(
        study_name=study_name,
        direction="minimize",
        sampler=sampler,
    )
    study.optimize(objective_fn, n_trials=n_trials, show_progress_bar=False)
    return study


def _build_ridge_from_params(params: Dict[str, Any]) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=float(params["alpha"]))),
        ]
    )


def _build_gbr_from_params(params: Dict[str, Any]) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        min_samples_split=int(params["min_samples_split"]),
        subsample=float(params["subsample"]),
        max_features=float(params["max_features"]),
        ccp_alpha=float(params["ccp_alpha"]),
        validation_fraction=0.1,
        n_iter_no_change=12,
        tol=1e-4,
        random_state=42,
    )


def _build_rf_from_params(params: Dict[str, Any]) -> RandomForestRegressor:
    return RandomForestRegressor(
        n_estimators=int(params["n_estimators"]),
        max_depth=int(params["max_depth"]),
        min_samples_leaf=int(params["min_samples_leaf"]),
        min_samples_split=int(params["min_samples_split"]),
        max_features=float(params["max_features"]),
        max_samples=float(params["max_samples"]),
        ccp_alpha=float(params["ccp_alpha"]),
        n_jobs=-1,
        random_state=42,
    )


def _tune_ridge(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int,
) -> Tuple[Pipeline, Dict[str, Any]]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "alpha": trial.suggest_float("alpha", 1e-2, 1e4, log=True),
        }
        model = _build_ridge_from_params(params)
        model.fit(X_train, y_train)
        tr_m = compute_metrics(y_train, model.predict(X_train))
        va_m = compute_metrics(y_val, model.predict(X_val))
        return _overfitting_aware_objective(tr_m, va_m)

    study = _run_optuna_study("ridge_tuning", objective, n_trials=n_trials)
    best_model = _build_ridge_from_params(study.best_params)
    best_model.fit(X_train, y_train)
    tuning_info = {
        "n_trials": n_trials,
        "best_objective": float(study.best_value),
        "best_params": {k: float(v) for k, v in study.best_params.items()},
        "tuning_rows": int(len(X_train)),
    }
    return best_model, tuning_info


def _tune_gbr(
    X_tune: pd.DataFrame,
    y_tune: np.ndarray,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int,
) -> Tuple[GradientBoostingRegressor, Dict[str, Any]]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 240, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 4),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 25, 140),
            "min_samples_split": trial.suggest_int("min_samples_split", 50, 240),
            "subsample": trial.suggest_float("subsample", 0.55, 0.85),
            "max_features": trial.suggest_float("max_features", 0.5, 0.9),
            "ccp_alpha": trial.suggest_float("ccp_alpha", 1e-6, 1e-3, log=True),
        }
        model = _build_gbr_from_params(params)
        model.fit(X_tune, y_tune)
        tr_m = compute_metrics(y_tune, model.predict(X_tune))
        va_m = compute_metrics(y_val, model.predict(X_val))
        return _overfitting_aware_objective(tr_m, va_m)

    study = _run_optuna_study("gbr_tuning", objective, n_trials=n_trials)
    best_model = _build_gbr_from_params(study.best_params)
    best_model.fit(X_train, y_train)
    tuning_info = {
        "n_trials": n_trials,
        "best_objective": float(study.best_value),
        "best_params": {
            **study.best_params,
            "effective_n_estimators": int(best_model.n_estimators_),
            "early_stopping_patience": 12,
        },
        "tuning_rows": int(len(X_tune)),
    }
    return best_model, tuning_info


def _tune_rf(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_trials: int,
) -> Tuple[RandomForestRegressor, Dict[str, Any]]:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 60, 140, step=20),
            "max_depth": trial.suggest_int("max_depth", 6, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 15, 90),
            "min_samples_split": trial.suggest_int("min_samples_split", 30, 160),
            "max_features": trial.suggest_float("max_features", 0.4, 0.85),
            "max_samples": trial.suggest_float("max_samples", 0.25, 0.7),
            "ccp_alpha": trial.suggest_float("ccp_alpha", 1e-6, 5e-4, log=True),
        }
        model = _build_rf_from_params(params)
        model.fit(X_train, y_train)
        tr_m = compute_metrics(y_train, model.predict(X_train))
        va_m = compute_metrics(y_val, model.predict(X_val))
        return _overfitting_aware_objective(tr_m, va_m)

    study = _run_optuna_study("rf_tuning", objective, n_trials=n_trials)
    best_model = _build_rf_from_params(study.best_params)
    best_model.fit(X_train, y_train)
    tuning_info = {
        "n_trials": n_trials,
        "best_objective": float(study.best_value),
        "best_params": study.best_params,
        "tuning_rows": int(len(X_train)),
    }
    return best_model, tuning_info


def train_and_save_models(
    n_trials_ridge: int = 25,
    n_trials_gbr: int = 15,
    n_trials_rf: int = 20,
) -> Dict:
    """Tune and train Ridge, Gradient Boosting, and Random Forest with Optuna."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ML_RECORDS_CSV)

    train_df = df[df["split_group"] == "train"]
    val_df = df[df["split_group"] == "validation"]
    test_df = df[df["split_group"] == "test"]

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df[TARGET_COLUMN].to_numpy()
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df[TARGET_COLUMN].to_numpy()
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df[TARGET_COLUMN].to_numpy()
    X_gbr_tune, y_gbr_tune = _sample_scenario_balanced_subset(train_df, rows_per_scenario=3000)

    print("Tuning Linear Baseline (Ridge) with Optuna...")
    ridge_model, ridge_info = _tune_ridge(X_train, y_train, X_val, y_val, n_trials=n_trials_ridge)

    print("Tuning Gradient Boosting Regressor with Optuna (regularized + early stopping)...")
    gbr_model, gbr_info = _tune_gbr(
        X_gbr_tune, y_gbr_tune, X_train, y_train, X_val, y_val, n_trials=n_trials_gbr
    )

    print("Tuning Random Forest Regressor with Optuna (depth/leaf/subsample regularization)...")
    rf_model, rf_info = _tune_rf(X_train, y_train, X_val, y_val, n_trials=n_trials_rf)

    models = {
        "Linear Baseline (Ridge)": ridge_model,
        "Gradient Boosting Regressor": gbr_model,
        "Random Forest Regressor": rf_model,
    }
    tuning_metadata = {
        "Linear Baseline (Ridge)": ridge_info,
        "Gradient Boosting Regressor": gbr_info,
        "Random Forest Regressor": rf_info,
    }

    results: Dict[str, Dict] = {}
    test_sample_idx = np.random.default_rng(42).choice(
        len(X_test), size=min(4000, len(X_test)), replace=False
    )
    eval_samples = {"y_test": y_test[test_sample_idx].tolist()}

    best_model_name = None
    best_val_rmse = float("inf")

    for name, model in models.items():
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        test_pred = model.predict(X_test)

        train_metrics = compute_metrics(y_train, train_pred)
        val_metrics = compute_metrics(y_val, val_pred)
        test_metrics = compute_metrics(y_test, test_pred)
        overfit_diag = compute_overfitting_diagnostics(train_metrics, val_metrics)

        results[name] = {
            "train": train_metrics,
            "validation": val_metrics,
            "test": test_metrics,
            "overfitting": overfit_diag,
            "best_params": tuning_metadata[name]["best_params"],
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
        "optuna_tuning": {
            "sampler": "TPESampler(seed=42)",
            "objective": f"val_rmse + {OVERFITTING_PENALTY_WEIGHT} * max(0, val_rmse - train_rmse)",
            "models": tuning_metadata,
        },
        "metrics": results,
        "feature_importances": importances,
        "note": (
            "Optuna-tuned with overfitting-penalized validation objective and regularization; "
            "evaluated on held-out synthetic scenarios (SCENARIO_15-17 val, SCENARIO_18-20 test)."
        ),
    }

    with open(MODELS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    with open(MODELS_DIR / "test_eval_samples.json", "w", encoding="utf-8") as f:
        json.dump(eval_samples, f)

    print("Saved Optuna-tuned models and evaluation summary to", MODELS_DIR)
    print(json.dumps(results, indent=2))
    return summary


if __name__ == "__main__":
    train_and_save_models()
