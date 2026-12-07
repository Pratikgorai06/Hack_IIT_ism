"""Real sensor data ML training, evaluation, and recursive multi-step forecasting pipeline.

Uses `data/datasets/datalandslide.csv` as the sole source of historical sensor observations.
`data/datasets/datalandslide_predictions.csv` is used strictly as an external reference benchmark.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent.parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

SENSOR_CSV = BASE_DIR / "data" / "datasets" / "datalandslide.csv"
REF_PRED_CSV = BASE_DIR / "data" / "datasets" / "datalandslide_predictions.csv"
SENSOR_MODELS_DIR = BASE_DIR / "models" / "sensor_models"

NUMERIC_FEATURES = [
    "temperature",
    "rain",
    "humidity",
    "pressure",
    "moisture",
    "forces",
    "rain_roll3",
    "temp_roll3",
    "moisture_roll3",
    "humidity_roll3",
    "forces_roll3",
    "disp_mag_lag1",
    "disp_mag_lag2",
    "disp_step_lag1",
    "dispx_lag1",
    "dispy_lag1",
    "dispz_lag1",
]
CATEGORICAL_FEATURES = ["stationid"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_and_clean_sensor_data() -> Tuple[pd.DataFrame, Dict]:
    """Load datalandslide.csv, drop blank separator rows, sort chronologically per station."""
    raw_df = pd.read_csv(SENSOR_CSV)
    raw_count = len(raw_df)
    df = raw_df.dropna(subset=["dates", "stationid"]).copy()
    dropped_count = raw_count - len(df)

    df["dt"] = pd.to_datetime(df["dates"], format="mixed")
    df = df.sort_values(["stationid", "dt"]).reset_index(drop=True)
    df["dates_iso"] = df["dt"].dt.strftime("%Y-%m-%d")

    df["disp_mag"] = np.sqrt(df["dispx"] ** 2 + df["dispy"] ** 2 + df["dispz"] ** 2)

    quality_report = {
        "raw_rows": int(raw_count),
        "dropped_blank_rows": int(dropped_count),
        "valid_rows": int(len(df)),
        "stations": sorted(df["stationid"].unique().tolist()),
        "date_min": df["dates_iso"].min(),
        "date_max": df["dates_iso"].max(),
        "remaining_nulls": int(df.isna().sum().sum()),
    }
    return df, quality_report


def engineer_past_only_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly past-only lag and rolling features per station."""
    frames = []
    for station, grp in df.groupby("stationid", sort=False):
        g = grp.sort_values("dt").copy()

        # Past-only lags (shift >= 1)
        g["dispx_lag1"] = g["dispx"].shift(1)
        g["dispy_lag1"] = g["dispy"].shift(1)
        g["dispz_lag1"] = g["dispz"].shift(1)
        g["disp_mag_lag1"] = g["disp_mag"].shift(1)
        g["disp_mag_lag2"] = g["disp_mag"].shift(2)

        dx = g["dispx"] - g["dispx_lag1"]
        dy = g["dispy"] - g["dispy_lag1"]
        dz = g["dispz"] - g["dispz_lag1"]
        g["disp_step"] = np.sqrt(dx ** 2 + dy ** 2 + dz ** 2)
        g["disp_step_lag1"] = g["disp_step"].shift(1)

        # Past-only rolling windows (backward-looking, never centered)
        g["rain_roll3"] = g["rain"].rolling(3, min_periods=1).mean()
        g["temp_roll3"] = g["temperature"].rolling(3, min_periods=1).mean()
        g["moisture_roll3"] = g["moisture"].rolling(3, min_periods=1).mean()
        g["humidity_roll3"] = g["humidity"].rolling(3, min_periods=1).mean()
        g["forces_roll3"] = g["forces"].rolling(3, min_periods=1).mean()

        # Chronological split per station: 70% train, 15% validation, 15% test
        n = len(g)
        train_end = int(np.floor(n * 0.70))
        val_end = int(np.floor(n * 0.85))
        split_arr = np.array(["test"] * n, dtype=object)
        split_arr[:train_end] = "train"
        split_arr[train_end:val_end] = "validation"
        g["split_group"] = split_arr

        # Drop first 2 rows per station where lag2 is NaN
        g = g.iloc[2:].copy()
        frames.append(g)

    out = pd.concat(frames, ignore_index=True)
    return out


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def train_sensor_models() -> Dict:
    """Train XGBoost, Random Forest, and HistGradientBoosting on chronological splits."""
    SENSOR_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    raw_df, quality_report = load_and_clean_sensor_data()
    feat_df = engineer_past_only_features(raw_df)

    train_df = feat_df[feat_df["split_group"] == "train"]
    val_df = feat_df[feat_df["split_group"] == "validation"]
    test_df = feat_df[feat_df["split_group"] == "test"]

    X_train, y_train = train_df[ALL_FEATURES], train_df["disp_mag"].to_numpy()
    X_val, y_val = val_df[ALL_FEATURES], val_df["disp_mag"].to_numpy()
    X_test, y_test = test_df[ALL_FEATURES], test_df["disp_mag"].to_numpy()

    candidates = {
        "XGBoost": XGBRegressor(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1,
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=220,
            max_depth=5,
            learning_rate=0.05,
            random_state=42,
        ),
    }

    comparison: Dict[str, Dict] = {}
    per_station_rows = []
    best_name = None
    best_val_rmse = float("inf")
    best_pipeline = None

    test_pred_df = test_df[["dates_iso", "stationid", "disp_mag", "dispx", "dispy", "dispz"]].copy()

    for name, reg in candidates.items():
        pipe = Pipeline([("prep", _build_preprocessor()), ("reg", reg)])
        pipe.fit(X_train, y_train)

        val_pred = pipe.predict(X_val)
        test_pred = pipe.predict(X_test)

        val_m = _eval_metrics(y_val, val_pred)
        test_m = _eval_metrics(y_test, test_pred)
        comparison[name] = {"validation": val_m, "test": test_m}
        test_pred_df[f"pred_{name}"] = test_pred

        for st_id, st_grp in test_df.assign(pred=test_pred).groupby("stationid"):
            st_m = _eval_metrics(st_grp["disp_mag"].to_numpy(), st_grp["pred"].to_numpy())
            per_station_rows.append({"Model": name, "Station": st_id, **st_m, "Test Samples": len(st_grp)})

        safe = name.lower().replace(" ", "_")
        joblib.dump(pipe, SENSOR_MODELS_DIR / f"sensor_{safe}_mag.joblib", compress=3)

        if val_m["rmse"] < best_val_rmse:
            best_val_rmse = val_m["rmse"]
            best_name = name
            best_pipeline = pipe

    # Save best magnitude model explicitly
    joblib.dump(best_pipeline, SENSOR_MODELS_DIR / "best_disp_mag_pipeline.joblib", compress=3)

    # Train individual X, Y, Z component models using the best model family
    for comp in ["dispx", "dispy", "dispz"]:
        comp_reg = candidates[best_name].__class__(**candidates[best_name].get_params())
        comp_pipe = Pipeline([("prep", _build_preprocessor()), ("reg", comp_reg)])
        comp_pipe.fit(X_train, train_df[comp].to_numpy())
        comp_val = _eval_metrics(val_df[comp].to_numpy(), comp_pipe.predict(X_val))
        comp_test = _eval_metrics(test_df[comp].to_numpy(), comp_pipe.predict(X_test))
        comparison[f"{best_name} ({comp})"] = {"validation": comp_val, "test": comp_test}
        joblib.dump(comp_pipe, SENSOR_MODELS_DIR / f"best_{comp}_pipeline.joblib", compress=3)

    # Reference metrics from datalandslide_predictions.csv (strictly for comparison)
    ref_df = pd.read_csv(REF_PRED_CSV)
    ref_test = ref_df[ref_df["split"] == "test"]
    ref_metrics = {}
    for label, col in [("Existing RF (ref)", "predicted_disp_mag_rf"), ("Existing HGB (ref)", "predicted_disp_mag_hgb")]:
        ref_metrics[label] = _eval_metrics(ref_test["disp_mag"].to_numpy(), ref_test[col].to_numpy())

    summary = {
        "data_quality": quality_report,
        "split_counts": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "best_model": best_name,
        "forecast_method": "Recursive multi-step forecasting (predicted disp_mag and X/Y/Z feed next-step lag features)",
        "metrics": comparison,
        "reference_predictions_test_metrics": ref_metrics,
    }

    with open(SENSOR_MODELS_DIR / "sensor_eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    pd.DataFrame(per_station_rows).to_csv(SENSOR_MODELS_DIR / "per_station_metrics.csv", index=False)
    test_pred_df.to_csv(SENSOR_MODELS_DIR / "test_predictions.csv", index=False)
    feat_df.to_csv(SENSOR_MODELS_DIR / "cleaned_sensor_features.csv", index=False)

    print("Best model:", best_name)
    print(json.dumps(comparison, indent=2))
    return summary


if __name__ == "__main__":
    train_sensor_models()
