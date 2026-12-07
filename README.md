# SlopeSense — Geospatial Intelligence & Multi-Modal ML Platform

**SlopeSense** is an interactive geospatial intelligence, 3D terrain visualization, and machine learning forecasting platform built with Python, Streamlit, Plotly, and Three.js (WebGL).

---

## Data Sources & Provenance

1. **Spatial Demonstration Grid (`SIMULATED DEMONSTRATION DATA`):**
   - `data/datasets/sindri_demonstration_displacement.csv`: `3,600` grid points (`60×60` at `50 m` spacing) across `10` timestamps (`2026-08-11` to `2026-11-27`, 12-day cadence).
   - `data/datasets/sindri_demonstration_environment.csv`: Date-aligned simulated rainfall, temperature, soil moisture, and relative humidity.
   - `data/datasets/multimodal_ml_training_records.csv.gz`: `216,000` records across `20` synthetic scenarios (`SCENARIO_01–14` train, `SCENARIO_15–17` validation, `SCENARIO_18–20` test).
   - *Note:* Satellite-style maps in `data/satellite_style_maps/` are rendered from the numerical displacement arrays and are not raw Sentinel-1 acquisitions or SNAP outputs.

2. **Real Sensor Time-Series (`datalandslide.csv`):**
   - `data/datasets/datalandslide.csv`: `965` raw rows (`20` blank separator rows removed → `945` valid observations, `0` remaining nulls) across `10` stations (`t6`–`t15`) from `2018-06-21` to `2018-11-25`.
   - `data/datasets/datalandslide_predictions.csv`: Used strictly as an external benchmark reference; none of its predicted values, errors, or risk labels are used as training features.

---

## Application Pages

1. **Overview (`app_pages/overview.py`):** Study-area KPIs, displacement heatmap, rainfall vs. displacement timeline, and dataset validation status.
2. **3D Terrain & Movement (`app_pages/terrain.py`):**
   - *Plotly 3D Numerical Surfaces:* Date A / Date B selectors, overlay mode, interval difference, camera presets, and vertical exaggeration.
   - *WebGL 3D DEM & Failure Simulator (`src/visualization/threejs_dem.py`):* Interactive Three.js stepped opencast bench DEM with upper-crest block detachment, 55-fragment rockfall physics, ground-impact shockwaves & dust plumes, plus a live toggle to the Sindri 60×60 grid.
3. **Displacement Analysis (`app_pages/displacement.py`):** Cumulative & interval heatmaps, filled/line contours, histograms, and date-wise summary table.
4. **Cross-Section (`app_pages/cross_section.py`):** Custom/preset transect profiles with elevation overlay and 3D time–distance surface.
5. **Hotspots (`app_pages/hotspots.py`):** 8-connected component spatial clustering with area, movement rate, and historical tracking.
6. **AI Forecast (`app_pages/forecast.py`):** Next 12-day spatial displacement increment prediction, residual diagnostics, and feature importance on scenario-split synthetic data.
7. **Real Sensor Forecast (`app_pages/sensor_forecast.py`):** Chronological ML evaluation (`XGBoost`, `Random Forest`, `HistGradientBoosting`) on `datalandslide.csv`, recursive multi-step future forecasting (Persistence vs. User-Specified hypothetical scenarios), and an animated 3D `(dispx, dispy, dispz)` station trajectory.
8. **What-If Scenarios (`app_pages/scenarios.py`):** Live rainfall, temperature, and soil moisture sliders driving the trained ML models for side-by-side 3D and difference-heatmap comparison.
9. **Prediction & Alerts (`app_pages/alerts.py`):** Configurable velocity thresholds, noise-floor filtering, and Cruden & Varnes (1996) velocity classification reference.
10. **Visualization Gallery (`app_pages/gallery.py`):** 11 interactive visualizations including the Three.js WebGL DEM.
11. **About the Data (`app_pages/about.py`):** Provenance, ML methodology, limitations, and real Sentinel-1 integration pathway.

---

## Model Evaluation Summary

### 1. Spatial Scenario-Split Models (`src/models/training.py`)
Evaluated on held-out synthetic scenarios (`SCENARIO_18–20` test):
- **Gradient Boosting Regressor:** Test MAE `0.0485 cm/12d`, Test RMSE `0.0671 cm/12d`, Test R² `0.8502`
- **Random Forest Regressor:** Test MAE `0.0491 cm/12d`, Test RMSE `0.0705 cm/12d`, Test R² `0.8348`
- **Linear Baseline (Ridge):** Test MAE `0.0649 cm/12d`, Test RMSE `0.1106 cm/12d`, Test R² `0.5937`

### 2. Real Sensor Chronological Models (`src/models/sensor_pipeline.py`)
Evaluated on chronological per-station splits (`70%` train / `15%` validation / `15%` test) with past-only lags and rolling features:
- **HistGradientBoosting** *(Best)*: Val RMSE `0.2547` (R² `0.9928`) · Test MAE `0.2628`, Test RMSE `0.3242`, Test R² `0.9886`
- **Random Forest:** Val RMSE `0.3291` (R² `0.9880`) · Test MAE `0.2202`, Test RMSE `0.3482`, Test R² `0.9868`
- **XGBoost:** Val RMSE `0.6350` (R² `0.9554`) · Test MAE `0.6028`, Test RMSE `1.0461`, Test R² `0.8813`
- Component models (`HistGradientBoosting`): `dispx` Test R² `0.9775`, `dispy` Test R² `0.9913`, `dispz` Test R² `0.9770`.

*Scientific Disclaimer:* Neither dataset contains verified landslide-failure outcome labels; model outputs are displacement regressions and must not be interpreted as calibrated landslide probabilities or operational early warnings.

---

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Re-train ML pipelines:
   ```bash
   python src/models/training.py
   python src/models/sensor_pipeline.py
   ```
3. Run the application:
   ```bash
   streamlit run app.py
   ```
