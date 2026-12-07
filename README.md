# SlopeSense — Geospatial Intelligence & AI Scenario Platform

**Status:** `SIMULATED DEMONSTRATION DATA` — Built for scientific exploration, 3D displacement visualization, and ML pipeline experimentation (Hack4Sustain 2026 · BIT Sindri).

## Features
- **Overview:** Study-area summary, environmental & displacement timelines, and data validation status.
- **3D Terrain & Movement:** Interactive Plotly 3D surfaces with Date A / Date B selectors, overlay mode, interval difference, camera presets, and vertical exaggeration.
- **Displacement Analysis:** Cumulative & interval heatmaps, filled/line contours, distribution histograms, and date-wise statistics.
- **Cross-Section:** Interactive transect profiling across the 60×60 grid with multi-date comparison and 3D time–distance surface.
- **Hotspots:** 8-connected component spatial clustering with area, rate, and temporal evolution tracking.
- **AI Forecast:** Next 12-day displacement increment prediction using scenario-split trained models (Linear Ridge Baseline, Gradient Boosting Regressor, Random Forest Regressor) with MAE/RMSE, residual diagnostics, and feature importance.
- **What-If Scenarios:** Live environmental perturbation (rainfall, temperature, soil moisture) running the trained ML model to compare baseline vs. modified 3D surfaces and difference heatmaps.
- **Prediction & Alerts:** Configurable velocity thresholds, noise-floor filtering, and Cruden & Varnes (1996) velocity scale reference.
- **Visualization Gallery:** 10 interactive Plotly scientific visualizations.
- **About the Data:** Full provenance, limitations, and real Sentinel-1 integration pathway.

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. (Optional) Re-train ML models on scenario splits:
   ```bash
   python src/models/training.py
   ```
3. Launch SlopeSense:
   ```bash
   streamlit run app.py
   ```
