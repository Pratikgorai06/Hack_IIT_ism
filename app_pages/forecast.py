"""Page 6: AI Forecast — Next 12-Day Displacement Increment Prediction & Model Evaluation."""

from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import streamlit as st

from src.data.loader import (
    extract_grid_matrices,
    get_displacement_dates,
    load_displacement_data,
    load_environment_data,
)
from src.data.preprocessing import build_showcase_feature_matrix
from src.models.evaluation import format_metrics_table, format_tuned_params_table, get_feature_importance_df
from src.models.prediction import (
    MODEL_FILES,
    load_evaluation_summary,
    load_test_eval_samples,
    predict_displacement_grid,
)
from src.ui.components import render_kpi_card, render_page_header
from src.visualization.charts import (
    make_actual_vs_predicted_scatter,
    make_feature_importance_chart,
    make_residual_histogram,
)
from src.visualization.heatmaps import make_heatmap
from src.visualization.surfaces import make_3d_bar_chart, make_3d_point_cloud


def render() -> None:
    disp_df = load_displacement_data()
    env_df = load_environment_data()
    dates = get_displacement_dates(disp_df)
    summary = load_evaluation_summary()

    latest_date = dates[-1]
    forecast_date = (datetime.strptime(latest_date, "%Y-%m-%d") + timedelta(days=12)).strftime("%Y-%m-%d")

    render_page_header(
        "AI Displacement Forecast",
        f"Next 12-day displacement increment forecast ({latest_date} → {forecast_date}) trained on scenario-split synthetic records.",
        f"Forecast Target: {forecast_date}",
    )

    c1, c2 = st.columns([1.2, 1.8])
    with c1:
        model_name = st.selectbox("Select Trained Model", list(MODEL_FILES.keys()), index=0)
    with c2:
        st.info(
            "This model predicts the next 12-day simulated displacement increment (cm) from lagged motion, "
            "velocity, acceleration, rainfall, temperature, soil moisture, and terrain attributes. "
            "It is NOT a validated landslide probability or real-world failure prediction."
        )

    features_df = build_showcase_feature_matrix(disp_df, env_df, dates, target_idx=-1)
    pred_inc_grid, uncertainty_grid = predict_displacement_grid(model_name, features_df)

    x_grid, y_grid, _, latest_disp = extract_grid_matrices(disp_df, latest_date)
    prev_disp = extract_grid_matrices(disp_df, dates[-2])[3]
    latest_inc = latest_disp - prev_disp
    pred_cum_grid = latest_disp + pred_inc_grid

    model_metrics = summary["metrics"][model_name]["test"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Max Predicted Increment", f"{pred_inc_grid.max():.3f} cm", f"For {forecast_date} (+12d)")
    with k2:
        render_kpi_card("Mean Predicted Increment", f"{pred_inc_grid.mean():.3f} cm", f"Latest observed Δ: {latest_inc.mean():.3f} cm")
    with k3:
        render_kpi_card("Test MAE (Held-out Scenarios)", f"{model_metrics['mae_cm']:.4f} cm/12d", f"R²: {model_metrics['r2']:.4f}")
    with k4:
        render_kpi_card("Test RMSE (Held-out Scenarios)", f"{model_metrics['rmse_cm']:.4f} cm/12d", "SCENARIO_18–20")

    st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1.15, 1.0])
    with col1:
        view_3d = st.radio(
            "3D Forecast View",
            ["3D Predicted Increment Pillars", "3D Terrain Point Cloud (Colored by Pred Δ)"],
            horizontal=True,
        )
        if view_3d == "3D Predicted Increment Pillars":
            fig_fc = make_3d_bar_chart(
                x_grid,
                y_grid,
                pred_inc_grid,
                step=4,
                title=f"3D Predicted +12d Increment Pillars ({forecast_date})",
                height=470,
            )
        else:
            fig_fc = make_3d_point_cloud(
                x_grid,
                y_grid,
                extract_grid_matrices(disp_df, latest_date)[2],
                pred_inc_grid,
                title=f"3D Elevation Point Cloud Colored by Predicted Δ ({forecast_date})",
                height=470,
            )
        st.plotly_chart(fig_fc, use_container_width=True)
    with col2:
        st.plotly_chart(
            make_heatmap(
                x_grid,
                y_grid,
                pred_inc_grid,
                title=f"Predicted Next 12-Day Increment ({forecast_date})",
                colorbar_title="Pred Δ (cm)",
                height=500,
            ),
            use_container_width=True,
        )

    if uncertainty_grid is not None:
        st.plotly_chart(
            make_heatmap(
                x_grid,
                y_grid,
                uncertainty_grid,
                title="Random Forest Ensemble Spread (Std Dev Across Trees, cm)",
                colorbar_title="Std (cm)",
                height=380,
            ),
            use_container_width=True,
        )

    st.markdown("### Model Comparison & Validation Diagnostics (Held-Out Synthetic Scenarios)")
    st.dataframe(format_metrics_table(summary), use_container_width=True, hide_index=True)

    tuned_df = format_tuned_params_table(summary)
    if not tuned_df.empty:
        with st.expander("Optuna Hyperparameter Tuning & Regularization Details", expanded=False):
            optuna_meta = summary.get("optuna_tuning", {})
            if optuna_meta:
                st.caption(
                    f"Sampler: `{optuna_meta.get('sampler', 'TPESampler')}` · "
                    f"Objective: `{optuna_meta.get('objective', 'val_rmse')}`"
                )
            st.dataframe(tuned_df, use_container_width=True, hide_index=True)

    samples_df = load_test_eval_samples()
    y_true = samples_df["y_test"].to_numpy()
    y_pred = samples_df[model_name].to_numpy()

    d1, d2 = st.columns(2)
    with d1:
        st.plotly_chart(make_actual_vs_predicted_scatter(y_true, y_pred, model_name), use_container_width=True)
    with d2:
        st.plotly_chart(make_residual_histogram(y_true, y_pred, model_name), use_container_width=True)

    imp_source = model_name if model_name in summary["feature_importances"] else "Permutation (Validation)"
    imp_df = get_feature_importance_df(summary, imp_source)
    st.plotly_chart(
        make_feature_importance_chart(imp_df, f"Feature Importance — {imp_source} (Non-Causal Contribution)"),
        use_container_width=True,
    )
