"""2D statistical, timeline, ML evaluation, and cross-section charts."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from config.settings import COLORS


def _base_2d_layout(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#FFFFFF"), x=0.01),
        paper_bgcolor=COLORS["panel_navy"],
        plot_bgcolor=COLORS["midnight_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=55, r=25, t=48, b=45),
        legend=dict(bgcolor="rgba(17,28,46,0.7)", bordercolor="rgba(255,255,255,0.1)"),
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.12)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.07)", zerolinecolor="rgba(255,255,255,0.12)")
    return fig


def make_rainfall_displacement_timeline(
    dates: List[str],
    mean_disp: List[float],
    max_disp: List[float],
    rainfall_12d: List[float],
    soil_moisture: List[float],
) -> go.Figure:
    """Dual-axis timeline comparing simulated rainfall/soil moisture with displacement."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=dates,
            y=rainfall_12d,
            name="12-Day Rainfall (mm)",
            marker_color="rgba(37, 137, 216, 0.55)",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=max_disp,
            name="Max Cumulative Disp (cm)",
            mode="lines+markers",
            line=dict(color=COLORS["gold"], width=2.5),
            marker=dict(size=7),
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=mean_disp,
            name="Mean Cumulative Disp (cm)",
            mode="lines+markers",
            line=dict(color=COLORS["electric_cyan"], width=2.2, dash="dot"),
            marker=dict(size=6),
        ),
        secondary_y=True,
    )
    fig.update_yaxes(title_text="12-Day Rainfall (mm)", secondary_y=False)
    fig.update_yaxes(title_text="Cumulative Displacement (cm)", secondary_y=True)
    fig.update_xaxes(title_text="Timestamp (12-day intervals)")
    return _base_2d_layout(fig, "Simulated Rainfall & Cumulative Displacement Timeline", height=370)


def make_displacement_histogram(values: np.ndarray, title: str, x_label: str = "Displacement (cm)") -> go.Figure:
    """Distribution histogram of grid displacement values."""
    fig = go.Figure(
        data=[
            go.Histogram(
                x=values.ravel(),
                nbinsx=45,
                marker_color=COLORS["electric_cyan"],
                opacity=0.85,
            )
        ]
    )
    fig.update_xaxes(title_text=x_label)
    fig.update_yaxes(title_text="Grid Cell Count")
    return _base_2d_layout(fig, title, height=340)


def make_feature_importance_chart(imp_df: pd.DataFrame, title: str) -> go.Figure:
    """Horizontal bar chart of ML feature importances."""
    fig = go.Figure(
        data=[
            go.Bar(
                x=imp_df["importance"],
                y=imp_df["label"],
                orientation="h",
                marker_color=COLORS["scientific_blue"],
            )
        ]
    )
    fig.update_xaxes(title_text="Relative Importance")
    fig.update_yaxes(title_text="")
    return _base_2d_layout(fig, title, height=420)


def make_actual_vs_predicted_scatter(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
    """Actual vs Predicted scatter plot with 1:1 reference line."""
    vmin = float(min(y_true.min(), y_pred.min()))
    vmax = float(max(y_true.max(), y_pred.max()))
    fig = go.Figure()
    fig.add_trace(
        go.Scattergl(
            x=y_true,
            y=y_pred,
            mode="markers",
            name="Test Samples",
            marker=dict(size=4, color=COLORS["electric_cyan"], opacity=0.45),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[vmin, vmax],
            y=[vmin, vmax],
            mode="lines",
            name="1:1 Ideal",
            line=dict(color=COLORS["gold"], width=2, dash="dash"),
        )
    )
    fig.update_xaxes(title_text="Actual Next 12-Day Increment (cm)")
    fig.update_yaxes(title_text="Predicted Next 12-Day Increment (cm)")
    return _base_2d_layout(fig, f"Test Set Actual vs Predicted — {model_name}", height=390)


def make_residual_histogram(y_true: np.ndarray, y_pred: np.ndarray, model_name: str) -> go.Figure:
    """Residual error distribution (Actual - Predicted) in cm."""
    residuals = y_true - y_pred
    fig = go.Figure(
        data=[
            go.Histogram(
                x=residuals,
                nbinsx=50,
                marker_color=COLORS["gold"],
                opacity=0.85,
            )
        ]
    )
    fig.update_xaxes(title_text="Residual (Actual - Predicted, cm)")
    fig.update_yaxes(title_text="Sample Count")
    return _base_2d_layout(fig, f"Test Residual Distribution — {model_name}", height=390)


def make_cross_section_profile_chart(
    profile_df: pd.DataFrame,
    selected_dates: List[str],
    title: str = "Cross-Sectional Displacement Profile",
) -> go.Figure:
    """Multi-date displacement lines along the selected transect."""
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    palette = [
        "#64748B", "#2589D8", "#42C6D9", "#28A66A", "#E9BB43", "#ED8735", "#D74747"
    ]
    for i, d in enumerate(selected_dates):
        color = palette[i % len(palette)]
        fig.add_trace(
            go.Scatter(
                x=profile_df["distance_m"],
                y=profile_df[d],
                mode="lines",
                name=f"Disp {d}",
                line=dict(color=color, width=2.2),
            ),
            secondary_y=False,
        )
    fig.add_trace(
        go.Scatter(
            x=profile_df["distance_m"],
            y=profile_df["elevation_m"],
            mode="lines",
            name="Elevation (m)",
            line=dict(color="rgba(255,255,255,0.35)", width=1.5, dash="dot"),
        ),
        secondary_y=True,
    )
    fig.update_xaxes(title_text="Distance Along Transect (m)")
    fig.update_yaxes(title_text="Cumulative Displacement (cm)", secondary_y=False)
    fig.update_yaxes(title_text="Terrain Elevation (m)", secondary_y=True)
    return _base_2d_layout(fig, title, height=400)
