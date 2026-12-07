"""2D Heatmaps for displacement, spatial differences, hotspots, and alerts."""

from __future__ import annotations

from typing import Optional

import numpy as np
import plotly.graph_objects as go

from config.settings import COLORS, DISPLACEMENT_COLORSCALE


def make_heatmap(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    title: str,
    colorbar_title: str = "Displacement (cm)",
    colorscale=DISPLACEMENT_COLORSCALE,
    zmin: Optional[float] = None,
    zmax: Optional[float] = None,
    height: int = 460,
) -> go.Figure:
    """Create a 2D scientific heatmap with physical coordinates and units."""
    fig = go.Figure(
        data=go.Heatmap(
            x=x_grid[0, :],
            y=y_grid[:, 0],
            z=z_grid,
            colorscale=colorscale,
            zmin=zmin,
            zmax=zmax,
            colorbar=dict(title=colorbar_title, thickness=14),
            hovertemplate="X: %{x:.0f} m<br>Y: %{y:.0f} m<br>Value: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#FFFFFF"), x=0.01),
        paper_bgcolor=COLORS["panel_navy"],
        plot_bgcolor=COLORS["midnight_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=55, r=20, t=46, b=46),
        xaxis=dict(title="East–West X (m)", scaleanchor="y", scaleratio=1),
        yaxis=dict(title="North–South Y (m)"),
    )
    return fig


def make_alert_map(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    level_grid: np.ndarray,
    title: str = "Spatial Demonstration Alert Classification",
    height: int = 460,
) -> go.Figure:
    """Discrete 4-level risk heatmap using THEME.md risk colours."""
    discrete_scale = [
        [0.0, COLORS["risk_stable"]],
        [0.24, COLORS["risk_stable"]],
        [0.25, COLORS["risk_watch"]],
        [0.49, COLORS["risk_watch"]],
        [0.50, COLORS["risk_elevated"]],
        [0.74, COLORS["risk_elevated"]],
        [0.75, COLORS["risk_critical"]],
        [1.0, COLORS["risk_critical"]],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            x=x_grid[0, :],
            y=y_grid[:, 0],
            z=level_grid,
            colorscale=discrete_scale,
            zmin=0,
            zmax=3,
            colorbar=dict(
                title="Level",
                tickvals=[0.375, 1.125, 1.875, 2.625],
                ticktext=["Stable", "Watch", "Elevated", "Critical"],
                thickness=14,
            ),
            hovertemplate="X: %{x:.0f} m<br>Y: %{y:.0f} m<br>Level: %{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#FFFFFF"), x=0.01),
        paper_bgcolor=COLORS["panel_navy"],
        plot_bgcolor=COLORS["midnight_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=55, r=20, t=46, b=46),
        xaxis=dict(title="East–West X (m)", scaleanchor="y", scaleratio=1),
        yaxis=dict(title="North–South Y (m)"),
    )
    return fig
