"""Contour and filled-contour visualizations for displacement grids."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from config.settings import COLORS, DISPLACEMENT_COLORSCALE


def make_contour_plot(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    title: str,
    filled: bool = True,
    colorbar_title: str = "Displacement (cm)",
    height: int = 460,
) -> go.Figure:
    """Create a filled or line contour map from a 2D displacement grid."""
    coloring = "fill" if filled else "lines"
    fig = go.Figure(
        data=go.Contour(
            x=x_grid[0, :],
            y=y_grid[:, 0],
            z=z_grid,
            colorscale=DISPLACEMENT_COLORSCALE,
            contours=dict(
                coloring=coloring,
                showlabels=True,
                labelfont=dict(size=10, color="#FFFFFF"),
            ),
            line=dict(width=1.4 if not filled else 0.7),
            colorbar=dict(title=colorbar_title, thickness=14),
            hovertemplate="X: %{x:.0f} m<br>Y: %{y:.0f} m<br>Disp: %{z:.2f} cm<extra></extra>",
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
