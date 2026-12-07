"""Interactive 3D Plotly surface, point-cloud, and bar visualizations for SlopeSense."""

from __future__ import annotations

from typing import Optional

import numpy as np
import plotly.graph_objects as go

from config.settings import COLORS, DISPLACEMENT_COLORSCALE


CAMERA_PRESETS = {
    "Isometric": dict(eye=dict(x=1.55, y=1.55, z=1.15)),
    "Top-Down": dict(eye=dict(x=0.0, y=0.0, z=2.3)),
    "South-East": dict(eye=dict(x=1.8, y=-1.4, z=0.95)),
    "Low-Angle": dict(eye=dict(x=1.9, y=1.2, z=0.45)),
}


def _apply_3d_layout(
    fig: go.Figure,
    title: str,
    z_label: str,
    vertical_exaggeration: float = 1.0,
    camera_preset: str = "Isometric",
    height: int = 560,
) -> go.Figure:
    """Apply consistent THEME.md 3D layout, units, and camera settings."""
    cam = CAMERA_PRESETS.get(camera_preset, CAMERA_PRESETS["Isometric"])
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#FFFFFF"), x=0.01),
        paper_bgcolor=COLORS["panel_navy"],
        plot_bgcolor=COLORS["panel_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        scene=dict(
            xaxis=dict(
                title="East–West X (m)",
                gridcolor="rgba(255,255,255,0.08)",
                backgroundcolor=COLORS["midnight_navy"],
            ),
            yaxis=dict(
                title="North–South Y (m)",
                gridcolor="rgba(255,255,255,0.08)",
                backgroundcolor=COLORS["midnight_navy"],
            ),
            zaxis=dict(
                title=z_label,
                gridcolor="rgba(255,255,255,0.08)",
                backgroundcolor=COLORS["midnight_navy"],
            ),
            aspectmode="manual",
            aspectratio=dict(x=1.0, y=1.0, z=0.45 * vertical_exaggeration),
            camera=cam,
        ),
    )
    return fig


def make_displacement_3d_surface(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    color_grid: Optional[np.ndarray] = None,
    title: str = "3D Displacement Surface",
    z_label: str = "Cumulative Displacement (cm)",
    colorbar_title: str = "Displacement (cm)",
    vertical_exaggeration: float = 1.0,
    camera_preset: str = "Isometric",
    cmin: Optional[float] = None,
    cmax: Optional[float] = None,
    height: int = 560,
) -> go.Figure:
    """Create an interactive Plotly 3D surface plot."""
    surface_color = color_grid if color_grid is not None else z_grid
    fig = go.Figure(
        data=[
            go.Surface(
                x=x_grid,
                y=y_grid,
                z=z_grid,
                surfacecolor=surface_color,
                colorscale=DISPLACEMENT_COLORSCALE,
                cmin=cmin,
                cmax=cmax,
                colorbar=dict(
                    title=dict(text=colorbar_title, font=dict(color="#E2E8F0")),
                    tickfont=dict(color="#E2E8F0"),
                    thickness=16,
                    len=0.75,
                ),
                hovertemplate=(
                    "X: %{x:.0f} m<br>"
                    "Y: %{y:.0f} m<br>"
                    "Z: %{z:.2f}<br>"
                    "Value: %{surfacecolor:.2f} cm"
                    "<extra></extra>"
                ),
            )
        ]
    )
    return _apply_3d_layout(fig, title, z_label, vertical_exaggeration, camera_preset, height)


def make_overlay_3d_surfaces(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    grid_a: np.ndarray,
    grid_b: np.ndarray,
    label_a: str,
    label_b: str,
    vertical_exaggeration: float = 1.0,
    camera_preset: str = "Isometric",
    height: int = 560,
) -> go.Figure:
    """Overlay Date A (semi-transparent cyan) and Date B (displacement colorscale) in 3D."""
    fig = go.Figure()
    fig.add_trace(
        go.Surface(
            x=x_grid,
            y=y_grid,
            z=grid_a,
            name=label_a,
            opacity=0.45,
            showscale=False,
            colorscale=[[0, "#42C6D9"], [1, "#42C6D9"]],
            hovertemplate=f"{label_a}<br>X: %{{x:.0f}} m<br>Y: %{{y:.0f}} m<br>Disp: %{{z:.2f}} cm<extra></extra>",
        )
    )
    fig.add_trace(
        go.Surface(
            x=x_grid,
            y=y_grid,
            z=grid_b,
            name=label_b,
            opacity=0.92,
            colorscale=DISPLACEMENT_COLORSCALE,
            colorbar=dict(
                title=dict(text=f"{label_b} (cm)", font=dict(color="#E2E8F0")),
                tickfont=dict(color="#E2E8F0"),
                thickness=16,
                len=0.75,
            ),
            hovertemplate=f"{label_b}<br>X: %{{x:.0f}} m<br>Y: %{{y:.0f}} m<br>Disp: %{{z:.2f}} cm<extra></extra>",
        )
    )
    return _apply_3d_layout(
        fig,
        f"3D Overlay: {label_a} (cyan) vs {label_b}",
        "Cumulative Displacement (cm)",
        vertical_exaggeration,
        camera_preset,
        height,
    )


def make_time_distance_3d_surface(
    distances_m: np.ndarray,
    dates: list[str],
    time_dist_matrix: np.ndarray,
    title: str = "3D Time–Distance Displacement Surface",
    height: int = 480,
) -> go.Figure:
    """Create a 3D surface where X=Distance along transect (m), Y=Date index, Z=Displacement (cm)."""
    y_idx = np.arange(len(dates))
    fig = go.Figure(
        data=[
            go.Surface(
                x=distances_m,
                y=y_idx,
                z=time_dist_matrix,
                colorscale=DISPLACEMENT_COLORSCALE,
                colorbar=dict(title="Displacement (cm)", thickness=14, len=0.75),
                hovertemplate="Dist: %{x:.0f} m<br>Date idx: %{y}<br>Disp: %{z:.2f} cm<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#FFFFFF"), x=0.01),
        paper_bgcolor=COLORS["panel_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=10, r=10, t=48, b=10),
        scene=dict(
            xaxis=dict(title="Transect Distance (m)", backgroundcolor=COLORS["midnight_navy"]),
            yaxis=dict(
                title="Timestamp",
                tickvals=y_idx,
                ticktext=[d[5:] for d in dates],
                backgroundcolor=COLORS["midnight_navy"],
            ),
            zaxis=dict(title="Displacement (cm)", backgroundcolor=COLORS["midnight_navy"]),
            camera=CAMERA_PRESETS["Isometric"],
        ),
    )
    return fig


def make_3d_point_cloud(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    elev_grid: np.ndarray,
    disp_grid: np.ndarray,
    title: str = "3D Spatial Point Cloud (Elevation vs Displacement)",
    height: int = 520,
) -> go.Figure:
    """3D scatter point cloud positioned by (X, Y, Elevation) and colored by Displacement (cm)."""
    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=x_grid.ravel(),
                y=y_grid.ravel(),
                z=elev_grid.ravel(),
                mode="markers",
                marker=dict(
                    size=3.2,
                    color=disp_grid.ravel(),
                    colorscale=DISPLACEMENT_COLORSCALE,
                    colorbar=dict(title="Disp (cm)", thickness=14, len=0.75),
                    opacity=0.88,
                ),
                hovertemplate="X: %{x:.0f} m<br>Y: %{y:.0f} m<br>Elev: %{z:.1f} m<br>Disp: %{marker.color:.2f} cm<extra></extra>",
            )
        ]
    )
    return _apply_3d_layout(fig, title, "Elevation (m)", vertical_exaggeration=1.0, height=height)


def make_3d_bar_chart(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    disp_grid: np.ndarray,
    step: int = 4,
    title: str = "3D Sampled Displacement Pillars",
    height: int = 520,
) -> go.Figure:
    """Render 3D vertical stems/bars on a subsampled grid for crisp scientific comparison."""
    xs = x_grid[::step, ::step].ravel()
    ys = y_grid[::step, ::step].ravel()
    zs = disp_grid[::step, ::step].ravel()

    line_x, line_y, line_z = [], [], []
    for x, y, z in zip(xs, ys, zs):
        line_x.extend([x, x, None])
        line_y.extend([y, y, None])
        line_z.extend([0.0, z, None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter3d(
            x=line_x,
            y=line_y,
            z=line_z,
            mode="lines",
            line=dict(color="rgba(66, 198, 217, 0.45)", width=4),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter3d(
            x=xs,
            y=ys,
            z=zs,
            mode="markers",
            marker=dict(
                size=5.5,
                color=zs,
                colorscale=DISPLACEMENT_COLORSCALE,
                colorbar=dict(title="Disp (cm)", thickness=14, len=0.75),
            ),
            showlegend=False,
            hovertemplate="X: %{x:.0f} m<br>Y: %{y:.0f} m<br>Disp: %{z:.2f} cm<extra></extra>",
        )
    )
    return _apply_3d_layout(fig, title, "Displacement (cm)", vertical_exaggeration=1.0, height=height)


def make_animated_interval_3d_surface(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    sub_dates: list[str],
    date_grids: list[np.ndarray],
    title: str = "Animated 3D Displacement Growth Across Selected Date Range",
    vertical_exaggeration: float = 1.2,
    camera_preset: str = "Isometric",
    height: int = 580,
) -> go.Figure:
    """Interactive animated 3D surface with Z-contour projection stepping from Date A to Date B."""
    zmin = float(min(g.min() for g in date_grids))
    zmax = float(max(g.max() for g in date_grids))
    if zmax <= zmin:
        zmax = zmin + 0.1

    frames = []
    for d, g in zip(sub_dates, date_grids):
        frames.append(
            go.Frame(
                name=d,
                data=[
                    go.Surface(
                        x=x_grid,
                        y=y_grid,
                        z=g,
                        surfacecolor=g,
                        colorscale=DISPLACEMENT_COLORSCALE,
                        cmin=zmin,
                        cmax=zmax,
                    )
                ],
            )
        )

    final_grid = date_grids[-1]
    fig = go.Figure(
        data=[
            go.Surface(
                x=x_grid,
                y=y_grid,
                z=final_grid,
                surfacecolor=final_grid,
                colorscale=DISPLACEMENT_COLORSCALE,
                cmin=zmin,
                cmax=zmax,
                contours=dict(
                    z=dict(
                        show=True,
                        usecolormap=True,
                        highlightcolor="#FFFFFF",
                        project=dict(z=True),
                    )
                ),
                lighting=dict(ambient=0.55, diffuse=0.8, specular=0.35, roughness=0.45),
                colorbar=dict(
                    title=dict(text="Disp (cm)", font=dict(color="#E2E8F0")),
                    tickfont=dict(color="#E2E8F0"),
                    thickness=16,
                    len=0.75,
                ),
                hovertemplate="X: %{x:.0f} m<br>Y: %{y:.0f} m<br>Disp: %{z:.2f} cm<extra></extra>",
            )
        ],
        frames=frames,
    )

    _apply_3d_layout(fig, title, "Displacement (cm)", vertical_exaggeration, camera_preset, height)
    fig.update_layout(
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.01,
                y=0.98,
                bgcolor="rgba(17, 28, 46, 0.85)",
                bordercolor="rgba(66, 198, 217, 0.45)",
                font=dict(color="#FFFFFF", size=12),
                buttons=[
                    dict(
                        label="▶ Play Simulation",
                        method="animate",
                        args=[None, {"frame": {"duration": 380, "redraw": True}, "fromcurrent": False}],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    ),
                ],
            )
        ],
        sliders=[
            dict(
                active=len(sub_dates) - 1,
                currentvalue={"prefix": "Date: ", "font": {"color": "#42C6D9", "size": 12}},
                pad={"t": 18, "b": 4},
                font={"color": "#CBD5E1", "size": 10},
                steps=[
                    dict(
                        method="animate",
                        args=[[d], {"frame": {"duration": 250, "redraw": True}, "mode": "immediate"}],
                        label=d[5:],
                    )
                    for d in sub_dates
                ],
            )
        ],
    )
    return fig
