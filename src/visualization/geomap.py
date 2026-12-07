"""Interactive Geospatial Satellite & ML Prediction Map centered at 23.751556° N, 86.420333° E."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config.settings import COLORS, DISPLACEMENT_COLORSCALE

TARGET_LAT = 23.751556
TARGET_LON = 86.420333

MAP_CAMERA_PRESETS = {
    "Tilted 3D Aerial (55°)": dict(pitch=55, bearing=-35, zoom=13.7),
    "Oblique South-East (45°)": dict(pitch=45, bearing=135, zoom=13.6),
    "Oblique North-West (50°)": dict(pitch=50, bearing=-120, zoom=13.6),
    "Low-Angle Horizon (60°)": dict(pitch=60, bearing=25, zoom=14.1),
    "Top-Down Satellite (0°)": dict(pitch=0, bearing=0, zoom=13.3),
}


def grid_to_target_latlon(
    x_m: np.ndarray,
    y_m: np.ndarray,
    center_lat: float = TARGET_LAT,
    center_lon: float = TARGET_LON,
) -> tuple[np.ndarray, np.ndarray]:
    """Project local metric grid (x_m, y_m) around (center_lat, center_lon)."""
    dx = x_m - float(np.mean(x_m))
    dy = y_m - float(np.mean(y_m))
    lats = center_lat + (dy / 111320.0)
    lons = center_lon + (dx / (111320.0 * np.cos(np.radians(center_lat))))
    return lats, lons


def build_geospatial_prediction_map(
    disp_df: pd.DataFrame,
    values: np.ndarray,
    colorbar_title: str = "Pred Δ (cm)",
    title: str = "360° Geospatial Prediction Map — 23.751556° N, 86.420333° E",
    basemap: str = "Satellite Imagery",
    station_df: Optional[pd.DataFrame] = None,
    zoom: float = 13.8,
    pitch: float = 55.0,
    bearing: float = -35.0,
    cmin: Optional[float] = None,
    cmax: Optional[float] = None,
    enable_360_orbit: bool = True,
    height: int = 760,
) -> go.Figure:
    """Create a large, 360°-orbitable Plotly Mapbox/MapLibre figure centered at 23.751556° N, 86.420333° E."""
    lats, lons = grid_to_target_latlon(disp_df["x_m"].to_numpy(), disp_df["y_m"].to_numpy())
    vals = values.ravel()

    # Use fixed physical scale when cmin/cmax are supplied so slider changes visibly alter color & size
    v_min = float(cmin) if cmin is not None else float(np.min(vals))
    v_max = float(cmax) if cmax is not None else float(np.max(vals))
    v_span = max(v_max - v_min, 1e-4)
    norm_vals = np.clip((vals - v_min) / v_span, 0.0, 1.0)
    dyn_sizes = 4.5 + norm_vals * 13.5

    fig = go.Figure()

    # Grid points dynamically scaled and colored by ML prediction / displacement
    fig.add_trace(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode="markers",
            name="Study Grid (60×60)",
            marker=dict(
                size=dyn_sizes,
                color=vals,
                colorscale=DISPLACEMENT_COLORSCALE,
                cmin=v_min,
                cmax=v_max,
                opacity=0.80,
                colorbar=dict(
                    title=dict(text=colorbar_title, font=dict(color="#E2E8F0")),
                    tickfont=dict(color="#E2E8F0"),
                    thickness=16,
                    len=0.78,
                ),
            ),
            text=[
                f"Lat: {la:.5f}° N<br>Lon: {lo:.5f}° E<br>Value: {v:.3f}<br>Zone: "
                + (
                    "Critical Peak" if nv >= 0.88
                    else "High Movement" if nv >= 0.72
                    else "Elevated Watch" if nv >= 0.56
                    else "Moderate" if nv >= 0.38
                    else "Low" if nv >= 0.18
                    else "Stable / Negligible"
                )
                for la, lo, v, nv in zip(lats, lons, vals, norm_vals)
            ],
            hoverinfo="text",
        )
    )

    # Target coordinate anchor marker
    fig.add_trace(
        go.Scattermap(
            lat=[TARGET_LAT],
            lon=[TARGET_LON],
            mode="markers+text",
            name="Target Anchor (23.751556° N, 86.420333° E)",
            marker=dict(size=16, color=COLORS["gold"]),
            text=["★ 23.7516°N, 86.4203°E"],
            textposition="top right",
            textfont=dict(color="#FFFFFF", size=12),
            hovertemplate="Anchor: 23.751556° N, 86.420333° E<extra></extra>",
        )
    )

    # Optional real sensor stations ring around the target site (sized & colored by 5-day prediction)
    if station_df is not None and not station_df.empty:
        n_st = len(station_df)
        angles = np.linspace(0, 2 * np.pi, n_st, endpoint=False)
        r_deg = 0.0058
        st_lats = TARGET_LAT + r_deg * np.sin(angles)
        st_lons = TARGET_LON + (r_deg / np.cos(np.radians(TARGET_LAT))) * np.cos(angles)

        st_preds = station_df["5-Day Pred disp_mag"].to_numpy()
        st_sizes = 11.0 + np.clip(st_preds / max(float(st_preds.max()), 1.0), 0.0, 1.0) * 12.0
        st_colors = [
            COLORS["risk_critical"] if s == "CRITICAL SURGE"
            else (COLORS["risk_watch"] if s == "WATCH" else COLORS["electric_cyan"])
            for s in station_df["Detector Status"]
        ]

        fig.add_trace(
            go.Scattermap(
                lat=st_lats,
                lon=st_lons,
                mode="markers+text",
                name="Sensor Stations (t6–t15)",
                marker=dict(size=st_sizes, color=st_colors),
                text=station_df["Station"].tolist(),
                textposition="bottom center",
                textfont=dict(color="#FFFFFF", size=11),
                customdata=station_df[["Current disp_mag", "5-Day Pred disp_mag", "Detector Status"]].to_numpy(),
                hovertemplate=(
                    "Station: %{text}<br>"
                    "Current disp_mag: %{customdata[0]:.3f}<br>"
                    "5-Day Pred: %{customdata[1]:.3f}<br>"
                    "Status: %{customdata[2]}<extra></extra>"
                ),
            )
        )

    if basemap == "Satellite Imagery":
        mb_style = "white-bg"
        mb_layers = [
            {
                "below": "traces",
                "sourcetype": "raster",
                "sourceattribution": "Esri World Imagery",
                "source": [
                    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
                ],
            }
        ]
    elif basemap == "Dark Geospatial":
        mb_style = "carto-darkmatter"
        mb_layers = []
    else:
        mb_style = "open-street-map"
        mb_layers = []

    updatemenus = []
    if enable_360_orbit:
        bearings = np.linspace(bearing, bearing + 360, 25)[:-1]
        fig.frames = [
            go.Frame(
                name=f"deg_{i}",
                layout=dict(map=dict(bearing=float(((b + 180) % 360) - 180), pitch=pitch, zoom=zoom)),
            )
            for i, b in enumerate(bearings)
        ]
        updatemenus = [
            dict(
                type="buttons",
                showactive=False,
                x=0.01,
                y=0.02,
                xanchor="left",
                yanchor="bottom",
                bgcolor="rgba(11, 18, 32, 0.88)",
                bordercolor="rgba(66, 198, 217, 0.5)",
                font=dict(color="#FFFFFF", size=12),
                buttons=[
                    dict(
                        label="🔄 360° Orbit",
                        method="animate",
                        args=[None, {"frame": {"duration": 180, "redraw": False}, "fromcurrent": True, "transition": {"duration": 160}}],
                    ),
                    dict(
                        label="⏸ Stop",
                        method="animate",
                        args=[[None], {"frame": {"duration": 0, "redraw": False}, "mode": "immediate"}],
                    ),
                ],
            )
        ]

    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color="#FFFFFF"), x=0.01),
        paper_bgcolor=COLORS["panel_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0"),
        height=height,
        margin=dict(l=0, r=0, t=46, b=0),
        legend=dict(
            bgcolor="rgba(11, 18, 32, 0.84)",
            bordercolor="rgba(66, 198, 217, 0.3)",
            x=0.01,
            y=0.98,
        ),
        updatemenus=updatemenus,
        map=dict(
            style=mb_style,
            layers=mb_layers,
            center=dict(lat=TARGET_LAT, lon=TARGET_LON),
            zoom=zoom,
            pitch=pitch,
            bearing=bearing,
        ),
    )
    return fig
