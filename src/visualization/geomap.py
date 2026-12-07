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
    title: str = "Geospatial Map & ML Prediction — 23.751556° N, 86.420333° E",
    basemap: str = "Satellite Imagery",
    station_df: Optional[pd.DataFrame] = None,
    zoom: float = 13.7,
    pitch: float = 55.0,
    bearing: float = -35.0,
    height: int = 580,
) -> go.Figure:
    """Create an interactive Plotly Mapbox figure centered at 23.751556° N, 86.420333° E."""
    lats, lons = grid_to_target_latlon(disp_df["x_m"].to_numpy(), disp_df["y_m"].to_numpy())
    vals = values.ravel()

    fig = go.Figure()

    # Grid points colored by displacement / ML prediction
    fig.add_trace(
        go.Scattermap(
            lat=lats,
            lon=lons,
            mode="markers",
            name="Study Grid (60×60)",
            marker=dict(
                size=7.5,
                color=vals,
                colorscale=DISPLACEMENT_COLORSCALE,
                opacity=0.72,
                colorbar=dict(
                    title=dict(text=colorbar_title, font=dict(color="#E2E8F0")),
                    tickfont=dict(color="#E2E8F0"),
                    thickness=14,
                    len=0.75,
                ),
            ),
            text=[
                f"Lat: {la:.5f}° N<br>Lon: {lo:.5f}° E<br>Value: {v:.3f}"
                for la, lo, v in zip(lats, lons, vals)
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
            marker=dict(size=15, color=COLORS["gold"]),
            text=["★ 23.7516°N, 86.4203°E"],
            textposition="top right",
            textfont=dict(color="#FFFFFF", size=12),
            hovertemplate="Anchor: 23.751556° N, 86.420333° E<extra></extra>",
        )
    )

    # Optional real sensor stations ring around the target site
    if station_df is not None and not station_df.empty:
        n_st = len(station_df)
        angles = np.linspace(0, 2 * np.pi, n_st, endpoint=False)
        r_deg = 0.0055
        st_lats = TARGET_LAT + r_deg * np.sin(angles)
        st_lons = TARGET_LON + (r_deg / np.cos(np.radians(TARGET_LAT))) * np.cos(angles)
        fig.add_trace(
            go.Scattermap(
                lat=st_lats,
                lon=st_lons,
                mode="markers+text",
                name="Sensor Stations (t6–t15)",
                marker=dict(size=11, color=COLORS["electric_cyan"]),
                text=station_df["Station"].tolist(),
                textposition="bottom center",
                textfont=dict(color="#42C6D9", size=11),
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

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#FFFFFF"), x=0.01),
        paper_bgcolor=COLORS["panel_navy"],
        font=dict(family="Inter, sans-serif", color="#E2E8F0"),
        height=height,
        margin=dict(l=0, r=0, t=44, b=0),
        legend=dict(
            bgcolor="rgba(11, 18, 32, 0.82)",
            bordercolor="rgba(66, 198, 217, 0.3)",
            x=0.01,
            y=0.99,
        ),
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
