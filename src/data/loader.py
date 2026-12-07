"""Data loading utilities with Streamlit caching and provenance tracking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from config.settings import (
    DISPLACEMENT_CSV,
    ENVIRONMENT_CSV,
    MAPS_DIR,
    METADATA_JSON,
    ML_RECORDS_CSV,
    PREVIEW_MONTAGE,
    PROVENANCE_LABEL,
)


@st.cache_data(show_spinner=False)
def load_metadata() -> Dict:
    """Load documentation/metadata.json."""
    with open(METADATA_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_displacement_data() -> pd.DataFrame:
    """Load the 60x60 Sindri demonstration displacement grid."""
    df = pd.read_csv(DISPLACEMENT_CSV)
    return df.sort_values(["row", "col"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_environment_data() -> pd.DataFrame:
    """Load the date-aligned simulated environmental dataset."""
    df = pd.read_csv(ENVIRONMENT_CSV)
    df["timestamp_dt"] = pd.to_datetime(df["timestamp"])
    return df.sort_values("timestamp_dt").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_ml_training_records() -> pd.DataFrame:
    """Load the scenario-based multimodal ML training dataset."""
    return pd.read_csv(ML_RECORDS_CSV)


def get_displacement_dates(df: pd.DataFrame) -> List[str]:
    """Return sorted list of YYYY-MM-DD date strings from displacement columns."""
    disp_cols = [c for c in df.columns if c.startswith("disp_cm_")]
    dates = [
        f"{c.replace('disp_cm_', '')[:4]}-{c.replace('disp_cm_', '')[4:6]}-{c.replace('disp_cm_', '')[6:8]}"
        for c in disp_cols
    ]
    return sorted(dates)


def date_to_col(date_str: str) -> str:
    """Convert YYYY-MM-DD to disp_cm_YYYYMMDD."""
    return f"disp_cm_{date_str.replace('-', '')}"


def extract_grid_matrices(
    df: pd.DataFrame, date_str: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return 2D (60x60) arrays for X (m), Y (m), Elevation (m), and Cumulative Displacement (cm)."""
    n_rows = int(df["row"].max()) + 1
    n_cols = int(df["col"].max()) + 1
    col_name = date_to_col(date_str)

    x_grid = df["x_m"].to_numpy().reshape(n_rows, n_cols)
    y_grid = df["y_m"].to_numpy().reshape(n_rows, n_cols)
    elev_grid = df["elevation_m"].to_numpy().reshape(n_rows, n_cols)
    disp_grid = df[col_name].to_numpy().reshape(n_rows, n_cols)
    return x_grid, y_grid, elev_grid, disp_grid


def extract_interval_grid(
    df: pd.DataFrame, date_a: str, date_b: str
) -> np.ndarray:
    """Return 2D (60x60) interval displacement (Date B - Date A) in cm."""
    _, _, _, grid_a = extract_grid_matrices(df, date_a)
    _, _, _, grid_b = extract_grid_matrices(df, date_b)
    return grid_b - grid_a


@st.cache_data(show_spinner=False)
def load_reference_images() -> Dict[str, Path]:
    """Discover available satellite-style map images and preview montage."""
    images: Dict[str, Path] = {}
    if PREVIEW_MONTAGE.exists():
        images["preview_montage"] = PREVIEW_MONTAGE
    if MAPS_DIR.exists():
        for p in sorted(MAPS_DIR.glob("*.png")):
            images[p.stem] = p
    return images


def load_pil_image(path: Path) -> Image.Image:
    """Load an image via Pillow."""
    return Image.open(path)


def get_provenance_summary() -> Dict[str, str]:
    """Return structured provenance metadata for UI display."""
    return {
        "status": PROVENANCE_LABEL,
        "displacement": "Generated 60x60 spatial grid (50 m spacing, 10 timestamps, 2026-08-11 to 2026-11-27)",
        "environment": "Generated date-aligned meteorological & soil moisture series",
        "ml_records": "20 synthetic scenarios (30x30 grid x 15 dates = 216,000 records)",
        "imagery": "Rendered from numerical displacement arrays; not raw Sentinel-1 or SNAP outputs",
    }
