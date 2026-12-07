"""Connected-component hotspot detection on the 60x60 displacement grid."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import label

from src.data.loader import extract_grid_matrices


def detect_hotspots(
    disp_df: pd.DataFrame,
    dates: List[str],
    date_idx: int = -1,
    threshold_cm: float = 4.0,
    min_pixels: int = 6,
    spacing_m: float = 50.0,
) -> Tuple[np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Identify spatially connected displacement hotspots using 8-connected components.

    Returns:
        labeled_grid: 60x60 integer array (0 = background, 1..K = hotspot IDs).
        summary_df: Per-hotspot statistics (area, mean/max displacement, recent rate, centroid).
        history_df: Mean displacement per hotspot across all timestamps.
    """
    if date_idx < 0:
        date_idx = len(dates) + date_idx

    target_date = dates[date_idx]
    x_grid, y_grid, elev_grid, disp_grid = extract_grid_matrices(disp_df, target_date)

    if date_idx >= 1:
        _, _, _, prev_grid = extract_grid_matrices(disp_df, dates[date_idx - 1])
        rate_grid = disp_grid - prev_grid
    else:
        rate_grid = np.zeros_like(disp_grid)

    mask = disp_grid >= threshold_cm
    structure = np.ones((3, 3), dtype=int)  # 8-connectivity
    raw_labels, n_components = label(mask, structure=structure)

    # Filter by minimum pixel count and sort by max displacement descending
    valid_ids = []
    for cid in range(1, n_components + 1):
        comp_mask = raw_labels == cid
        if int(comp_mask.sum()) >= min_pixels:
            valid_ids.append((cid, float(disp_grid[comp_mask].max())))

    valid_ids.sort(key=lambda item: item[1], reverse=True)

    labeled_grid = np.zeros_like(raw_labels)
    summary_rows = []
    history_rows = []

    all_date_grids = {d: extract_grid_matrices(disp_df, d)[3] for d in dates}

    pixel_area_m2 = spacing_m * spacing_m
    for new_id, (old_id, _) in enumerate(valid_ids, start=1):
        comp_mask = raw_labels == old_id
        labeled_grid[comp_mask] = new_id
        n_pix = int(comp_mask.sum())
        area_m2 = n_pix * pixel_area_m2
        area_ha = area_m2 / 10000.0

        summary_rows.append(
            {
                "Hotspot ID": f"HS-{new_id:02d}",
                "Grid Cells": n_pix,
                "Area (ha)": round(area_ha, 2),
                "Mean Disp (cm)": round(float(disp_grid[comp_mask].mean()), 2),
                "Max Disp (cm)": round(float(disp_grid[comp_mask].max()), 2),
                "Latest Rate (cm/12d)": round(float(rate_grid[comp_mask].mean()), 3),
                "Mean Elev (m)": round(float(elev_grid[comp_mask].mean()), 1),
                "Centroid X (m)": round(float(x_grid[comp_mask].mean()), 0),
                "Centroid Y (m)": round(float(y_grid[comp_mask].mean()), 0),
            }
        )

        for d in dates:
            g = all_date_grids[d]
            history_rows.append(
                {
                    "Hotspot ID": f"HS-{new_id:02d}",
                    "Date": d,
                    "Mean Displacement (cm)": float(g[comp_mask].mean()),
                    "Max Displacement (cm)": float(g[comp_mask].max()),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    history_df = pd.DataFrame(history_rows)
    return labeled_grid, summary_df, history_df
