"""Cross-section profile extraction across the 60x60 spatial grid."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd

from src.data.loader import extract_grid_matrices


def sample_transect(
    disp_df: pd.DataFrame,
    dates: List[str],
    start_rc: Tuple[int, int],
    end_rc: Tuple[int, int],
    n_samples: int = 80,
) -> Tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """Sample terrain elevation and multi-date displacement along a line from start_rc to end_rc.

    Returns:
        distances_m: 1D array of distance along transect in metres.
        profile_df: DataFrame with distance_m, x_m, y_m, elevation_m, and one column per date.
        time_dist_matrix: 2D array (n_dates x n_samples) of displacement in cm.
    """
    r0, c0 = start_rc
    r1, c1 = end_rc

    rows = np.linspace(r0, r1, n_samples)
    cols = np.linspace(c0, c1, n_samples)

    row_idx = np.clip(np.round(rows).astype(int), 0, 59)
    col_idx = np.clip(np.round(cols).astype(int), 0, 59)

    x_grid, y_grid, elev_grid, _ = extract_grid_matrices(disp_df, dates[0])
    xs = x_grid[row_idx, col_idx]
    ys = y_grid[row_idx, col_idx]
    elevs = elev_grid[row_idx, col_idx]

    distances_m = np.sqrt((xs - xs[0]) ** 2 + (ys - ys[0]) ** 2)

    data = {
        "sample_idx": np.arange(n_samples),
        "row": row_idx,
        "col": col_idx,
        "distance_m": distances_m,
        "x_m": xs,
        "y_m": ys,
        "elevation_m": elevs,
    }

    time_dist_rows = []
    for d in dates:
        _, _, _, disp_grid = extract_grid_matrices(disp_df, d)
        vals = disp_grid[row_idx, col_idx]
        data[d] = vals
        time_dist_rows.append(vals)

    profile_df = pd.DataFrame(data)
    time_dist_matrix = np.vstack(time_dist_rows)
    return distances_m, profile_df, time_dist_matrix
