"""Window layout, unit conversion and the official target formula.

Every other module uses these functions, so the target is computed in one place only.
Source of the formula: docs/zindi_pages/evaluation.md.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

N_MINUTES = 15
N_BANDS = 25

_COL_RE = re.compile(r"^m(\d+)_TOL_([0-9.]+)$")


def db_to_energy(level_db: np.ndarray) -> np.ndarray:
    """Convert dB levels to linear energy. NaN (missing) stays NaN."""
    return np.power(10.0, np.asarray(level_db, dtype=float) / 10.0)


def energy_to_db(energy: np.ndarray) -> np.ndarray:
    """Convert linear energy to dB. NaN stays NaN; zero or negative energy is an error."""
    energy = np.asarray(energy, dtype=float)
    if np.any(energy[np.isfinite(energy)] <= 0):
        raise ValueError("energy must be positive to convert to dB")
    return 10.0 * np.log10(energy)


def parse_feature_columns(columns: list[str]) -> tuple[list[str], np.ndarray]:
    """Return the feature columns ordered as (minute, band) and the band centres in Hz.

    Raises ValueError if the columns do not form a full 15 x 25 grid.
    """
    cells: dict[tuple[int, float], str] = {}
    for col in columns:
        match = _COL_RE.match(col)
        if match:
            cells[(int(match.group(1)), float(match.group(2)))] = col
    minutes = sorted({m for m, _ in cells})
    bands = sorted({b for _, b in cells})
    if len(minutes) != N_MINUTES or len(bands) != N_BANDS or len(cells) != N_MINUTES * N_BANDS:
        raise ValueError(
            f"expected {N_MINUTES} minutes x {N_BANDS} bands, got "
            f"{len(minutes)} x {len(bands)} ({len(cells)} cells)"
        )
    ordered = [cells[(m, b)] for m in minutes for b in bands]
    return ordered, np.array(bands)


def frame_to_grid(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Turn a Test-style frame into an array of shape (n_windows, 15, 25) in dB, plus band centres."""
    ordered, bands = parse_feature_columns(list(frame.columns))
    values = frame[ordered].to_numpy(dtype=float)
    return values.reshape(len(frame), N_MINUTES, N_BANDS), bands


def added_share(added_energy: np.ndarray, background_energy: np.ndarray) -> np.ndarray:
    """Official target: sum(added) / sum(added + background) over observed cells.

    Inputs are linear energy with shape (..., 15, 25). A cell is observed when the
    background is finite (a blank cell in the mixture means the cell is missing).
    Returns one value per window. A window with no observed cells is an error,
    because the target is undefined for it.
    """
    added = np.asarray(added_energy, dtype=float)
    background = np.asarray(background_energy, dtype=float)
    if added.shape != background.shape:
        raise ValueError("added and background must have the same shape")
    if np.any(added[np.isfinite(added)] < 0):
        raise ValueError("added energy must not be negative")
    observed = np.isfinite(background) & np.isfinite(added)
    if not np.all(observed.any(axis=(-2, -1))):
        raise ValueError("a window has no observed cells")
    added_sum = np.where(observed, added, 0.0).sum(axis=(-2, -1))
    total_sum = np.where(observed, added + background, 0.0).sum(axis=(-2, -1))
    return added_sum / total_sum
