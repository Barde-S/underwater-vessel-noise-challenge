"""No-training baselines. Each one is a fixed transformation of a single window (allowed by the rules)."""

from __future__ import annotations

import warnings

import numpy as np

from vessel.grid import db_to_energy


def floor_excess_share(x_db: np.ndarray, quantile: float = 0.2) -> np.ndarray:
    """Energy above each band's own floor, as a share of the window's observed energy.

    x_db has shape (n, 15, 25) with NaN for missing cells. The floor of a band is the given
    quantile of its linear energy over the observed minutes of that window. Returns (n,).
    """
    if not 0.0 <= quantile <= 1.0:
        raise ValueError("quantile must be in [0, 1]")
    energy = db_to_energy(x_db)
    observed = np.isfinite(energy)
    if not observed.any(axis=(1, 2)).all():
        raise ValueError("a window has no observed cells")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an all-NaN band gives a NaN floor
        floor = np.nanquantile(energy, quantile, axis=1, keepdims=True)
    excess = np.where(observed & np.isfinite(floor), np.maximum(energy - floor, 0.0), 0.0)
    total = np.where(observed, energy, 0.0).sum(axis=(1, 2))
    return excess.sum(axis=(1, 2)) / total
