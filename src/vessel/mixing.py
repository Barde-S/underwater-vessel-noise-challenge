"""Scale and mix passage energy with real background energy."""

from __future__ import annotations

import numpy as np

from vessel.grid import added_share, db_to_energy, energy_to_db


def gain_for_share(background_E: np.ndarray, added_E: np.ndarray,
                   observed: np.ndarray, y: float) -> float:
    if not 0 <= y < 1:
        raise ValueError("requested share must be in [0, 1)")
    observed = np.asarray(observed, dtype=bool)
    B = float(np.sum(np.asarray(background_E)[observed]))
    A = float(np.sum(np.nan_to_num(added_E, nan=0.0)[observed]))
    if not np.isfinite(B) or B <= 0 or not np.isfinite(A) or A <= 0:
        raise ValueError("observed background and added energy must be positive")
    return 0.0 if y == 0 else y * B / ((1 - y) * A)


def mix(background_db: np.ndarray, passage_E: np.ndarray,
        mask: np.ndarray, y: float) -> tuple[np.ndarray, float, np.ndarray]:
    background_E = db_to_energy(background_db)
    added_E = np.nan_to_num(np.asarray(passage_E, dtype=float), nan=0.0)
    mask = np.asarray(mask, dtype=bool)
    if background_E.shape != added_E.shape or mask.shape != added_E.shape:
        raise ValueError("background, passage and mask shapes differ")
    observed = mask & np.isfinite(background_E)
    gain = gain_for_share(background_E, added_E, observed, y)
    scaled = gain * added_E
    masked_background = np.where(observed, background_E, np.nan)
    masked_added = np.where(observed, scaled, np.nan)
    mixture_E = masked_background + masked_added
    mixture_db = energy_to_db(mixture_E)
    y_true = float(added_share(masked_added, masked_background))
    cell_share = np.divide(masked_added, mixture_E,
                           out=np.full_like(mixture_E, np.nan), where=observed)
    return mixture_db, y_true, cell_share
