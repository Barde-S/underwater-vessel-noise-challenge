"""Generic missing-cell patterns, set without inspecting Test."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vessel.grid import N_BANDS, N_MINUTES


@dataclass(frozen=True)
class MaskConfig:
    none_probability: float = 0.2
    max_missing: float = 0.5


def make_mask(rng: np.random.Generator, config: MaskConfig | None = None) -> np.ndarray:
    config = MaskConfig() if config is None else config
    if not 0 <= config.none_probability <= 1 or not 0 <= config.max_missing < 1:
        raise ValueError("invalid mask probabilities")
    observed = np.ones((N_MINUTES, N_BANDS), dtype=bool)
    if config.max_missing == 0 or rng.random() < config.none_probability:
        return observed
    rate = rng.uniform(min(0.01, config.max_missing), config.max_missing)
    modes = ("scattered", "minutes", "bands", "edge", "block", "combined")
    mode = str(rng.choice(modes))
    if mode == "scattered":
        observed &= rng.random(observed.shape) >= rate
    elif mode == "minutes":
        observed[rng.choice(N_MINUTES, max(1, round(rate * N_MINUTES)), replace=False), :] = False
    elif mode == "bands":
        observed[:, rng.choice(N_BANDS, max(1, round(rate * N_BANDS)), replace=False)] = False
    elif mode == "edge":
        width = max(1, round(rate * N_BANDS))
        if rng.random() < 0.5:
            observed[:, :width] = False
        else:
            observed[:, -width:] = False
    elif mode == "block":
        height = int(rng.integers(1, N_MINUTES + 1))
        width = max(1, min(N_BANDS, round(rate * observed.size / height)))
        row = int(rng.integers(0, N_MINUTES - height + 1))
        col = int(rng.integers(0, N_BANDS - width + 1))
        observed[row:row + height, col:col + width] = False
    else:
        observed &= rng.random(observed.shape) >= rate / 2
        observed[rng.choice(N_MINUTES, max(1, round(rate * N_MINUTES / 2)), replace=False), :] = False
        observed[:, rng.choice(N_BANDS, max(1, round(rate * N_BANDS / 2)), replace=False)] = False
    missing = np.flatnonzero(~observed.ravel())
    maximum = int(config.max_missing * observed.size)
    if len(missing) > maximum:
        restore = rng.choice(missing, len(missing) - maximum, replace=False)
        observed.ravel()[restore] = True
    if not observed.any():
        observed[int(rng.integers(N_MINUTES)), int(rng.integers(N_BANDS))] = True
    return observed
