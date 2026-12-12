"""Smooth relative acoustic channel gains for band-energy references."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vessel.backgrounds import BAND_CENTRES


@dataclass(frozen=True)
class ChannelConfig:
    enabled: bool = True
    part_probability: float = 0.7
    # Ranges narrowed in the T17 design review:
    # shallow seabeds cut high frequencies more than they boost them; SA sites are 10 to 50 m deep.
    tilt_min_db_decade: float = -8.0
    tilt_max_db_decade: float = 5.0
    corner_min_hz: float = 20.0
    corner_max_hz: float = 160.0
    low_cut_max_db_octave: float = 18.0
    low_cut_cap_db: float = 25.0
    ripple_rho_min: float = 0.6
    ripple_rho_max: float = 0.9
    ripple_sigma_min_db: float = 1.0
    ripple_sigma_max_db: float = 3.5
    ripple_cap_db: float = 8.0


def random_channel(rng: np.random.Generator,
                   config: ChannelConfig | None = None) -> np.ndarray:
    """Return 25 linear power gains. A common gain is removed at 500 Hz."""
    config = ChannelConfig() if config is None else config
    if not config.enabled:
        return np.ones(len(BAND_CENTRES))
    if not 0 <= config.part_probability <= 1:
        raise ValueError("part probability must be in [0, 1]")
    f = np.asarray(BAND_CENTRES)
    db = np.zeros(len(f))
    if rng.random() < config.part_probability:
        db += rng.uniform(config.tilt_min_db_decade, config.tilt_max_db_decade) * np.log10(f / 500)
    if rng.random() < config.part_probability:
        corner = np.exp(rng.uniform(np.log(config.corner_min_hz), np.log(config.corner_max_hz)))
        slope = rng.uniform(0, config.low_cut_max_db_octave)
        db -= np.minimum(config.low_cut_cap_db, slope * np.maximum(0, np.log2(corner / f)))
    if rng.random() < config.part_probability:
        rho = rng.uniform(config.ripple_rho_min, config.ripple_rho_max)
        sigma = rng.uniform(config.ripple_sigma_min_db, config.ripple_sigma_max_db)
        innovations = rng.normal(size=len(f))
        ripple = np.empty(len(f))
        ripple[0] = innovations[0]
        for i in range(1, len(f)):
            ripple[i] = rho * ripple[i - 1] + np.sqrt(1 - rho * rho) * innovations[i]
        db += np.clip(sigma * ripple, -config.ripple_cap_db, config.ripple_cap_db)
    # Removing a common scalar is harmless because gain_for_share solves it later.
    db -= np.interp(500, f, db)
    return np.power(10.0, db / 10.0)
