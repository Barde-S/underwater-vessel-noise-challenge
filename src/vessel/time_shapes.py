"""Shape a two-second reference into fifteen minute band energies."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vessel.grid import N_BANDS, N_MINUTES
from vessel.passages import Passage, place

JITTER_MODES = ("iid", "correlated", "correlated_v5_1")


@dataclass(frozen=True)
class ShapeConfig:
    """Ranges from physics and allowed data (set in the T17 design review)."""

    stretch_min: float = 0.5
    stretch_max: float = 3.0  # ships at 1 to 4 km last 15 to 30+ minutes; VTUAD median is 5
    exponent_min: float = 10.0  # cylindrical spreading in shallow ducts
    exponent_max: float = 22.0  # high bottom loss
    width_min_min: float = 1.0  # 10 dB width: a boat at about 50 m
    width_max_min: float = 60.0  # a ship at 3 to 4 km
    t0_min_min: float = -25.0
    t0_max_min: float = 40.0
    jitter_min_db: float = 1.5
    jitter_max_db: float = 3.0


def _source_minutes(passage: Passage) -> np.ndarray:
    source = np.nan_to_num(passage.energy, nan=0.0)
    steps = int(60 / passage.resolution_s)
    if steps < 1 or not np.isclose(steps * passage.resolution_s, 60):
        raise ValueError("resolution must divide a minute")
    whole = len(source) // steps
    if whole < 1:
        # A short clip still gives one complete summary of its available duration.
        return source.mean(axis=0, keepdims=True)
    return source[:whole * steps].reshape(whole, steps, N_BANDS).mean(axis=1)


def minute_summary(rng: np.random.Generator, passage: Passage,
                   config: ShapeConfig | None = None) -> np.ndarray:
    """Average complete source minutes, resample in linear power, and place."""
    config = ShapeConfig() if config is None else config
    minutes = _source_minutes(passage)
    stretch = rng.uniform(config.stretch_min, config.stretch_max)
    length = max(1, round(len(minutes) * stretch))
    xp = np.arange(len(minutes), dtype=float)
    positions = np.linspace(0, max(0, len(minutes) - 1), length)
    sampled = np.stack([np.interp(positions, xp, minutes[:, b]) for b in range(N_BANDS)], axis=1)
    offset = int(rng.integers(1 - length, N_MINUTES))
    out = np.zeros((N_MINUTES, N_BANDS))
    lo, hi = max(0, offset), min(N_MINUTES, offset + length)
    out[lo:hi] = sampled[lo - offset:hi - offset]
    return out


def _correlated_jitter_db(rng: np.random.Generator, sigma: float,
                          band_rho: float, minute_rho: float) -> np.ndarray:
    """Stationary Gaussian field with separable AR(1) band and minute correlations."""
    jitter = rng.normal(size=(N_MINUTES, N_BANDS))
    for view, rho in ((jitter.T, band_rho), (jitter, minute_rho)):
        innovation_scale = np.sqrt(1 - rho**2)
        for i in range(1, len(view)):
            view[i] = rho * view[i - 1] + innovation_scale * view[i]
    return sigma * jitter


def spectrum_envelope(rng: np.random.Generator, passage: Passage,
                      config: ShapeConfig | None = None, *,
                      jitter_mode: str = "iid") -> np.ndarray:
    """Make a continuous CPA-like curve; wide widths give a nearly flat addition."""
    config = ShapeConfig() if config is None else config
    spectrum = np.nan_to_num(passage.energy, nan=0.0).mean(axis=0)
    exponent = rng.uniform(config.exponent_min, config.exponent_max)
    width = np.exp(rng.uniform(np.log(config.width_min_min), np.log(config.width_max_min)))
    # Energy is (1 + ((t-t0)/tau)^2)^(-N/20), so its level is -(N/2) log10(1 + x^2) dB and the
    # -10 dB point is at log10(1 + x^2) = 20/N. (The first version used 10/N, which doubled every width.)
    tau = width / (2 * np.sqrt(10**(20 / exponent) - 1))
    t0 = rng.uniform(config.t0_min_min, config.t0_max_min)
    t = np.arange(N_MINUTES, dtype=float) + 0.5
    envelope = np.power(1 + ((t - t0) / tau)**2, -exponent / 20)
    if jitter_mode == "iid":
        sigma = rng.uniform(config.jitter_min_db, config.jitter_max_db)
        jitter_db = rng.normal(0, sigma, (N_MINUTES, N_BANDS))
    elif jitter_mode == "correlated":
        jitter_db = _correlated_jitter_db(rng, rng.uniform(1.0, 2.0), 0.8, 0.6)
    elif jitter_mode == "correlated_v5_1":
        sigma = rng.uniform(0.5, 2.0)
        band_rho = rng.uniform(0.6, 0.85)
        minute_rho = rng.uniform(0.5, 0.8)
        jitter_db = _correlated_jitter_db(rng, sigma, band_rho, minute_rho)
    else:
        raise ValueError(f"unknown jitter mode {jitter_mode!r}")
    jitter = np.power(10.0, jitter_db / 10.0)
    return spectrum[None, :] * envelope[:, None] * jitter


def two_spectrum(rng: np.random.Generator, passage: Passage, *,
                 ambient_passage: Passage | None = None) -> np.ndarray:
    """Blend quiet and loud source spectra along a continuous CPA curve."""
    minutes = _source_minutes(passage)
    order = np.argsort(minutes.sum(axis=1), kind="stable")
    third = max(1, len(minutes) // 3)
    loud = minutes[order[-third:]].mean(axis=0)
    if ambient_passage is None:
        quiet = minutes[order[:third]].mean(axis=0)
        width = np.exp(rng.uniform(np.log(2.0), np.log(60.0)))
        t0 = rng.uniform(-15.0, 30.0)
    else:
        quiet = np.nan_to_num(ambient_passage.energy, nan=0.0).mean(axis=0)
        quiet_power = quiet.sum()
        if quiet_power <= 0 or not np.isfinite(quiet_power):
            raise ValueError("two-spectrum ambient clip needs positive finite total power")
        # Set the quiet-to-loud ratio over the full spectrum before the channel and mask.
        below_db = rng.uniform(3.0, 20.0)
        quiet = (quiet / quiet_power) * (loud.sum() * 10**(-below_db / 10))
        width = np.exp(rng.uniform(np.log(2.0), np.log(90.0)))
        pad = min(float(N_MINUTES), width / 2)
        t0 = rng.uniform(-pad, N_MINUTES + pad)
    tau = width / 6
    t = np.arange(N_MINUTES, dtype=float) + 0.5
    h = 1 / (1 + ((t - t0) / tau)**2)
    return (1 - h[:, None]) * quiet + h[:, None] * loud


def tile_full(rng: np.random.Generator, passage: Passage) -> np.ndarray:
    """Repeat the recorded steps from a random phase and average each minute."""
    source = np.nan_to_num(passage.energy, nan=0.0)
    steps = int(60 / passage.resolution_s)
    if steps < 1 or not np.isclose(steps * passage.resolution_s, 60):
        raise ValueError("resolution must divide a minute")
    phase = int(rng.integers(len(source)))
    indices = (phase + np.arange(N_MINUTES * steps)) % len(source)
    return source[indices].reshape(N_MINUTES, steps, N_BANDS).mean(axis=1)


def shape(rng: np.random.Generator, passage: Passage, mode: str,
          config: ShapeConfig | None = None, *,
          jitter_mode: str = "iid",
          ambient_passage: Passage | None = None) -> tuple[np.ndarray, dict]:
    if mode == "place":
        return place(rng, passage, return_info=True)
    if mode == "recorded":
        if passage.resolution_s != 60 or passage.energy.shape != (N_MINUTES, N_BANDS):
            raise ValueError("recorded mode needs a 15-minute reference")
        return np.nan_to_num(passage.energy, nan=0.0).copy(), {
            "crop_mode": mode, "stretch_factor": 1.0, "offset_s": 0.0,
            "resolution_s": passage.resolution_s}
    if mode == "tile_full":
        energy = tile_full(rng, passage)
    elif mode == "minute_summary":
        energy = minute_summary(rng, passage, config)
    elif mode == "spectrum_envelope":
        energy = spectrum_envelope(rng, passage, config, jitter_mode=jitter_mode)
    elif mode == "two_spectrum":
        energy = two_spectrum(rng, passage, ambient_passage=ambient_passage)
    elif mode in ("mean_flat", "mean_flat_drift"):
        spectrum = np.nan_to_num(passage.energy, nan=0.0).mean(axis=0)
        energy = np.repeat(spectrum[None, :], N_MINUTES, axis=0)
        if mode == "mean_flat_drift":
            drift_db = _correlated_jitter_db(rng, rng.uniform(0.5, 1.5), 0.8, 0.85)
            energy *= np.power(10.0, drift_db / 10.0)
    else:
        raise ValueError(f"unknown time mode {mode!r}")
    return energy, {"crop_mode": mode, "stretch_factor": 1.0,
                                          "offset_s": 0.0, "resolution_s": passage.resolution_s}
