"""Recorded and physics-based vessel passage energy references."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vessel.backgrounds import BAND_CENTRES
from vessel.grid import N_BANDS, N_MINUTES


@dataclass(frozen=True)
class Passage:
    energy: np.ndarray
    source: str
    group: str
    resolution_s: float = 60.0

    def __post_init__(self):
        energy = np.asarray(self.energy, dtype=float)
        if energy.ndim != 2 or energy.shape[0] < 1 or energy.shape[1] != N_BANDS:
            raise ValueError("passage must have at least one step and 25 bands")
        if not np.isfinite(self.resolution_s) or self.resolution_s <= 0:
            raise ValueError("resolution_s must be positive and finite")
        if np.any(energy[np.isfinite(energy)] < 0):
            raise ValueError("passage energy must be nonnegative")
        object.__setattr__(self, "energy", energy)


@dataclass
class PassageBank:
    passages: list[Passage] = field(default_factory=list)

    def draw(self, rng: np.random.Generator) -> Passage:
        if not self.passages:
            return Passage(parametric_passage(rng), "parametric", f"synthetic-{rng.integers(2**63)}")
        return self.passages[int(rng.integers(len(self.passages)))]


def split_groups(bank: PassageBank, holdout_groups) -> tuple[PassageBank, PassageBank]:
    held = set(holdout_groups)
    train = [passage for passage in bank.passages if passage.group not in held]
    val = [passage for passage in bank.passages if passage.group in held]
    return PassageBank(train), PassageBank(val)


@dataclass(frozen=True)
class PassageConfig:
    minutes: int = N_MINUTES
    speed_m_s: float | None = None
    cpa_m: float | None = None
    cpa_time_min: float | None = None
    spreading: float | None = None
    ambient_probability: float = 0.3


@dataclass(frozen=True)
class PlacementConfig:
    stretch_min: float = 0.7
    stretch_max: float = 1.4
    fade_s: float = 30.0


def place(rng: np.random.Generator, passage: Passage,
          config: PlacementConfig | None = None, *, return_info: bool = False):
    """Stretch and place a sampled passage, then average its energy by minute."""
    config = PlacementConfig() if config is None else config
    if not 0 < config.stretch_min <= config.stretch_max or not 0 <= config.fade_s <= 30:
        raise ValueError("invalid placement configuration")
    stretch = float(rng.uniform(config.stretch_min, config.stretch_max))
    duration = passage.energy.shape[0] * passage.resolution_s * stretch
    offset = float(rng.uniform(60.0 - duration, 840.0))
    seconds = np.arange(N_MINUTES * 60, dtype=float) + 0.5 - offset
    within = (seconds >= 0) & (seconds < duration)
    # Sample centres are interpolated in linear energy. Outside the clip is silence.
    source_seconds = (np.arange(len(passage.energy)) + 0.5) * passage.resolution_s * stretch
    source = np.nan_to_num(passage.energy, nan=0.0)
    sampled = np.zeros((len(seconds), N_BANDS), dtype=float)
    for band in range(N_BANDS):
        sampled[within, band] = np.interp(seconds[within], source_seconds,
                                          source[:, band])
    fade = min(config.fade_s, duration / 2)
    if fade > 0:
        phase = seconds[within]
        taper = np.minimum(1.0, np.minimum(phase / fade, (duration - phase) / fade))
        sampled[within] *= np.maximum(taper, 0)[:, None]
    result = sampled.reshape(N_MINUTES, 60, N_BANDS).mean(axis=1)
    info = {"crop_mode": "place", "stretch_factor": stretch,
            "offset_s": offset, "resolution_s": passage.resolution_s}
    return (result, info) if return_info else result


def realise(rng: np.random.Generator, passage: Passage
            ) -> tuple[np.ndarray, dict[str, float | str]]:
    """Choose a full-length crop or second-resolution placement."""
    if passage.resolution_s == 60 and len(passage.energy) >= N_MINUTES:
        mode = str(rng.choice(("continuous", "short")))
        return crop(rng, passage, mode), {"crop_mode": mode, "stretch_factor": 1.0,
                                         "offset_s": 0.0, "resolution_s": passage.resolution_s}
    return place(rng, passage, return_info=True)


def parametric_passage(rng: np.random.Generator,
                       config: PassageConfig | None = None) -> np.ndarray:
    config = PassageConfig() if config is None else config
    if config.minutes < N_MINUTES:
        raise ValueError("passage needs at least 15 minutes")
    fc = np.asarray(BAND_CENTRES)
    # Integrate source spectral density over each deci-decade band.
    f = fc[:, None] * np.geomspace(10**-0.05, 10**0.05, 65)[None, :]
    density_db = 230 - 35.94 * np.log10(f) + 9.17 * np.log10(1 + (f / 340)**2)
    spectrum = np.trapezoid(10**(density_db / 10), f, axis=1)
    spectrum *= 10**(rng.normal(0, 5) / 10)
    noise = rng.normal(size=N_BANDS)
    jitter = np.empty(N_BANDS)
    jitter[0] = noise[0]
    rho = 0.85
    for band in range(1, N_BANDS):
        jitter[band] = rho * jitter[band - 1] + np.sqrt(1 - rho**2) * noise[band]
    spectrum *= 10**(3 * jitter / 10)
    for _ in range(int(rng.integers(0, 4))):
        band = int(rng.choice(np.flatnonzero(fc < 500)))
        spectrum[band] *= 10**(rng.uniform(3, 10) / 10)
    speed = config.speed_m_s if config.speed_m_s is not None else rng.uniform(2, 12)
    cpa = config.cpa_m if config.cpa_m is not None else np.exp(rng.uniform(np.log(50), np.log(5000)))
    cpa_time = config.cpa_time_min if config.cpa_time_min is not None else rng.uniform(-5, 20)
    spreading = config.spreading if config.spreading is not None else rng.uniform(12, 20)
    f_khz = fc / 1000
    alpha = (0.11 * f_khz**2 / (1 + f_khz**2)
             + 44 * f_khz**2 / (4100 + f_khz**2)
             + 2.75e-4 * f_khz**2 + 0.003)
    seconds = np.arange(config.minutes * 60, dtype=float) + 0.5
    range_m = np.sqrt(cpa**2 + (speed * (seconds - cpa_time * 60))**2)
    loss_db = spreading * np.log10(range_m[:, None]) + range_m[:, None] * alpha / 1000
    second_energy = spectrum[None, :] * 10**(-loss_db / 10)
    minute_energy = second_energy.reshape(config.minutes, 60, N_BANDS).mean(axis=1)
    if rng.random() < config.ambient_probability:
        minute_energy += rng.uniform(0, 0.3) * minute_energy.mean(axis=0)
    return minute_energy


def crop(rng: np.random.Generator, passage: Passage | np.ndarray,
         mode: str) -> np.ndarray:
    energy = passage.energy if isinstance(passage, Passage) else np.asarray(passage)
    if energy.shape[0] < N_MINUTES or energy.shape[1] != N_BANDS:
        raise ValueError("passage shape is invalid")
    start = int(rng.integers(energy.shape[0] - N_MINUTES + 1))
    segment = energy[start:start + N_MINUTES].copy()
    if mode == "continuous":
        return segment
    if mode != "short":
        raise ValueError("mode must be continuous or short")
    length = int(rng.integers(2, 11))
    position = int(rng.integers(N_MINUTES - length + 1))
    result = np.zeros_like(segment)
    result[position:position + length] = segment[position:position + length]
    result[position] *= 0.5
    result[position + length - 1] *= 0.5
    return result
