"""Audio to band power on the 25 Test bands.

Follows the reference conversion in the starter notebook (cell 11): 2-second Hann periodogram
segments, band edges at centre x 10^(+-0.05), PSD bins summed over [low, high), and linear
averaging over the 30 segments of each minute. We keep the 2-second segment powers too, so that
passages can be shifted or stretched in time before minute averaging.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import periodogram

from vessel.grid import N_BANDS

SEGMENT_SECONDS = 2
SEGMENTS_PER_MINUTE = 30
BAND_CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(N_BANDS))


def segment_band_power(samples: np.ndarray, sample_rate_hz: int) -> np.ndarray:
    """One channel of audio -> mean-square power per 2-second segment, shape (n_segments, 25).

    Units follow the input (digital samples give digital power). Bands above Nyquist are NaN.
    A trailing incomplete segment is dropped.
    """
    samples = np.asarray(samples, dtype=np.float64)
    if samples.ndim != 1 or not np.isfinite(samples).all():
        raise ValueError("use one channel with finite samples")
    if sample_rate_hz <= 0 or int(sample_rate_hz) != sample_rate_hz:
        raise ValueError("use the actual integer sample rate")
    fs = float(sample_rate_hz)
    size = int(SEGMENT_SECONDS * fs)
    n_segments = samples.size // size
    if n_segments == 0:
        raise ValueError("audio is shorter than one segment")
    segments = samples[: n_segments * size].reshape(n_segments, size)
    freq, psd = periodogram(
        segments, fs=fs, window="hann", detrend="constant",
        return_onesided=True, scaling="density", axis=1,
    )
    df = freq[1] - freq[0]
    power = np.full((n_segments, N_BANDS), np.nan)
    for band, centre in enumerate(BAND_CENTRES):
        low, high = centre / 10**0.05, centre * 10**0.05
        bins = (freq >= low) & (freq < high)
        if high <= fs / 2 and bins.any():
            power[:, band] = psd[:, bins].sum(axis=1) * df
    return power


def minute_band_power(segment_power: np.ndarray) -> np.ndarray:
    """Average complete minutes of 2-second segment powers in linear units, shape (n_minutes, 25)."""
    segment_power = np.asarray(segment_power, dtype=float)
    minutes = segment_power.shape[0] // SEGMENTS_PER_MINUTE
    if minutes == 0:
        raise ValueError("less than one complete minute of segments")
    trimmed = segment_power[: minutes * SEGMENTS_PER_MINUTE]
    return trimmed.reshape(minutes, SEGMENTS_PER_MINUTE, N_BANDS).mean(axis=1)
