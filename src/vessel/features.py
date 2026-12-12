"""Per-window features for the tabular model.

Every feature is computed from one window alone (a fixed per-window transformation), uses
observed cells only, and does not change when a constant dB offset is added to the window,
because absolute calibration is unverified.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from vessel.baselines import floor_excess_share
from vessel.grid import N_BANDS, N_MINUTES

GROUPS = {"low": slice(0, 9), "mid": slice(9, 16), "high": slice(16, 25)}
QUANTILES = (0.1, 0.2, 0.3, 0.5)


def _nan_stat(func, values, axis):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return func(values, axis=axis)


def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson correlation along axis 1 for each row, ignoring NaN pairs. NaN if undefined."""
    ok = np.isfinite(a) & np.isfinite(b)
    a = np.where(ok, a, np.nan)
    b = np.where(ok, b, np.nan)
    da = a - _nan_stat(np.nanmean, a, 1)[:, None]
    db = b - _nan_stat(np.nanmean, b, 1)[:, None]
    num = np.nansum(da * db, axis=1)
    den = np.sqrt(np.nansum(da**2, axis=1) * np.nansum(db**2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((den > 0) & (ok.sum(axis=1) >= 3), num / den, np.nan)


def window_features(x_db: np.ndarray) -> pd.DataFrame:
    """x_db: (n, 15, 25) in dB with NaN for missing cells. Returns one row of features per window."""
    x_db = np.asarray(x_db, dtype=float)
    if x_db.ndim != 3 or x_db.shape[1:] != (N_MINUTES, N_BANDS):
        raise ValueError("expected shape (n, 15, 25)")
    observed = np.isfinite(x_db)
    if not observed.any(axis=(1, 2)).all():
        raise ValueError("a window has no observed cells")
    n = len(x_db)
    feats: dict[str, np.ndarray] = {}

    # Physics proxies: energy above each band's own floor, at several floor quantiles.
    for q in QUANTILES:
        feats[f"floor_excess_q{int(q * 100)}"] = floor_excess_share(x_db, q)
        for name, sl in GROUPS.items():
            sub = x_db[:, :, sl]
            has = np.isfinite(sub).any(axis=(1, 2))
            vals = np.full(n, np.nan)
            if has.any():
                vals[has] = floor_excess_share(sub[has], q)
            feats[f"floor_excess_q{int(q * 100)}_{name}"] = vals

    # Levels relative to the window median remove any constant calibration offset.
    rel = x_db - _nan_stat(np.nanmedian, x_db.reshape(n, -1), 1)[:, None, None]
    energy = np.power(10.0, rel / 10.0)
    energy = np.where(observed, energy, 0.0)
    total = energy.sum(axis=(1, 2))

    # Spectral shape and per-band time behaviour.
    band_mean = _nan_stat(np.nanmean, rel, 1)
    band_max = _nan_stat(np.nanmax, rel, 1)
    band_min = _nan_stat(np.nanmin, rel, 1)
    band_median = _nan_stat(np.nanmedian, rel, 1)
    band_std = _nan_stat(np.nanstd, rel, 1)
    for j in range(N_BANDS):
        feats[f"b{j:02d}_mean"] = band_mean[:, j]
        feats[f"b{j:02d}_rise"] = band_max[:, j] - band_median[:, j]
        feats[f"b{j:02d}_range"] = band_max[:, j] - band_min[:, j]
        feats[f"b{j:02d}_std"] = band_std[:, j]
        feats[f"b{j:02d}_energy_share"] = energy[:, :, j].sum(axis=1) / total

    # Time profile. A missing cell takes its band's mean energy over the window's observed minutes,
    # so a blank or half-blank minute looks typical instead of silent. Bands with no observed
    # minute contribute nothing.
    counts = observed.sum(axis=1, keepdims=True)
    band_mean_energy = np.divide(energy.sum(axis=1, keepdims=True), counts,
                                 out=np.zeros_like(counts, dtype=float), where=counts > 0)
    filled = np.where(observed, energy, band_mean_energy)
    minute_energy = filled.sum(axis=2)
    minute_share = minute_energy / minute_energy.sum(axis=1, keepdims=True)
    ranked = -np.sort(-minute_share, axis=1)
    for k in range(N_MINUTES):
        feats[f"minute_share_rank{k:02d}"] = ranked[:, k]
    feats["top1_share"] = ranked[:, 0]
    feats["top3_share"] = ranked[:, :3].sum(axis=1)
    feats["top5_share"] = ranked[:, :5].sum(axis=1)
    # The peak and the quietest minute must be minutes with at least one observed cell.
    minute_observed = observed.any(axis=2)
    peak = np.where(minute_observed, minute_share, -np.inf).argmax(axis=1)
    feats["peak_minute"] = peak.astype(float)
    feats["peak_edge_distance"] = np.minimum(peak, N_MINUTES - 1 - peak).astype(float)
    t = np.arange(N_MINUTES, dtype=float)
    log_minute = np.where(minute_observed, np.log10(np.maximum(minute_energy, 1e-30)), np.nan)
    feats["trend_corr"] = _corr_rows(log_minute, np.tile(t, (n, 1)))

    # Synchrony across band groups: a passing vessel moves many bands together.
    group_series = {}
    for name, sl in GROUPS.items():
        g = _nan_stat(np.nanmean, rel[:, :, sl], 2)
        group_series[name] = g
        feats[f"{name}_rise"] = _nan_stat(np.nanmax, g, 1) - _nan_stat(np.nanmedian, g, 1)
        feats[f"{name}_energy_share"] = energy[:, :, sl].sum(axis=(1, 2)) / total
    feats["corr_low_mid"] = _corr_rows(group_series["low"], group_series["mid"])
    feats["corr_low_high"] = _corr_rows(group_series["low"], group_series["high"])
    feats["corr_mid_high"] = _corr_rows(group_series["mid"], group_series["high"])

    # Spectral slope at the loudest and the quietest minute.
    idx = np.arange(n)
    quiet = np.where(minute_observed, minute_share, np.inf).argmin(axis=1)
    for name, minute in (("peak", peak), ("quiet", quiet)):
        row = rel[idx, minute]
        low = _nan_stat(np.nanmean, row[:, GROUPS["low"]], 1)
        high = _nan_stat(np.nanmean, row[:, GROUPS["high"]], 1)
        feats[f"slope_{name}"] = low - high
    feats["slope_change"] = feats["slope_peak"] - feats["slope_quiet"]

    # Missing-data structure.
    feats["missing_frac"] = 1.0 - observed.mean(axis=(1, 2))
    feats["missing_minutes"] = (~observed.any(axis=2)).sum(axis=1).astype(float)
    feats["missing_bands"] = (~observed.any(axis=1)).sum(axis=1).astype(float)
    return pd.DataFrame(feats)
