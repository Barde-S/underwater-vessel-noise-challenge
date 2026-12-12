"""Clean and sample real South African background windows."""

from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from vessel.grid import N_BANDS, N_MINUTES

BAND_CENTRES = (31.6, 39.8, 50.1, 63.1, 79.4, 100.0, 125.9, 158.5,
                199.5, 251.2, 316.2, 398.1, 501.2, 631.0, 794.3,
                1000.0, 1258.9, 1584.9, 1995.3, 2511.9, 3162.3,
                3981.1, 5011.9, 6309.6, 7943.3)
BANDS = [f"TOL_{f:g}" for f in BAND_CENTRES]
FIELDS = ["site", "recorder", "t", "dur", *BANDS]


def site_id(site: str) -> int:
    match = re.match(r"^(\d+)", str(site))
    if match is None:
        raise ValueError(f"site lacks a leading numeric ID: {site!r}")
    return int(match.group(1))


def load_site(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path, columns=FIELDS)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    levels = df[BANDS].to_numpy(dtype=float)
    negative = (levels < 0).any(axis=1)
    nonfinite = ~np.isfinite(levels).all(axis=1)
    duration = ~pd.to_numeric(df["dur"], errors="coerce").between(55, 65).to_numpy()
    keep = ~(negative | nonfinite | duration)
    counts = {"negative": int(negative.sum()), "nonfinite": int(nonfinite.sum()),
              "duration": int(duration.sum()), "total": int((~keep).sum())}
    return df.loc[keep].copy(), counts


def windows(df: pd.DataFrame, n: int = N_MINUTES, stride: int | None = None
            ) -> tuple[np.ndarray, pd.DataFrame]:
    if n < 1 or stride is not None and stride < 1:
        raise ValueError("n and stride must be positive")
    stride = n if stride is None else stride
    arrays = []
    records = []
    ordered = df.sort_values(["site", "recorder", "t"])
    for (site, recorder), group in ordered.groupby(["site", "recorder"], sort=False):
        times = pd.to_datetime(group["t"]).to_numpy(dtype="datetime64[ns]")
        levels = group[BANDS].to_numpy(dtype=float)
        seconds = np.diff(times).astype("timedelta64[s]").astype(int)
        breaks = np.r_[0, np.flatnonzero((seconds < 55) | (seconds > 65)) + 1, len(group)]
        for lo, hi in pairwise(breaks):
            for start in range(lo, hi - n + 1, stride):
                arrays.append(levels[start:start + n])
                records.append((site_id(site), str(site), str(recorder), times[start], 0))
    X = np.stack(arrays) if arrays else np.empty((0, n, N_BANDS), dtype=float)
    meta = pd.DataFrame(records, columns=["site_id", "site", "recorder", "start",
                                          "n_missing_minutes"])
    return X, meta


def windows_slotted(df: pd.DataFrame, n: int = N_MINUTES,
                    max_missing_minutes: int = 7, stride: int | None = None
                    ) -> tuple[np.ndarray, pd.DataFrame]:
    """Build clock-minute windows, leaving unrecorded minutes as NaN."""
    if n < 1 or stride is not None and stride < 1:
        raise ValueError("n and stride must be positive")
    if not 0 <= max_missing_minutes < n:
        raise ValueError("max_missing_minutes must be in [0, n)")
    stride = n if stride is None else stride
    arrays, records = [], []
    ordered = df.sort_values(["site", "recorder", "t"])
    minute = np.timedelta64(1, "m")
    tolerance = np.timedelta64(5, "s")
    for (site, recorder), group in ordered.groupby(["site", "recorder"], sort=False):
        times = pd.to_datetime(group["t"]).to_numpy(dtype="datetime64[ns]")
        levels = group[BANDS].to_numpy(dtype=float)
        if not len(times):
            continue
        candidate = 0
        while candidate < len(times):
            start = times[candidate]
            slots = start + np.arange(n) * minute
            right = np.searchsorted(times, slots, side="left")
            left = np.maximum(right - 1, 0)
            right = np.minimum(right, len(times) - 1)
            choose_right = np.abs(times[right] - slots) < np.abs(times[left] - slots)
            indices = np.where(choose_right, right, left)
            found = np.abs(times[indices] - slots) <= tolerance
            missing = int((~found).sum())
            if missing <= max_missing_minutes:
                window = np.full((n, N_BANDS), np.nan)
                window[found] = levels[indices[found]]
                arrays.append(window)
                records.append((site_id(site), str(site), str(recorder), start, missing))
                next_time = start + stride * minute
            else:
                next_time = start + minute
            candidate = int(np.searchsorted(times, next_time, side="left"))
    X = np.stack(arrays) if arrays else np.empty((0, n, N_BANDS), dtype=float)
    meta = pd.DataFrame(records, columns=["site_id", "site", "recorder", "start",
                                          "n_missing_minutes"])
    return X, meta


def split_sites(meta: pd.DataFrame, holdout_sites, seed: int = 0) -> np.ndarray:
    del seed
    held = {site_id(s) for s in holdout_sites}
    ids = meta["site_id"] if "site_id" in meta else meta["site"].map(site_id)
    return np.where(ids.isin(held), "val", "train")


def split_periods(meta: pd.DataFrame, frac: float, seed: int) -> np.ndarray:
    if not 0 < frac < 1:
        raise ValueError("frac must be between zero and one")
    rng = np.random.default_rng(seed)
    result = np.full(len(meta), "train", dtype="<U5")
    frame = meta.reset_index(drop=True).copy()
    frame["start"] = pd.to_datetime(frame["start"])
    for _, group in frame.groupby(["site", "recorder"], sort=True):
        group = group.sort_values("start")
        starts = group["start"].to_numpy(dtype="datetime64[ns]")
        # Overlapping windows form one indivisible component for splitting.
        latest_end = np.maximum.accumulate(starts + np.timedelta64(N_MINUTES, "m"))
        component = np.r_[0, np.cumsum(starts[1:] >= latest_end[:-1])]
        component_days = pd.Series(starts).groupby(component).first().dt.floor("D")
        days = np.sort(component_days.unique())
        if len(days) < 2:
            continue
        n_val = max(1, min(len(days) - 1, round(len(days) * frac)))
        first = int(rng.integers(0, len(days) - n_val + 1))
        held = days[first:first + n_val]
        held_components = component_days.isin(held).to_numpy()
        result[group.index[held_components[component]]] = "val"
    if len(result) and not np.any(result == "val"):
        raise ValueError("no separable validation period of at least one day")
    return result


class BackgroundSampler:
    def __init__(self, X_db: np.ndarray, meta: pd.DataFrame, seed: int = 0):
        if len(X_db) != len(meta) or not len(meta):
            raise ValueError("windows and metadata must have equal nonzero length")
        self.X_db = np.asarray(X_db)
        self.meta = meta.reset_index(drop=True)
        ids = self.meta["site_id"] if "site_id" in self.meta else self.meta["site"].map(site_id)
        self.by_site = {int(site): np.flatnonzero(ids.to_numpy() == site) for site in sorted(ids.unique())}
        self.sites = np.array(list(self.by_site))
        self.rng = np.random.default_rng(seed)

    def draw(self, rng: np.random.Generator | None = None) -> tuple[np.ndarray, pd.Series]:
        rng = self.rng if rng is None else rng
        site = int(rng.choice(self.sites))
        index = int(rng.choice(self.by_site[site]))
        return self.X_db[index], self.meta.iloc[index]
