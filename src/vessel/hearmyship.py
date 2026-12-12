"""HearMyShip third-octave source spectra as an evaluation-only passage bank (T25, D27 item 5).

HearMyShip (Science Data Bank, doi:10.57760/sciencedb.13099, licence CC0 1.0) publishes third-octave
source levels (dB re 1 uPa at 1 m, at the closest point of approach) of small vessels recorded in the
Sibenik canal, Croatia. Each passage gives one spectrum. Its first 25 nominal bands (31.5 Hz to 8 kHz)
are the model's 25 bands: `BAND_CENTRES` holds the exact base-10 centres of the same bands.

The spreadsheets have two layouts. The three ferry files hold one row per band and one column per
passage. Every other file holds one row per passage: metadata columns, then the band levels.

No model trains on these spectra and they set no k, weight, prior or range. They only measure how a
model scores when the added spectrum comes from a recorder it has never seen.
"""

from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from vessel.backgrounds import BAND_CENTRES
from vessel.grid import N_BANDS
from vessel.passages import Passage, PassageBank

SOURCE = "hearmyship"
NOMINAL_HZ = (31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800,
              1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000)
LEVEL_COLUMNS = tuple(f"b{i:02d}" for i in range(N_BANDS))
TABLE_COLUMNS = ("category", "group", "file", "entry", *LEVEL_COLUMNS)
# Plausible source levels in one third-octave band. A value outside means a parse error, not a vessel.
LEVEL_RANGE_DB = (60.0, 230.0)
CATEGORIES = (("ferry", "ferry"), ("tour boat", "tour_boat"), ("yacht", "yacht"),
              ("motorboat", "motorboat"), ("sailboat", "sailboat"))

assert len(NOMINAL_HZ) == N_BANDS
# Nominal labels are within 2% of the exact centres (IEC 61260 rounding).
assert all(abs(math.log10(n / c)) < 0.01 for n, c in zip(NOMINAL_HZ, BAND_CENTRES, strict=True))


def nfc(text: str) -> str:
    """macOS file names can arrive decomposed (NFD); compare and store them composed."""
    return unicodedata.normalize("NFC", str(text))


def category_for(file_name: str) -> str:
    name = nfc(Path(file_name).name).lower()
    for key, category in CATEGORIES:
        if key in name:
            return category
    raise ValueError(f"no HearMyShip category for {file_name!r}")


def _is_number(value) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _level(value, file_name: str, entry: str, band: float) -> float:
    if not _is_number(value):
        raise ValueError(f"{file_name}, {entry}: band {band:g} Hz is not a number ({value!r})")
    low, high = LEVEL_RANGE_DB
    if not low <= float(value) <= high:
        raise ValueError(f"{file_name}, {entry}: band {band:g} Hz level {value} dB is outside {LEVEL_RANGE_DB}")
    return float(value)


def _band_positions(header: tuple, file_name: str) -> list[int]:
    numeric = {float(v): i for i, v in enumerate(header) if _is_number(v)}
    missing = [f for f in NOMINAL_HZ if float(f) not in numeric]
    if missing:
        raise ValueError(f"{file_name}: band columns missing for {missing} Hz")
    return [numeric[float(f)] for f in NOMINAL_HZ]


def sheet_records(rows, file_name: str) -> list[dict]:
    """Turn one sheet's rows (tuples of cell values) into one record per passage."""
    rows = [tuple(r) for r in rows if r is not None and any(c not in (None, "") for c in r)]
    if len(rows) < 2:
        raise ValueError(f"{file_name}: no passages")
    stem = nfc(Path(file_name).stem)
    category = category_for(file_name)
    header = rows[0]
    records = []
    if str(header[0]).strip().lower() == "band":
        # One row per band, one column per passage. The vessel is named after the last "_".
        by_band = {}
        for row in rows[1:]:
            if not _is_number(row[0]):
                raise ValueError(f"{file_name}: band label {row[0]!r} is not a number")
            by_band[float(row[0])] = row
        missing = [f for f in NOMINAL_HZ if float(f) not in by_band]
        if missing:
            raise ValueError(f"{file_name}: band rows missing for {missing} Hz")
        vessel = stem.rsplit("_", 1)[-1].strip()
        for col in range(1, len(header)):
            if header[col] in (None, ""):
                continue
            entry = nfc(str(header[col]).strip())
            levels = [_level(by_band[float(f)][col] if col < len(by_band[float(f)]) else None,
                             file_name, entry, f) for f in NOMINAL_HZ]
            records.append({"category": category, "group": f"{category}:{vessel}", "file": stem,
                            "entry": entry, **dict(zip(LEVEL_COLUMNS, levels, strict=True))})
    else:
        positions = _band_positions(header, file_name)
        names = [str(v).strip() if v is not None else "" for v in header]
        hull_col = names.index("Hull Name") if "Hull Name" in names else None
        for number, row in enumerate(rows[1:], start=1):
            entry = f"row{number}"
            hull = ""
            if hull_col is not None and hull_col < len(row) and row[hull_col] not in (None, ""):
                hull = nfc(str(row[hull_col]).strip())
            # Without a hull name the vessel is unknown, so each row is its own group.
            group = f"{category}:{hull}" if hull else f"{category}:{stem}:{entry}"
            levels = [_level(row[p] if p < len(row) else None, file_name, entry, f)
                      for p, f in zip(positions, NOMINAL_HZ, strict=True)]
            records.append({"category": category, "group": group, "file": stem, "entry": entry,
                            **dict(zip(LEVEL_COLUMNS, levels, strict=True))})
    return records


def check_table(table: pd.DataFrame) -> pd.DataFrame:
    if tuple(table.columns) != TABLE_COLUMNS:
        raise ValueError(f"HearMyShip table columns must be {TABLE_COLUMNS}, got {tuple(table.columns)}")
    if table.empty:
        raise ValueError("HearMyShip table is empty")
    if table.duplicated(["file", "entry"]).any():
        raise ValueError("HearMyShip table has duplicate (file, entry) rows")
    if not set(table["category"]) <= {c for _, c in CATEGORIES}:
        raise ValueError(f"unknown HearMyShip categories: {sorted(set(table['category']))}")
    levels = table[list(LEVEL_COLUMNS)].to_numpy(dtype=float)
    low, high = LEVEL_RANGE_DB
    if not np.isfinite(levels).all() or levels.min() < low or levels.max() > high:
        raise ValueError(f"HearMyShip levels must be finite and within {LEVEL_RANGE_DB} dB")
    return table


def load_bank(path: Path) -> PassageBank:
    """One-step passages (linear energy) from the derived table; source "hearmyship"."""
    table = check_table(pd.read_csv(path, dtype={"category": str, "group": str, "file": str, "entry": str}))
    levels = table[list(LEVEL_COLUMNS)].to_numpy(dtype=float)
    return PassageBank([Passage(np.power(10.0, row / 10.0)[None, :], SOURCE, group)
                        for row, group in zip(levels, table["group"], strict=True)])


def category_of(group: str) -> str:
    """The category prefix of a HearMyShip group name ("" for other sources' groups)."""
    head = str(group).split(":", 1)[0]
    return head if head in {c for _, c in CATEGORIES} else ""
