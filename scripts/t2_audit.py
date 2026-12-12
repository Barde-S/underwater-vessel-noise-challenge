"""T2 data audit: schema, band coverage, durations, gaps and band energy shares of the SA data.

Test.csv is opened only to check its format (allowed by the competition rules). No Test statistic
is used to design the simulator.

Usage: VESSEL_DATA_ROOT=... uv run python scripts/t2_audit.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

from vessel.grid import N_BANDS, N_MINUTES, db_to_energy, parse_feature_columns

# Same data root as the pipeline scripts; the repo's data/ folder is the fallback for the dev machine.
DATA = Path(os.environ.get("VESSEL_DATA_ROOT", Path(__file__).resolve().parents[1] / "data"))
SA_DIR = DATA / "processed/sa_acoustics/acoustics"
RAW = DATA / "raw"


def test_format() -> list[str]:
    test = pd.read_csv(RAW / "Test.csv", dtype={"ID": str})
    sample = pd.read_csv(RAW / "sample_submission.csv", dtype={"ID": str})
    ordered, bands = parse_feature_columns(list(test.columns))
    print("## Test.csv format")
    print(f"shape {test.shape}; sample {sample.shape}; sample columns {list(sample.columns)}")
    print(f"IDs unique {test['ID'].is_unique}; same ID set as sample {set(test['ID']) == set(sample['ID'])}")
    print(f"column order is minute-then-band: {ordered == [c for c in test.columns if c != 'ID']}")
    print(f"band centres: {list(bands)}")
    print(f"has blank cells: {bool(test[ordered].isna().to_numpy().any())}")
    return [c.split("_TOL_")[1] for c in ordered[:N_BANDS]]


def audit_sa(band_suffixes: list[str]) -> None:
    common = [f"TOL_{s}" for s in band_suffixes]
    print("\n## SA parquet files")
    shares = []
    for path in sorted(SA_DIR.glob("*.parquet")):
        df = pd.read_parquet(path)
        tol_cols = [c for c in df.columns if c.startswith("TOL_")]
        missing_common = [c for c in common if c not in df.columns]
        print(f"\n### {path.stem}: {len(df):,} rows, {len(df.columns)} columns, {len(tol_cols)} TOL columns")
        if path == min(SA_DIR.glob("*.parquet")):
            print("columns:", [c for c in df.columns if not c.startswith("TOL_")])
            print("dtypes:", dict(df.dtypes.astype(str).value_counts()))
        if missing_common:
            print("MISSING common bands:", missing_common)
        levels = df[[c for c in common if c in df.columns]]
        finite = np.isfinite(levels.to_numpy(dtype=float))
        print(f"level range (common bands): {np.nanmin(levels.to_numpy(float)):.1f} to {np.nanmax(levels.to_numpy(float)):.1f} dB")
        for rec, g in df.groupby("recorder"):
            f = np.isfinite(g[common].to_numpy(float)).mean(axis=0)
            dur = g["dur"]
            t = pd.to_datetime(g["t"]).sort_values()
            gaps = (t.diff().dt.total_seconds().dropna() > 90).sum()
            low = [band_suffixes[i] for i in np.where(f < 0.5)[0]]
            print(
                f"  {rec}: {len(g):,} rows; dur==60 {np.mean(dur == 60):.3f}; "
                f"finite per band min {f.min():.3f} max {f.max():.3f}; bands <50% finite {low}; "
                f"gaps >90 s: {gaps:,}"
            )
        # Energy share per band over rows with all 25 bands finite (linear units).
        full = levels.to_numpy(float)[finite.all(axis=1)]
        if len(full):
            e = db_to_energy(full)
            share = (e / e.sum(axis=1, keepdims=True)).mean(axis=0)
            shares.append(pd.Series(share, index=band_suffixes, name=path.stem))
        dup = df.duplicated(subset=["recorder", "t"]).sum()
        print(f"duplicate (recorder, t) rows: {dup:,}; qc_25band_finite share {df['qc_25band_finite'].mean():.3f}")
    table = pd.DataFrame(shares).T
    print("\n## Mean energy share per band (rows with all 25 bands finite), by site")
    print(table.round(3).to_string())
    groups = {"31.6-200 Hz": slice(0, 9), "251-1259 Hz": slice(9, 16), "1585-7943 Hz": slice(16, 25)}
    print("\n## Energy share by band group")
    print(pd.DataFrame({k: table.iloc[v].sum() for k, v in groups.items()}).round(3).to_string())


if __name__ == "__main__":
    assert N_MINUTES * N_BANDS == 375
    audit_sa(test_format())
