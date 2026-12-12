"""Apply the stored models to the real, unlabelled South African recordings (write-up evidence, T35).

Test.csv is not read. Windows are built exactly as the training backgrounds are (clean, then
non-overlapping 15-minute clock windows with at most 7 missing minutes). Each step is a separate
job, because LightGBM and PyTorch must not share one process (T31):

    windows --out out/sa                                 windows, acoustic baselines, counts
    predict --out out/sa --model @models/<name>          one model's raw share and score per window
    combine --out out/sa --blend @models/<blend> --model @models/<single>   final table and case grids
    profiles --out out/profiles                          per-window band spectrum and minute levels

The window array (X.npy) is an intermediate file; combine deletes it so the notebook output stays small.
profiles rebuilds the same windows (same code, same data) and keys its rows by window_id.
"""

from __future__ import annotations

import argparse
import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from predict import model_outputs

from vessel.backgrounds import BAND_CENTRES, clean, load_site, windows_slotted
from vessel.baselines import floor_excess_share
from vessel.grid import db_to_energy
from vessel.shrink import apply

SHIP_BANDS = sum(f <= 1000.0 for f in BAND_CENTRES)  # 31.6 Hz to 1 kHz: where ship noise dominates
SEED = 0
MIN_DAY_WINDOWS = 80  # a strip day needs at least 80 of 96 windows (20 hours)


def minute_energy(x_db: np.ndarray) -> np.ndarray:
    """Linear energy summed over bands for each minute; NaN where a minute has no observed band."""
    energy = db_to_energy(x_db)
    observed = np.isfinite(energy).any(axis=2)
    return np.where(observed, np.nansum(energy, axis=2), np.nan)


def acoustic_baselines(x_db: np.ndarray) -> pd.DataFrame:
    """No-training controls per window. Levels are in the source-export dB convention (not calibrated)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # an all-missing band group gives NaN
        total = minute_energy(x_db)
        ship = minute_energy(x_db[:, :, :SHIP_BANDS])
        high = minute_energy(x_db[:, :, SHIP_BANDS:])
        minute_db = 10 * np.log10(total)
        return pd.DataFrame({
            "level_db": 10 * np.log10(np.nanmean(total, axis=1)),
            "ship_band_db": 10 * np.log10(np.nanmean(ship, axis=1)),
            "high_band_db": 10 * np.log10(np.nanmean(high, axis=1)),
            # Received-energy event baseline: how far the loudest minute rises above the window median.
            "excess_db": np.nanmax(minute_db, axis=1) - np.nanmedian(minute_db, axis=1),
            "floor_share": floor_excess_share(x_db),
        })


def window_profiles(x_db: np.ndarray) -> pd.DataFrame:
    """Per window: each band's energy-mean level over the observed minutes (b00 to b24), and the broadband
    (m00 to m14), below-1-kHz (s00 to s14) and above-1-kHz (h00 to h14) level of each minute. The two band
    groups are summed separately, never subtracted, so a weak group keeps full precision. dB, export convention."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-missing bands or minutes give NaN
        bands = 10 * np.log10(np.nanmean(db_to_energy(x_db), axis=1))
        minutes = 10 * np.log10(minute_energy(x_db))
        ship = 10 * np.log10(minute_energy(x_db[:, :, :SHIP_BANDS]))
        high = 10 * np.log10(minute_energy(x_db[:, :, SHIP_BANDS:]))
    columns = {f"b{i:02d}": bands[:, i] for i in range(bands.shape[1])}
    columns.update({f"m{i:02d}": minutes[:, i] for i in range(minutes.shape[1])})
    columns.update({f"s{i:02d}": ship[:, i] for i in range(ship.shape[1])})
    columns.update({f"h{i:02d}": high[:, i] for i in range(high.shape[1])})
    return pd.DataFrame(columns).astype(np.float32)


def window_ids(meta: pd.DataFrame) -> pd.Series:
    start = pd.to_datetime(meta["start"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    return meta["site_id"].map("{:02d}".format) + "|" + meta["recorder"] + "|" + start


def build_windows(paths: list[Path]) -> tuple[np.ndarray, pd.DataFrame, dict]:
    xs, metas, counts = [], [], {}
    for path in paths:
        raw = load_site(path)
        frame, dropped = clean(raw)
        x, meta = windows_slotted(frame)
        counts[path.stem] = {"rows": len(raw), "rows_dropped": dropped, "windows": len(meta),
                             "recorders": sorted(map(str, raw["recorder"].unique()))}
        if len(meta):
            xs.append(x.astype(np.float32))
            metas.append(meta)
    if not xs:
        raise ValueError("no SA windows found")
    meta = pd.concat(metas, ignore_index=True)
    meta.insert(0, "window_id", window_ids(meta))
    return np.concatenate(xs), meta, counts


def windows(args) -> None:
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    paths = sorted((root / "processed/sa_acoustics/acoustics").glob("*.parquet"))
    x, meta, counts = build_windows(paths)
    table = pd.concat([meta, acoustic_baselines(x.astype(float))], axis=1)
    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / "X.npy", x)
    table.to_parquet(args.out / "windows.parquet", index=False)
    (args.out / "counts.json").write_text(json.dumps(counts, indent=2, default=int))
    print(f"{len(table)} windows from {len(paths)} stations; X {x.shape}")


def profiles(args) -> None:
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    x, meta, _ = build_windows(sorted((root / "processed/sa_acoustics/acoustics").glob("*.parquet")))
    table = pd.concat([meta[["window_id"]], window_profiles(x.astype(float))], axis=1)
    args.out.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out / "profiles.parquet", index=False)
    print(f"{len(table)} window profiles")


def predict(args) -> None:
    x = np.load(args.out / "X.npy").astype(float)
    share, score = model_outputs(args.model, x)
    name = args.model.name
    pd.DataFrame({"share_raw": share, "score": score}).to_parquet(args.out / f"pred_{name}.parquet", index=False)
    print(f"{name}: {len(share)} windows; raw share mean {share.mean():.4f}; score mean {np.mean(score):.4f}")


def add_predictions(table: pd.DataFrame, out: Path, blend_dir: Path, single: list[Path]) -> pd.DataFrame:
    """Blend columns follow scripts/blend.py predict (clip members, mix, shrink once); singles follow predict.py."""
    blend = json.loads((blend_dir / "blend.json").read_text())
    root = blend_dir.parent
    mixed = np.zeros(len(table))
    score = np.zeros(len(table))
    centres = []
    for member in blend["members"]:
        pred = pd.read_parquet(out / f"pred_{member['name']}.parquet")
        if len(pred) != len(table):
            raise ValueError(f"{member['name']} predictions do not match the windows")
        table[f"{member['name']}_share_raw"] = pred["share_raw"].to_numpy()
        mixed += member["weight"] * pred["share_raw"].to_numpy()
        score += member["weight"] * np.clip(pred["score"].to_numpy(), 0, 1)  # as blend.py: clip each member
        centres.append(json.loads((root / member["name"] / "shrink.json").read_text())["centre"])
    if max(centres) - min(centres) > 1e-6:
        raise ValueError(f"blend members have different centres: {centres}")
    table["blend_share_raw"] = mixed
    table["blend_share"] = apply(mixed, centres[0], blend["k"])
    table["blend_score"] = np.clip(score, 0, 1)
    for model in single:
        pred = pd.read_parquet(out / f"pred_{model.name}.parquet")
        rule = json.loads((model / "shrink.json").read_text())
        table[f"{model.name}_share_raw"] = pred["share_raw"].to_numpy()
        table[f"{model.name}_share"] = apply(pred["share_raw"].to_numpy(), rule["centre"], rule["k"])
        table[f"{model.name}_score"] = np.clip(pred["score"].to_numpy(), 0, 1)
    return table


def select_cases(table: pd.DataFrame, per_site_random: int = 2, seed: int = SEED) -> pd.DataFrame:
    """Case-study windows chosen by fixed rules, declared before any result was seen:
    per station, the strongest detection, the loudest event the model does not flag, the window with the
    most missing minutes, and random windows. Ties go to the earliest window."""
    rng = np.random.default_rng(seed)
    rows = []
    ordered = table.sort_values(["site_id", "start"], kind="stable")
    for site, group in ordered.groupby("site_id", sort=True):
        top = group["blend_score"].idxmax()
        rows.append((top, "strongest detection"))
        quiet = group[group["blend_score"] <= group["blend_score"].median()]
        if len(quiet) and quiet["excess_db"].notna().any():
            rows.append((quiet["excess_db"].idxmax(), "loud event, low score"))
        if group["n_missing_minutes"].max() > 0:
            rows.append((group["n_missing_minutes"].idxmax(), "most missing minutes"))
        picks = rng.choice(group.index.to_numpy(), size=min(per_site_random, len(group)), replace=False)
        rows.extend((int(i), "random") for i in sorted(picks))
    cases = table.loc[[i for i, _ in rows], ["window_id", "site_id", "recorder", "start"]].copy()
    cases["reason"] = [reason for _, reason in rows]
    cases["row"] = [i for i, _ in rows]
    return cases.reset_index(drop=True)


def select_days(table: pd.DataFrame) -> pd.DataFrame:
    """Per station, among recorder-days with at least MIN_DAY_WINDOWS windows: the day with the highest
    mean blend score and the day closest to the station median of daily means."""
    frame = table.assign(day=pd.to_datetime(table["start"]).dt.floor("D"))
    daily = (frame.groupby(["site_id", "recorder", "day"])
             .agg(windows=("blend_score", "size"), mean_score=("blend_score", "mean")).reset_index())
    daily = daily[daily["windows"] >= MIN_DAY_WINDOWS]
    rows = []
    for site, group in daily.groupby("site_id", sort=True):
        group = group.sort_values("day", kind="stable")
        busiest = group.loc[group["mean_score"].idxmax()]
        typical = group.loc[(group["mean_score"] - group["mean_score"].median()).abs().idxmin()]
        rows.append({**busiest.to_dict(), "reason": "highest daily mean score"})
        if typical["day"] != busiest["day"] or typical["recorder"] != busiest["recorder"]:
            rows.append({**typical.to_dict(), "reason": "median daily mean score"})
    return pd.DataFrame(rows)


def combine(args) -> None:
    table = pd.read_parquet(args.out / "windows.parquet")
    table = add_predictions(table, args.out, args.blend, args.model or [])
    x = np.load(args.out / "X.npy", mmap_mode="r")
    cases = select_cases(table)
    days = select_days(table)
    day_index = pd.to_datetime(table["start"]).dt.floor("D")
    strips = {}
    for i, day in days.iterrows():
        keep = ((table["site_id"] == day["site_id"]) & (table["recorder"] == day["recorder"])
                & (day_index == day["day"])).to_numpy()
        rows = np.flatnonzero(keep)
        strips[f"day{i}_x"] = np.asarray(x[rows])
        strips[f"day{i}_rows"] = rows
    np.savez_compressed(args.out / "cases.npz", x=np.asarray(x[cases["row"].to_numpy()]), **strips)
    cases.to_csv(args.out / "cases.csv", index=False)
    days.to_csv(args.out / "days.csv", index=False)
    table.to_parquet(args.out / "sa_windows.parquet", index=False)
    for name in ["X.npy", *[f.name for f in args.out.glob("pred_*.parquet")], "windows.parquet"]:
        (args.out / name).unlink()
    summary = table.groupby("site_id").agg(windows=("window_id", "size"), blend_share=("blend_share", "mean"),
                                          blend_score=("blend_score", "mean"), level_db=("level_db", "median"))
    print(summary.to_string())


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("windows", "predict", "combine", "profiles"):
        p = sub.add_parser(name)
        p.add_argument("--out", type=Path, required=True)
        if name == "predict":
            p.add_argument("--model", type=Path, required=True)
        if name == "combine":
            p.add_argument("--blend", type=Path, required=True)
            p.add_argument("--model", type=Path, action="append")
    args = parser.parse_args()
    {"windows": windows, "predict": predict, "combine": combine, "profiles": profiles}[args.command](args)


if __name__ == "__main__":
    main()
