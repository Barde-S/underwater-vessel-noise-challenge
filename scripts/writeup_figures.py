"""Figures and numbers for the research write-up (T35). No model runs here; it reads the outputs of
sa_analysis.py, station_holdout.py and coastline.py, and the organisers' stations.csv.

Usage: python scripts/writeup_figures.py --results <folder with sa/, station_holdout.json, coast_sa.npz,
    stations.csv> --out docs/writeup/figures

Every number quoted in the write-up is written to numbers.json, so each claim traces to this script.
Uncertainty: 90% intervals from a bootstrap over recorder-days, because windows from one day are not
independent observations.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from vessel.backgrounds import BAND_CENTRES, site_id

SEED = 0
REPS = 1000
SPIKE_DB = 20.0  # one minute this far above the window median marks a single-minute spike
TOP_Q = 0.98  # "high-share" windows: the top 2% of raw model share within each station
MIN_TOP = 50  # stations with fewer top windows are left out of the pooled spectrum
MID = slice(14, 20)  # 794 Hz to 2.51 kHz
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "figure.dpi": 200})


def block_mean_ci(values: np.ndarray, blocks: np.ndarray, reps: int = REPS, seed: int = SEED) -> tuple:
    """Mean and 90% interval when whole blocks (recorder-days) are resampled."""
    keep = np.isfinite(values)
    values, blocks = values[keep], blocks[keep]
    codes, inverse = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inverse, weights=values, minlength=len(codes))
    counts = np.bincount(inverse, minlength=len(codes))
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(codes), (reps, len(codes)))
    boot = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(values.mean()), float(np.percentile(boot, 5)), float(np.percentile(boot, 95))


def load(results: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    table = pd.read_parquet(results / "sa/sa_windows.parquet")
    table["start"] = pd.to_datetime(table["start"])
    table["day"] = table["start"].dt.floor("D")
    table["block"] = table["site_id"].astype(str) + "|" + table["recorder"] + "|" + table["day"].astype(str)
    # Calibration differs between recorders, so levels are compared only within one recorder.
    for column in ("ship_band_db", "high_band_db", "level_db"):
        table[column.replace("_db", "_anom")] = table[column] - table.groupby("recorder")[column].transform("median")
    stations = pd.read_csv(results / "stations.csv")
    stations["site_id"] = stations["site"].map(site_id)
    return table, stations.set_index("site_id")


def station_table(table: pd.DataFrame, stations: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, group in table.groupby("site_id", sort=True):
        share, s_lo, s_hi = block_mean_ci(group["blend_share_raw"].to_numpy(), group["block"].to_numpy())
        score, c_lo, c_hi = block_mean_ci(group["blend_score"].to_numpy(), group["block"].to_numpy())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rho_excess = spearmanr(group["blend_share_raw"], group["excess_db"], nan_policy="omit").statistic
            rho_ship = spearmanr(group["blend_share_raw"], group["ship_band_anom"], nan_policy="omit").statistic
            rho_high = spearmanr(group["blend_share_raw"], group["high_band_anom"], nan_policy="omit").statistic
            rho_models = spearmanr(group["blend_share_raw"], group["v3_PD_vtuadk_share_raw"]).statistic
        rows.append({
            "site_id": int(sid), "name": stations.loc[sid, "site_name"], "lat": stations.loc[sid, "latitude_candidate"],
            "lon": stations.loc[sid, "longitude_candidate"], "windows": len(group),
            "recorder_days": group["block"].nunique(), "recorders": group["recorder"].nunique(),
            "first": str(group["start"].min().date()), "last": str(group["start"].max().date()),
            "share_raw": share, "share_raw_ci90": [s_lo, s_hi], "share_submitted": float(group["blend_share"].mean()),
            "score": score, "score_ci90": [c_lo, c_hi],
            "share_raw_p90": float(group["blend_share_raw"].quantile(0.9)),
            "share_raw_nonspike": float(group.loc[group["excess_db"] <= SPIKE_DB, "blend_share_raw"].mean()),
            "windows_nonspike": int((group["excess_db"] <= SPIKE_DB).sum()),
            "excess_db_median": float(group["excess_db"].median()),
            "floor_share": float(group["floor_share"].mean()),
            "missing_minutes_mean": float(group["n_missing_minutes"].mean()),
            "spike_rate": float((group["excess_db"] > SPIKE_DB).mean()),
            "rho_share_excess": float(rho_excess), "rho_share_ship_anom": float(rho_ship),
            "rho_share_high_anom": float(rho_high), "rho_blend_vs_v3": float(rho_models),
            "v3_share_raw": float(group["v3_PD_vtuadk_share_raw"].mean()),
        })
    return pd.DataFrame(rows)


MAP_X, MAP_Y = (15.2, 33.6), (-36.7, -27.6)
# Label positions in the sea (lon, lat, horizontal alignment), so clustered stations stay readable.
LABELS = {1: (31.5, -28.2, "right"), 2: (30.3, -29.6, "right"), 4: (28.3, -34.2, "left"), 5: (27.6, -35.1, "left"),
          6: (26.4, -36.1, "left"), 3: (21.9, -36.25, "left"), 7: (21.4, -35.4, "left"), 9: (17.4, -35.7, "left"),
          10: (15.4, -34.5, "left"), 13: (15.4, -32.2, "left")}


def draw_coast(ax, coast: np.ndarray) -> None:
    ax.plot(coast[:, 0], coast[:, 1], color="0.35", lw=0.6)
    ax.set_xlim(*MAP_X)
    ax.set_ylim(*MAP_Y)
    ax.set_aspect(1 / np.cos(np.radians(32.0)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°)")
    km_per_deg = 111.32 * np.cos(np.radians(36.2))
    x0, y0 = 30.5, -36.2
    ax.plot([x0, x0 + 200 / km_per_deg], [y0, y0], color="k", lw=1.5)
    ax.text(x0 + 100 / km_per_deg, y0 + 0.15, "200 km", ha="center", fontsize=6)


def fig_map(st: pd.DataFrame, stations: pd.DataFrame, coast: np.ndarray, out: Path) -> None:
    """Colour: mean raw model share (inferred added-vessel fraction). Label: that share and the
    received-energy control (median event excess, no model), so total sound and inference stay apart."""
    fig, ax = plt.subplots(figsize=(6.3, 2.7), constrained_layout=True)
    draw_coast(ax, coast)
    alt = stations.dropna(subset=["latitude_alternative"])
    ax.scatter(alt["longitude_alternative"], alt["latitude_alternative"], s=16, facecolors="none",
               edgecolors="0.3", lw=0.6, zorder=3)
    def size(n):
        return 10 + 50 * np.log10(n) / np.log10(st["windows"].max())

    sizes = size(st["windows"])
    for n in (300, 3000, 30000):
        ax.scatter([], [], s=size(n), facecolors="none", edgecolors="k", lw=0.4, label=f"{n:,} windows")
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.0), ncol=3, frameon=False, fontsize=6, title="Marker area",
              title_fontsize=6, columnspacing=1.5)
    ax.set_yticks(range(-36, -27, 2), [f"{-v}°S" for v in range(-36, -27, 2)])
    ax.set_ylabel("Latitude")
    points = ax.scatter(st["lon"], st["lat"], c=st["share_raw"], s=sizes, cmap="viridis", edgecolors="k", lw=0.4,
                        zorder=4)
    for _, row in st.iterrows():
        x, y, ha = LABELS[int(row["site_id"])]
        ax.annotate(f"{row['site_id']} {row['name']}", (row["lon"], row["lat"]), (x, y), fontsize=6.5, ha=ha,
                    va="center",
                    arrowprops={"arrowstyle": "-", "lw": 0.3, "color": "0.5"})
    fig.colorbar(points, ax=ax, shrink=0.8, pad=0.01, label="Mean raw model share (dimensionless)")
    fig.savefig(out / "fig_map.png")
    plt.close(fig)


def fig_holdout(holdout: dict, stations: pd.DataFrame, out: Path) -> pd.DataFrame:
    rows = []
    for sid, row in holdout["stations"].items():
        rows.append({"site_id": int(sid), "name": stations.loc[int(sid), "site_name"], **row})
    frame = pd.DataFrame(rows).sort_values("site_id").reset_index(drop=True)
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), constrained_layout=True, sharey=True)
    y = np.arange(len(frame))
    labels = [f"{r.site_id} {r.name}" for r in frame.itertuples()]
    ax = axes[0]
    gain = frame["gain_shrunk_vs_constant"].to_numpy()
    lo = gain - np.array([c[0] for c in frame["gain_ci90"]])
    hi = np.array([c[1] for c in frame["gain_ci90"]]) - gain
    ax.errorbar(gain, y, xerr=[lo, hi], fmt="o", ms=3, color="C0", label="model (shrunk) minus constant")
    ax.scatter(frame["score_raw"] - frame["score_constant"], y, marker="x", s=12, color="C3",
               label="model (raw) minus constant")
    ax.axvline(0, color="k", lw=0.5)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel("Change in 1 - RMSE against the constant")
    ax.set_title("(a) Share accuracy on held-out stations")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    ax = axes[1]
    det = frame["auc_detector"].to_numpy()
    ci = np.array(frame["auc_detector_ci90"].tolist(), dtype=float)
    ax.errorbar(det, y, xerr=[det - ci[:, 0], ci[:, 1] - det], fmt="o", ms=3, color="C0", label="model detector")
    ax.scatter(frame["auc_excess_db"], y, marker="s", s=10, color="C1", label="event excess (dB)")
    ax.scatter(frame["auc_level_db"], y, marker="^", s=10, color="C2", label="received level")
    ax.scatter(frame["auc_floor_share"], y, marker="d", s=10, color="C4", label="floor-excess share")
    ax.axvline(0.5, color="k", lw=0.5)
    ax.set_xlabel("Detection AUC (added passage vs none)")
    ax.set_title("(b) Detection on held-out stations")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False)
    fig.savefig(out / "fig_holdout.png")
    plt.close(fig)
    return frame


def zscore(values: pd.Series) -> pd.Series:
    return (values - values.mean()) / values.std(ddof=0)


def fig_time(table: pd.DataFrame, st: pd.DataFrame, out: Path) -> dict:
    biggest = st.sort_values("windows", ascending=False)["site_id"].head(4).tolist()
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 2.1), constrained_layout=True, sharey=True)
    result = {}
    for ax, sid in zip(axes, biggest, strict=True):
        group = table[table["site_id"] == sid]
        hourly = group.groupby(group["start"].dt.hour)[["blend_share_raw", "ship_band_anom", "high_band_anom"]].mean()
        ax.plot(hourly.index, zscore(hourly["blend_share_raw"]), color="C0", label="model share")
        ax.plot(hourly.index, zscore(hourly["ship_band_anom"]), color="C1", ls="--", label="level < 1 kHz")
        ax.plot(hourly.index, zscore(hourly["high_band_anom"]), color="C2", ls=":", label="level > 1 kHz")
        ax.set_title(f"{sid} {st.set_index('site_id').loc[sid, 'name']}")
        ax.set_xticks([0, 6, 12, 18])
        ax.set_xlabel("Hour (export clock)")
        night, day = hourly.loc[0:5, "blend_share_raw"].mean(), hourly.loc[6:18, "blend_share_raw"].mean()
        result[int(sid)] = {"share_range": float(hourly["blend_share_raw"].max() - hourly["blend_share_raw"].min()),
                            "share_min": float(hourly["blend_share_raw"].min()),
                            "hour_min": int(hourly["blend_share_raw"].idxmin()),
                            "share_max": float(hourly["blend_share_raw"].max()),
                            "hour_max": int(hourly["blend_share_raw"].idxmax()),
                            "mean_00_05": float(night), "mean_06_18": float(day),
                            "hourly_share": hourly["blend_share_raw"].round(5).tolist(),
                            "rho_share_high": float(spearmanr(hourly["blend_share_raw"], hourly["high_band_anom"]).statistic),
                            "rho_share_ship": float(spearmanr(hourly["blend_share_raw"], hourly["ship_band_anom"]).statistic)}
    axes[0].set_ylabel("Hourly mean (z-score)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(out / "fig_diel.png")
    plt.close(fig)
    return result


def window_groups(table: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per station: top 2% by raw model share and bottom half, both without spike windows; and the spike windows."""
    spike = (table["excess_db"] > SPIKE_DB).to_numpy()
    share = table["blend_share_raw"]
    top = (share >= share.groupby(table["site_id"]).transform(lambda s: s.quantile(TOP_Q))).to_numpy() & ~spike
    low = (share <= share.groupby(table["site_id"]).transform("median")).to_numpy() & ~spike
    return top, low, spike


def fig_profile(table: pd.DataFrame, prof: pd.DataFrame, out: Path) -> dict:
    """Relative spectrum and within-window variation of high-share windows against the rest."""
    if not (prof["window_id"].to_numpy() == table["window_id"].to_numpy()).all():
        raise ValueError("profiles and windows are not aligned")
    bands = prof[[f"b{i:02d}" for i in range(len(BAND_CENTRES))]].to_numpy(float)
    medians = pd.DataFrame(bands).groupby(table["recorder"].to_numpy()).transform("median").to_numpy()
    anom = bands - medians  # each band relative to its own recorder's median: no cross-recorder calibration
    ship = prof[[f"s{i:02d}" for i in range(15)]].to_numpy(float)
    # Summed directly from the bands above 1 kHz in sa_analysis.py; never total minus low band (precision).
    high = prof[[f"h{i:02d}" for i in range(15)]].to_numpy(float)
    top, low, spike = window_groups(table)
    sites = table["site_id"].to_numpy()
    pooled = [s for s in sorted(set(sites)) if (top & (sites == s)).sum() >= MIN_TOP]

    def station_mean(mask):  # equal weight per station, so Richards Bay does not dominate
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean([np.nanmean(anom[mask & (sites == s)], axis=0) for s in pooled], axis=0)

    def spread(values, mask):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return float(np.nanmedian(np.nanmax(values[mask], axis=1) - np.nanmin(values[mask], axis=1)))

    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.3), constrained_layout=True)
    ax = axes[0]
    for mask, label, style in ((top, "top 2% share", "C0-"), (low, "bottom 50% share", "C2--"),
                               (spike, "single-minute spike", "C3:")):
        ax.semilogx(BAND_CENTRES, station_mean(mask), style, label=label)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(1000, color="0.6", lw=0.5)
    ax.set_xlabel("Band centre (Hz)")
    ax.set_ylabel("Level minus recorder median (dB)")
    ax.set_title(f"(a) Relative spectrum ({len(pooled)} stations, equal weight)")
    ax.legend(frameon=False)
    ax = axes[1]
    rows = {}
    x = np.arange(len(pooled))
    for i, s in enumerate(pooled):
        here = sites == s
        rows[int(s)] = {"n_top": int((top & here).sum()),
                        "high_range_top": spread(high, top & here), "high_range_low": spread(high, low & here),
                        "ship_range_top": spread(ship, top & here), "ship_range_low": spread(ship, low & here),
                        "mid_anom_top": float(np.nanmean(anom[top & here][:, MID])),
                        "mid_anom_low": float(np.nanmean(anom[low & here][:, MID]))}
    ax.bar(x - 0.2, [rows[s]["high_range_top"] for s in rows], 0.4, color="C0", label="> 1 kHz, top 2%")
    ax.bar(x + 0.2, [rows[s]["high_range_low"] for s in rows], 0.4, color="C2", label="> 1 kHz, bottom 50%")
    ax.scatter(x - 0.2, [rows[s]["ship_range_top"] for s in rows], marker="_", s=60, color="k", zorder=3,
               label="< 1 kHz (marks)")
    ax.scatter(x + 0.2, [rows[s]["ship_range_low"] for s in rows], marker="_", s=60, color="k", zorder=3)
    ax.set_xticks(x, [str(s) for s in rows])
    ax.set_xlabel("Station")
    ax.set_ylabel("Max minus min minute level (dB)")
    ax.set_title("(b) Change of level within the window (median)")
    ax.legend(frameon=False)
    fig.savefig(out / "fig_profile.png")
    plt.close(fig)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        summary = {"pooled_stations": [int(s) for s in pooled], "per_station": rows,
                   "spectrum_top": station_mean(top).tolist(), "spectrum_low": station_mean(low).tolist(),
                   "spectrum_spike": station_mean(spike).tolist(),
                   "spike_rate": float(spike.mean()),
                   "spike_share_mean": float(table.loc[spike, "blend_share_raw"].mean()),
                   "nonspike_share_mean": float(table.loc[~spike, "blend_share_raw"].mean()),
                   "spike_floor_share_mean": float(table.loc[spike, "floor_share"].mean()),
                   "top1_spike_rate": float(spike[(table["blend_share_raw"]
                                                   >= table["blend_share_raw"].quantile(0.99)).to_numpy()].mean()),
                   **spike_clock(table, prof, spike)}
    return summary


def spike_clock(table: pd.DataFrame, prof: pd.DataFrame, spike: np.ndarray) -> dict:
    """Where spikes sit on the clock, and how many last one minute (the 20 dB rule can also catch longer rises)."""
    minutes = prof[[f"m{i:02d}" for i in range(15)]].to_numpy(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        loud = minutes - np.nanmedian(minutes, axis=1, keepdims=True) > SPIKE_DB
        peak = np.nanargmax(np.where(np.isfinite(minutes), minutes, -np.inf), axis=1)
    start_minute = table["start"].dt.minute.to_numpy()
    offset = (60 - start_minute) % 60  # position of clock minute :00 inside the window, if below 15
    rows = np.arange(len(table))
    has_00 = (offset < 15) & np.isfinite(minutes[rows, np.minimum(offset, 14)])
    single = loud.sum(axis=1) == 1
    sites = table["site_id"].to_numpy()
    return {"spike_peak_at_clock_00": float(np.mean((start_minute[spike] + peak[spike]) % 60 == 0)),
            "windows_with_clock_00": float(has_00.mean()),
            "spike_rate_with_clock_00": float(spike[has_00].mean()),
            "spike_rate_without_clock_00": float(spike[~has_00].mean()),
            "spikes_in_windows_with_clock_00": float(spike[has_00].sum() / spike.sum()),
            "spike_single_minute": float(single[spike].mean()),
            "spike_single_minute_by_site": {int(sid): float(single[spike & (sites == sid)].mean())
                                            for sid in sorted(set(sites[spike]))}}


def window_image(ax, x: np.ndarray, title: str) -> None:
    rel = x - np.nanmedian(x, axis=0, keepdims=True)  # each band relative to its own window median
    image = ax.imshow(rel.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-10, vmax=10,
                      extent=(0, x.shape[0], -0.5, len(BAND_CENTRES) - 0.5), interpolation="nearest")
    ticks = [0, 5, 10, 15, 20, 24]
    ax.set_yticks(ticks, [f"{BAND_CENTRES[i]:g}" for i in ticks])
    ax.set_title(title, fontsize=6)
    return image


def fig_cases(results: Path, table: pd.DataFrame, st: pd.DataFrame, out: Path) -> list[dict]:
    cases = pd.read_csv(results / "sa/cases.csv")
    with np.load(results / "sa/cases.npz") as arrays:
        grids = arrays["x"]
    show_sites = st.sort_values("windows", ascending=False)["site_id"].head(4).tolist()
    reasons = ["strongest detection", "loud event, low score"]
    fig, axes = plt.subplots(2, 4, figsize=(6.3, 3.0), constrained_layout=True, sharex=True, sharey=True)
    shown = []
    for col, sid in enumerate(show_sites):
        for row, reason in enumerate(reasons):
            ax = axes[row, col]
            hit = cases[(cases["site_id"] == sid) & (cases["reason"] == reason)]
            if hit.empty:
                ax.axis("off")
                continue
            i = hit.index[0]
            w = table.loc[hit["row"].iloc[0]]
            name = st.set_index("site_id").loc[sid, "name"]
            window_image(ax, grids[i], f"{sid} {name}\nshare {w['blend_share_raw']:.2f}, score {w['blend_score']:.2f}\n"
                                       f"excess {w['excess_db']:.1f} dB")
            shown.append({"site_id": int(sid), "reason": reason, "window_id": w["window_id"],
                          "share_raw": float(w["blend_share_raw"]), "score": float(w["blend_score"]),
                          "excess_db": float(w["excess_db"])})
        axes[1, col].set_xlabel("Minute")
    axes[0, 0].set_ylabel("Strongest detection\nBand (Hz)")
    axes[1, 0].set_ylabel("Loud, low score\nBand (Hz)")
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-10, 10), cmap="RdBu_r"), ax=axes, shrink=0.7,
                 label="Level minus window median (dB)")
    fig.savefig(out / "fig_cases.png")
    plt.close(fig)
    return shown


def fig_day(results: Path, table: pd.DataFrame, st: pd.DataFrame, out: Path) -> list[dict]:
    days = pd.read_csv(results / "sa/days.csv")
    busiest = days[days["reason"] == "highest daily mean score"]
    picks = busiest[busiest["site_id"].isin(st.sort_values("windows", ascending=False)["site_id"].head(2))]
    fig, axes = plt.subplots(2, len(picks), figsize=(6.3, 2.5), constrained_layout=True,
                             gridspec_kw={"height_ratios": [2, 1]}, squeeze=False)
    shown = []
    with np.load(results / "sa/cases.npz") as arrays:
        for col, (i, day) in enumerate(picks.iterrows()):
            x = arrays[f"day{i}_x"]
            rows = arrays[f"day{i}_rows"]
            w = table.loc[rows].reset_index(drop=True)
            minutes = ((w["start"] - pd.Timestamp(day["day"])).dt.total_seconds() / 60).to_numpy()
            strip = np.full((1440, len(BAND_CENTRES)), np.nan)
            for m0, grid in zip(minutes.astype(int), x, strict=True):
                strip[m0:m0 + 15] = grid[: max(0, min(15, 1440 - m0))]
            rel = strip - np.nanmedian(strip, axis=0, keepdims=True)
            ax = axes[0, col]
            ax.imshow(rel.T, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-10, vmax=10,
                      extent=(0, 24, -0.5, len(BAND_CENTRES) - 0.5), interpolation="nearest")
            ticks = [0, 5, 10, 15, 20, 24]
            ax.set_yticks(ticks, [f"{BAND_CENTRES[t]:g}" for t in ticks])
            ax.set_ylabel("Band (Hz)")
            ax.set_title(f"{day['site_id']} {st.set_index('site_id').loc[day['site_id'], 'name']}, "
                         f"{str(day['day'])[:10]}")
            ax = axes[1, col]
            hours = (minutes + 7.5) / 60
            ax.step(hours, w["blend_share_raw"], where="mid", color="C0", label="model share (raw)")
            ax.step(hours, w["blend_score"], where="mid", color="C3", lw=0.7, label="detector score")
            ax.set_xlim(0, 24)
            ax.set_ylim(0, 1)
            ax.set_xlabel("Hour (export clock)")
            shown.append({"site_id": int(day["site_id"]), "recorder": day["recorder"], "day": str(day["day"])[:10],
                          "windows": int(day["windows"]), "mean_score": float(day["mean_score"])})
    handles, labels = axes[1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)
    fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(-10, 10), cmap="RdBu_r"), ax=axes[0, :], shrink=0.9,
                 label="dB re day median")
    fig.savefig(out / "fig_day.png")
    plt.close(fig)
    return shown


def validation_numbers(results: Path) -> dict:
    """Section 4 numbers from the validation v2 report of the final GBM and the blend selection (optional inputs)."""
    found = {}
    logo = results / "validation/logo2_v5_P_E.json"
    if logo.exists():
        groups = json.loads(logo.read_text())["groups"]
        found["gbm_v5_PE"] = {
            "all_folds": {k: groups["all"][k] for k in ("score", "constant_score", "detector_auc")},
            "raw_below_constant_every_fold": all(g["score"] < g["constant_score"] for g in groups.values()),
            "detector_auc_range": [min(g["detector_auc"] for g in groups.values()),
                                   max(g["detector_auc"] for g in groups.values())]}
    blend = results / "validation/blend_cnn_gbm_v5_PE.json"
    if blend.exists():
        folds = json.loads(blend.read_text())["selection"]["folds"]
        vtuad = [f for f, row in folds.items() if row["used_for_choice"]]
        found["blend"] = {"vtuad_folds": vtuad,
                          "worst_vtuad_fold": min(folds[f]["score"] for f in vtuad),
                          "constant": folds[vtuad[0]]["constant"],
                          "beats_constant_every_vtuad_fold": all(folds[f]["score"] > folds[f]["constant"] for f in vtuad),
                          "all": folds.get("all", {}).get("score")}
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    table, stations = load(args.results)
    st = station_table(table, stations)
    coast = np.load(args.results / "coast_sa.npz")["lonlat"]
    fig_map(st, stations, coast, args.out)
    holdout_file = args.results / "station_holdout.json"
    holdout = json.loads(holdout_file.read_text()) if holdout_file.exists() else {"stations": {}}
    ho = fig_holdout(holdout, stations, args.out) if holdout["stations"] else pd.DataFrame()
    diel = fig_time(table, st, args.out)
    profile = fig_profile(table, pd.read_parquet(args.results / "profiles.parquet"), args.out)
    cases = fig_cases(args.results, table, st, args.out)
    days = fig_day(args.results, table, st, args.out)
    counts = json.loads((args.results / "sa/counts.json").read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        overall = {
            "windows": len(table), "recorder_days": int(table["block"].nunique()),
            "stations": int(table["site_id"].nunique()), "recorders": int(table["recorder"].nunique()),
            "rows": int(sum(c["rows"] for c in counts.values())),
            "rows_dropped": int(sum(c["rows_dropped"]["total"] for c in counts.values())),
            "share_raw_mean": float(table["blend_share_raw"].mean()),
            "share_submitted_mean": float(table["blend_share"].mean()),
            "score_mean": float(table["blend_score"].mean()),
            "rho_share_excess": float(spearmanr(table["blend_share_raw"], table["excess_db"], nan_policy="omit").statistic),
            "rho_share_floor": float(spearmanr(table["blend_share_raw"], table["floor_share"]).statistic),
            "rho_blend_vs_v3": float(spearmanr(table["blend_share_raw"], table["v3_PD_vtuadk_share_raw"]).statistic),
            "rho_cnn_vs_gbm": float(spearmanr(table["cnn_v5_PE_share_raw"], table["v5_E_vtuadk_share_raw"]).statistic),
            "share_raw_median": float(table["blend_share_raw"].median()),
            "share_raw_complete_windows": float(table.loc[table["n_missing_minutes"] == 0, "blend_share_raw"].mean()),
            "share_raw_partial_windows": float(table.loc[table["n_missing_minutes"] > 0, "blend_share_raw"].mean()),
            "partial_window_rate": float((table["n_missing_minutes"] > 0).mean()),
        }
    # Recorder control: one station with several recorders, and one recorder at several stations.
    deployments = []
    for (sid, recorder), group in table.groupby(["site_id", "recorder"], sort=True):
        share, lo, hi = block_mean_ci(group["blend_share_raw"].to_numpy(), group["block"].to_numpy())
        deployments.append({"site_id": int(sid), "recorder": recorder, "windows": len(group),
                            "recorder_days": int(group["block"].nunique()),
                            "first": str(group["start"].min().date()), "last": str(group["start"].max().date()),
                            "share_raw": share, "share_raw_ci90": [lo, hi],
                            "spike_rate": float((group["excess_db"] > SPIKE_DB).mean())})
    numbers = {"overall": overall, "stations": st.to_dict(orient="records"), "deployments": deployments,
               "validation": validation_numbers(args.results),
               "importance": {f.stem: json.loads(f.read_text()) for f in sorted(args.results.glob("importance_*.json"))},
               "holdout": {"settings": {k: (Path(v).parent.name if k == "k_source" else v)
                                        for k, v in holdout.items() if k != "stations"},
                           "stations": ho.to_dict(orient="records")},
               "diel": diel, "profile": profile, "cases": cases, "days": days, "counts": counts}
    (args.out / "numbers.json").write_text(json.dumps(numbers, indent=2, default=str))
    print(json.dumps(overall, indent=2))
    print(st[["site_id", "name", "windows", "recorder_days", "share_raw", "score", "rho_share_excess"]].to_string())


if __name__ == "__main__":
    main()
