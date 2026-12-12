"""Held-out station test on real SA backgrounds with injected VTUAD passages (write-up evidence, T35).

Stations that share a recorder are held out together, so a recorder's own signature cannot leak
from training into validation. For each group: train the GBM (share and detector) on mixtures built
from the other stations' backgrounds and the training VTUAD hulls; then, for each held-out station,
score mixtures built from that station's backgrounds and the held-out hulls (VTUAD generators only,
because the organisers built Test from VTUAD passages). The shrink k is fixed in advance from the
final GBM's shrink.json; the centre is the fold's own training mean, as in validation. Test is not read.

Usage: VESSEL_DATA_ROOT=... python scripts/station_holdout.py --shrink-from @models/v5_E_vtuadk \
    --out out/station_holdout.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from logo_validation import (
    PARAMS,
    ROUNDS,
    SIMULATOR_MODES,
    load_backgrounds,
    simulator_options,
    training_generators,
)
from sa_analysis import acoustic_baselines
from sklearn.metrics import roc_auc_score

from vessel.backgrounds import BackgroundSampler
from vessel.features import window_features
from vessel.passages import split_groups
from vessel.shrink import apply
from vessel.simulate import TARGET_PRIORS, TargetPrior, generate
from vessel.submission import leaderboard_score
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds

VTUAD_GENERATORS = ("vtuad+place", "vtuad+minute_summary", "vtuad+spectrum_envelope",
                    "vtuad+tile_full", "vtuad+two_spectrum")


def recorder_groups(meta: pd.DataFrame) -> list[list[int]]:
    """Connected components of stations linked by a shared recorder, each sorted, in site order."""
    parent = {int(s): int(s) for s in meta["site_id"].unique()}

    def find(s: int) -> int:
        while parent[s] != s:
            parent[s] = parent[parent[s]]
            s = parent[s]
        return s

    for _, sites in meta.groupby("recorder")["site_id"]:
        first, *rest = sorted({int(s) for s in sites})
        for other in rest:
            parent[find(other)] = find(first)
    groups: dict[int, list[int]] = {}
    for site in sorted(parent):
        groups.setdefault(find(site), []).append(site)
    return sorted(groups.values())


def auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    keep = np.isfinite(scores)
    labels, scores = labels[keep], scores[keep]
    return float(roc_auc_score(labels, scores)) if len(np.unique(labels)) == 2 else None


def cluster_bootstrap(clusters: np.ndarray, stat, reps: int, seed: int) -> list[float]:
    """5th and 95th percentiles of stat(index) when whole background windows are resampled,
    because one background window can carry several injected examples (repeated observations)."""
    rng = np.random.default_rng(seed)
    labels, codes = np.unique(clusters, return_inverse=True)
    members = [np.flatnonzero(codes == c) for c in range(len(labels))]
    values = []
    for _ in range(reps):
        pick = rng.integers(0, len(members), len(members))
        value = stat(np.concatenate([members[c] for c in pick]))
        if value is not None and np.isfinite(value):
            values.append(value)
    return [float(np.percentile(values, 5)), float(np.percentile(values, 95))] if values else [None, None]


def station_metrics(y, raw, shrunk, centre, detector, base: pd.DataFrame, clusters, reps, seed) -> dict:
    positive = y > 0
    constant = np.full(len(y), centre)
    gain = lambda i: leaderboard_score(y[i], shrunk[i]) - leaderboard_score(y[i], constant[i])
    return {
        "n": len(y), "positive_rate": float(positive.mean()), "background_windows_used": len(np.unique(clusters)),
        "score_raw": leaderboard_score(y, raw), "score_shrunk": leaderboard_score(y, shrunk),
        "score_constant": leaderboard_score(y, constant),
        "score_floor_baseline": leaderboard_score(y, np.clip(base["floor_share"].to_numpy(), 0, 1)),
        "gain_shrunk_vs_constant": leaderboard_score(y, shrunk) - leaderboard_score(y, constant),
        "gain_ci90": cluster_bootstrap(clusters, gain, reps, seed),
        "auc_detector": auc(positive, detector),
        "auc_detector_ci90": cluster_bootstrap(clusters, lambda i: auc(positive[i], detector[i]), reps, seed),
        "auc_excess_db": auc(positive, base["excess_db"].to_numpy()),
        "auc_level_db": auc(positive, base["level_db"].to_numpy()),
        "auc_floor_share": auc(positive, base["floor_share"].to_numpy()),
        "raw_share_on_zero": float(raw[~positive].mean()) if (~positive).any() else None,
    }


def main() -> None:
    import lightgbm as lgb  # imported here, as in logo_validation.py (T31)

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shrink-from", type=Path, required=True, help="model folder whose shrink.json gives k")
    parser.add_argument("--simulator", choices=SIMULATOR_MODES, default="v5")
    parser.add_argument("--prior", choices=TARGET_PRIORS, default="P_E")
    parser.add_argument("--n-train", type=int, default=8000, help="per training generator")
    parser.add_argument("--n-val", type=int, default=3000, help="per held-out station")
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    started = time.perf_counter()
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    k = float(json.loads((args.shrink_from / "shrink.json").read_text())["k"])
    x_bg, meta = load_backgrounds(root)
    vt_dir = root / "processed/vtuad"
    vessel = load_vtuad(vt_dir, vt_dir / "metadata.csv")
    ambient = load_vtuad_backgrounds(vt_dir, vt_dir / "metadata.csv")
    # Same seeded hull and ambient-clip split as logo_validation.py.
    hulls = sorted({p.group for p in vessel.passages})
    held = set(np.random.default_rng(args.seed).choice(hulls, size=max(1, len(hulls) // 5), replace=False))
    v_train, v_val = split_groups(vessel, held)
    ambient_groups = sorted({p.group for p in ambient.passages})
    ambient_held = set(np.random.default_rng(args.seed + 1).choice(
        ambient_groups, size=max(1, len(ambient_groups) // 5), replace=False))
    a_train, a_val = split_groups(ambient, ambient_held)
    banks = {"train": {"vtuad": v_train, "vtuad_ambient": a_train}, "val": {"vtuad": v_val, "vtuad_ambient": a_val}}
    options = simulator_options(args.simulator)
    prior = TargetPrior.named(args.prior)
    names = training_generators(args.simulator)
    groups = recorder_groups(meta)
    sites = meta["site_id"].to_numpy()
    report = {"simulator": args.simulator, "prior": args.prior, "prior_config": asdict(prior), "k": k,
              "k_source": str(args.shrink_from / "shrink.json"), "n_train_per_generator": args.n_train,
              "n_val_per_station": args.n_val, "seed": args.seed, "training_generators": list(names),
              "validation_generators": list(VTUAD_GENERATORS), "groups": groups,
              "windows_per_station": {int(s): int(n) for s, n in zip(*np.unique(sites, return_counts=True), strict=True)},
              "rounds": ROUNDS, "stations": {}}
    arrays = {}
    for g, group in enumerate(groups):
        train = ~np.isin(sites, group)
        bg_train = BackgroundSampler(x_bg[train], meta.loc[train].reset_index(drop=True), args.seed)
        feats, ys = [], []
        for i, name in enumerate(names):
            sim = generate(args.n_train, bg_train, banks["train"]["vtuad"], prior, seed=args.seed + g * 1009 + i * 101,
                           generator_weights={name: 1.0}, source_banks=banks["train"], **options)
            feats.append(window_features(sim["X_db"]))
            ys.append(sim["y"])
        f_train, y_train = pd.concat(feats, ignore_index=True), np.concatenate(ys)
        model = lgb.train(PARAMS, lgb.Dataset(f_train, label=y_train), ROUNDS)
        detector = lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(f_train, label=(y_train > 0).astype(int)),
                             ROUNDS)
        centre = float(y_train.mean())
        for site in group:
            held_rows = sites == site
            bg_val = BackgroundSampler(x_bg[held_rows], meta.loc[held_rows].reset_index(drop=True), args.seed)
            sim = generate(args.n_val, bg_val, banks["val"]["vtuad"], prior, seed=args.seed + 10000 + site,
                           generator_weights={name: 1.0 for name in VTUAD_GENERATORS}, source_banks=banks["val"],
                           **options)
            f_val = window_features(sim["X_db"])[list(f_train.columns)]
            raw = np.clip(model.predict(f_val), 0, 1)
            shrunk = apply(raw, centre, k)
            d_pred = detector.predict(f_val)
            base = acoustic_baselines(sim["X_db"])
            clusters = np.char.add(sim["metadata"]["recorder"].astype(str), sim["metadata"]["start"].astype(str))
            row = station_metrics(sim["y"], raw, shrunk, centre, d_pred, base, clusters, args.bootstrap, args.seed)
            report["stations"][str(site)] = {"group": group, "centre": centre, **row}
            arrays.update({f"s{site}__y": sim["y"], f"s{site}__raw": raw, f"s{site}__shrunk": shrunk,
                           f"s{site}__detector": d_pred, f"s{site}__excess_db": base["excess_db"].to_numpy(),
                           f"s{site}__floor_share": base["floor_share"].to_numpy()})
            print(f"station {site} (group {group}): shrunk {row['score_shrunk']:.4f} vs constant "
                  f"{row['score_constant']:.4f}; detector AUC {row['auc_detector']:.3f} vs excess_db "
                  f"{row['auc_excess_db']:.3f}", flush=True)
    report["seconds"] = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.out.with_suffix(".npz"), **arrays)


if __name__ == "__main__":
    main()
