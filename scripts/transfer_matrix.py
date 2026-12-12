"""Leave-one-source-out check: train on one passage source, validate on another.

Backgrounds: slotted SA windows; validation backgrounds come only from held-out sites.
Passages: parametric, and VTUAD split by hull (MMSI). Test is not touched.
Boosting rounds are fixed, so no setting is tuned on a validation set.

Usage: VESSEL_DATA_ROOT=... python scripts/transfer_matrix.py --out data/processed/transfer_v1.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from vessel.backgrounds import (
    BackgroundSampler,
    clean,
    load_site,
    split_sites,
    windows_slotted,
)
from vessel.features import window_features
from vessel.passages import PassageBank, split_groups
from vessel.simulate import TargetPrior, generate
from vessel.submission import leaderboard_score
from vessel.vtuad import load_vtuad

PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63, "min_data_in_leaf": 50,
          "feature_fraction": 0.8, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
          "seed": 0, "deterministic": True, "num_threads": 4, "verbose": -1}
ROUNDS = 800


def backgrounds(root: Path):
    xs, metas = [], []
    for path in sorted((root / "processed/sa_acoustics/acoustics").glob("*.parquet")):
        frame, _ = clean(load_site(path))
        x, meta = windows_slotted(frame)
        if len(x):
            xs.append(x)
            metas.append(meta)
    return np.concatenate(xs), pd.concat(metas, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=30000)
    parser.add_argument("--n-val", type=int, default=6000)
    parser.add_argument("--holdout-sites", default="2,13")
    args = parser.parse_args()
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    started = time.perf_counter()

    x_bg, meta = backgrounds(root)
    split = split_sites(meta, [int(s) for s in args.holdout_sites.split(",")])
    bg = {name: BackgroundSampler(x_bg[split == name], meta.loc[split == name].reset_index(drop=True), seed)
          for name, seed in (("train", 1), ("val", 2))}

    vtuad = load_vtuad(root / "processed/vtuad", root / "processed/vtuad/metadata.csv")
    hulls = sorted({p.group for p in vtuad.passages})
    rng = np.random.default_rng(0)
    val_hulls = set(rng.choice(hulls, size=len(hulls) // 5, replace=False))
    v_train, v_val = split_groups(vtuad, val_hulls)
    banks = {"parametric": (PassageBank(), PassageBank()), "vtuad": (v_train, v_val)}

    prior = TargetPrior()
    data = {}
    for source, (train_bank, val_bank) in banks.items():
        for part, bank, n, seed in (("train", train_bank, args.n_train, 11), ("val", val_bank, args.n_val, 12)):
            sim = generate(n, bg[part], bank, prior, seed=seed + (100 if source == "vtuad" else 0))
            data[(source, part)] = (window_features(sim["X_db"]), sim["y"])
            print(f"{source}/{part}: {n} windows, {time.perf_counter() - started:.0f} s", flush=True)

    train_sets = {"parametric": ["parametric"], "vtuad": ["vtuad"], "both": ["parametric", "vtuad"]}
    results = {}
    for name, sources in train_sets.items():
        x = pd.concat([data[(s, "train")][0] for s in sources], ignore_index=True)
        y = np.concatenate([data[(s, "train")][1] for s in sources])
        reg = lgb.train(PARAMS, lgb.Dataset(x, y), ROUNDS)
        det = lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(x, y > 0), ROUNDS)
        for target in ("parametric", "vtuad"):
            xv, yv = data[(target, "val")]
            share = np.clip(reg.predict(xv), 0, 1)
            results[f"train_{name}__val_{target}"] = {
                "score": leaderboard_score(yv, share),
                "auc": float(roc_auc_score(yv > 0, det.predict(xv))),
                "constant_train_mean": leaderboard_score(yv, np.full_like(yv, y.mean())),
            }
        imp = pd.Series(reg.feature_importance("gain"), index=x.columns)
        results[f"train_{name}__top_features"] = (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_dict()
    summary = {"results": results, "n_train": args.n_train, "n_val": args.n_val,
               "val_hulls": len(val_hulls), "train_hulls": len(hulls) - len(val_hulls),
               "holdout_sites": args.holdout_sites, "rounds": ROUNDS, "prior": prior.__dict__,
               "seconds": time.perf_counter() - started}
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
