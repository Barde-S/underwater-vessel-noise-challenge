"""Train LightGBM on simulated mixtures and report validation per passage source.

Backgrounds: slotted SA windows; validation backgrounds come only from held-out sites.
Passages: parametric, VTUAD (validation uses held-out hulls), or both in equal parts.
Test is not touched here.

Usage: VESSEL_DATA_ROOT=... python scripts/train_gbm.py --out models/gbm_v2 --passages both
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
from vessel.submission import bootstrap_score, leaderboard_score
from vessel.vtuad import load_vtuad

PARAMS = {
    "objective": "regression",
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "seed": 0,
    "deterministic": True,
    "num_threads": 4,
    "verbose": -1,
}
ROUNDS = 800  # fixed, so nothing is tuned on a validation set


def load_backgrounds(root: Path):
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
    parser.add_argument("--passages", choices=("parametric", "vtuad", "both"), default="both")
    parser.add_argument("--n-train", type=int, default=60000)
    parser.add_argument("--n-val", type=int, default=6000, help="per passage source")
    parser.add_argument("--holdout-sites", default="2,13")
    args = parser.parse_args()
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    started = time.perf_counter()

    x_bg, meta = load_backgrounds(root)
    holdout = [int(s) for s in args.holdout_sites.split(",")]
    split = split_sites(meta, holdout)
    bg = {name: BackgroundSampler(x_bg[split == name], meta.loc[split == name].reset_index(drop=True), seed)
          for name, seed in (("train", 1), ("val", 2))}

    vtuad = load_vtuad(root / "processed/vtuad", root / "processed/vtuad/metadata.csv")
    hulls = sorted({p.group for p in vtuad.passages})
    val_hulls = set(np.random.default_rng(0).choice(hulls, size=len(hulls) // 5, replace=False))
    v_train, v_val = split_groups(vtuad, val_hulls)
    banks = {"parametric": (PassageBank(), PassageBank()), "vtuad": (v_train, v_val)}
    sources = ["parametric", "vtuad"] if args.passages == "both" else [args.passages]

    prior = TargetPrior()
    xs, ys = [], []
    for i, source in enumerate(sources):
        sim = generate(args.n_train // len(sources), bg["train"], banks[source][0], prior, seed=11 + 100 * i)
        xs.append(window_features(sim["X_db"]))
        ys.append(sim["y"])
    x_train, y_train = pd.concat(xs, ignore_index=True), np.concatenate(ys)
    print(f"train set ready: {x_train.shape}, {time.perf_counter() - started:.0f} s", flush=True)

    model = lgb.train(PARAMS, lgb.Dataset(x_train, y_train), ROUNDS)
    detector = lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(x_train, y_train > 0), ROUNDS)

    validation = {}
    for i, source in enumerate(("parametric", "vtuad")):
        sim = generate(args.n_val, bg["val"], banks[source][1], prior, seed=12 + 100 * i)
        f, y = window_features(sim["X_db"]), sim["y"]
        pred = np.clip(model.predict(f), 0, 1)
        validation[source] = {
            "in_training": source in sources,
            "score": leaderboard_score(y, pred),
            "score_public_bootstrap": bootstrap_score(y, pred),
            "detector_auc": float(roc_auc_score(y > 0, detector.predict(f))),
            "constant_train_mean": leaderboard_score(y, np.full_like(y, y_train.mean())),
            "zero_windows_mean_pred": float(pred[y == 0].mean()),
        }

    report = {"passages": args.passages, "validation": validation, "holdout_sites": holdout,
              "val_hulls": len(val_hulls), "train_hulls": len(hulls) - len(val_hulls),
              "n_train": len(y_train), "rounds": ROUNDS, "prior": prior.__dict__, "params": PARAMS,
              "seconds": time.perf_counter() - started}
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.out / "share.txt"))
    detector.save_model(str(args.out / "detector.txt"))
    (args.out / "features.json").write_text(json.dumps(list(x_train.columns)))
    (args.out / "report.json").write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "params"}, indent=2, default=str))


if __name__ == "__main__":
    main()
