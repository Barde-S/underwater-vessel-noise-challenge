"""Does a VTUAD-trained detector find vessels, or the ONC recorder and ambient signature?

Test 1 (D-R2): score the detector on SA backgrounds plus VTUAD ambient-only clips
(no target vessel) against pure SA backgrounds. A high AUC means it detects the recorder.
Test 2 (D-R2): retrain without spectral energy-share features and re-score on unseen hulls.
Uses SA data and VTUAD only. Test is not touched.

Usage: VESSEL_DATA_ROOT=... python scripts/shortcut_test.py --out data/processed/shortcut_v1.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score
from train_gbm import PARAMS, ROUNDS, load_backgrounds

from vessel.backgrounds import BackgroundSampler, split_sites
from vessel.features import window_features
from vessel.passages import split_groups
from vessel.simulate import TargetPrior, generate
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-train", type=int, default=30000)
    parser.add_argument("--n-val", type=int, default=4000)
    args = parser.parse_args()
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    started = time.perf_counter()

    x_bg, meta = load_backgrounds(root)
    split = split_sites(meta, [2, 13])
    bg = {name: BackgroundSampler(x_bg[split == name], meta.loc[split == name].reset_index(drop=True), seed)
          for name, seed in (("train", 1), ("val", 2))}
    vdir = root / "processed/vtuad"
    vtuad = load_vtuad(vdir, vdir / "metadata.csv")
    ambient = load_vtuad_backgrounds(vdir, vdir / "metadata.csv")
    hulls = sorted({p.group for p in vtuad.passages})
    val_hulls = set(np.random.default_rng(0).choice(hulls, size=len(hulls) // 5, replace=False))
    v_train, v_val = split_groups(vtuad, val_hulls)

    train = generate(args.n_train, bg["train"], v_train, TargetPrior(), seed=111)
    f_train, y_train = window_features(train["X_db"]), train["y"]
    positive = TargetPrior(p0=0.0)
    sets = {
        "pure_sa": generate(args.n_val, bg["val"], v_val, TargetPrior(p0=1.0), seed=21),
        "vessel": generate(args.n_val, bg["val"], v_val, positive, seed=22),
        "ambient_only": generate(args.n_val, bg["val"], ambient, positive, seed=23),
    }
    feats = {k: window_features(v["X_db"]) for k, v in sets.items()}
    print(f"data ready in {time.perf_counter() - started:.0f} s", flush=True)

    share_cols = [c for c in f_train.columns if c.endswith("energy_share")]
    variants = {"all_features": list(f_train.columns),
                "no_energy_share": [c for c in f_train.columns if c not in share_cols]}
    results = {}
    for name, cols in variants.items():
        det = lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(f_train[cols], y_train > 0), ROUNDS)
        reg = lgb.train(PARAMS, lgb.Dataset(f_train[cols], y_train), ROUNDS)
        neg = det.predict(feats["pure_sa"][cols])
        row = {}
        for kind in ("vessel", "ambient_only"):
            pos = det.predict(feats[kind][cols])
            labels = np.r_[np.zeros(len(neg)), np.ones(len(pos))]
            pred = np.clip(reg.predict(feats[kind][cols]), 0, 1)
            y = sets[kind]["y"]
            row[kind] = {"auc_vs_pure_sa": float(roc_auc_score(labels, np.r_[neg, pos])),
                         "share_rmse": float(np.sqrt(np.mean((pred - y) ** 2))),
                         "mean_true_share": float(y.mean()), "mean_pred_share": float(pred.mean())}
        row["pure_sa_mean_pred_share"] = float(np.clip(reg.predict(feats["pure_sa"][cols]), 0, 1).mean())
        results[name] = row
    summary = {"results": results, "n_energy_share_features_removed": len(share_cols),
               "ambient_clips": len(ambient.passages), "seconds": time.perf_counter() - started}
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
