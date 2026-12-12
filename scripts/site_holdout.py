"""Leave-one-SA-site-out: does the detector survive a station it has never seen?

Test backgrounds may come from withheld stations. For each site, train on the other sites and
report, on the held-out site, the detector AUC and how often it fires on windows with no addition.
Uses SA data, VTUAD and parametric passages only. Test is not touched.

Usage: VESSEL_DATA_ROOT=... python scripts/site_holdout.py --out data/processed/site_holdout_v1.json

Caution: the split is by background site only, so the same VTUAD clips appear in training and in
the held-out site. The scores are optimistic about unseen passages (T34 review).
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
from train_gbm import PARAMS, load_backgrounds

from vessel.backgrounds import BackgroundSampler
from vessel.features import window_features
from vessel.passages import PassageBank
from vessel.simulate import TargetPrior, generate
from vessel.submission import leaderboard_score
from vessel.vtuad import load_vtuad

ROUNDS = 300


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=25000, help="windows per passage source")
    args = parser.parse_args()
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    started = time.perf_counter()
    x_bg, meta = load_backgrounds(root)
    sampler = BackgroundSampler(x_bg, meta, 1)
    vdir = root / "processed/vtuad"
    banks = {"parametric": PassageBank(), "vtuad": load_vtuad(vdir, vdir / "metadata.csv")}
    prior = TargetPrior(p0=0.4)  # more zero windows, to measure false alarms well
    feats, ys, sites, masked = [], [], [], []
    for i, bank in enumerate(banks.values()):
        sim = generate(args.n, sampler, bank, prior, seed=31 + i)
        feats.append(window_features(sim["X_db"]))
        ys.append(sim["y"])
        sites.append(sim["metadata"]["background_site"])
        masked.append((~sim["observed"]).mean(axis=(1, 2)))
    f = pd.concat(feats, ignore_index=True)
    y, site, miss = np.concatenate(ys), np.concatenate(sites), np.concatenate(masked)
    print(f"data ready in {time.perf_counter() - started:.0f} s", flush=True)

    results = {}
    for s in sorted(np.unique(site)):
        tr, te = site != s, site == s
        det = lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(f[tr], y[tr] > 0), ROUNDS)
        reg = lgb.train(PARAMS, lgb.Dataset(f[tr], y[tr]), ROUNDS)
        p, share = det.predict(f[te]), np.clip(reg.predict(f[te]), 0, 1)
        zero = y[te] == 0
        results[int(s)] = {
            "n": int(te.sum()),
            "auc": float(roc_auc_score(y[te] > 0, p)),
            "score": leaderboard_score(y[te], share),
            "constant": leaderboard_score(y[te], np.full(te.sum(), y[tr].mean())),
            "zero_windows_mean_detector": float(p[zero].mean()),
            "zero_windows_mean_share_pred": float(share[zero].mean()),
            "zero_windows_mean_share_pred_masked_gt_20pct": float(share[zero & (miss[te] > 0.2)].mean()),
            "positive_windows_mean_detector": float(p[~zero].mean()),
        }
        print(s, results[int(s)], flush=True)
    args.out.write_text(json.dumps({"results": results, "rounds": ROUNDS, "prior_p0": 0.4,
                                    "seconds": time.perf_counter() - started}, indent=2))


if __name__ == "__main__":
    main()
