"""Gate check 3 (D18): mean raw prediction on plain SA windows from held-out sites, v3 vs v4 options.

Both models train on the same sites (all except 2 and 13) with prior P_B and the same generators.
The only difference is the v4 background options. Plain windows from sites 2 and 13 have a true
share of 0, so a lower mean raw prediction there means fewer false additions. Test is not touched.
It covers the v3 and v4 options only. D19 check 3 for v5, the CNN and the D26 blend uses
`raw_share_on_zero` from each model's validation v2 fold archive instead.

Usage: VESSEL_DATA_ROOT=... python scripts/pure_sa_check.py --out data/processed/pure_sa_v3_v4.json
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
from logo_validation import PARAMS, ROUNDS, load_backgrounds, simulator_options

from vessel.backgrounds import BackgroundSampler, split_sites
from vessel.features import window_features
from vessel.simulate import V3_GENERATORS, TargetPrior, generate
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds

CONFIGS = {"v3": simulator_options("v3"),
           "v4": {**simulator_options("v3"), "hard_background_probability": 0.5,
                  "background_channel_probability": 0.5, "ambient_mode": "tile"}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-per-generator", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    started = time.perf_counter()
    x_bg, meta = load_backgrounds(root)
    split = split_sites(meta, (2, 13))
    train = BackgroundSampler(x_bg[split == "train"], meta.loc[split == "train"].reset_index(drop=True), args.seed)
    held_x, held_meta = x_bg[split == "val"], meta.loc[split == "val"].reset_index(drop=True)
    held_f = window_features(held_x)
    vt_dir = root / "processed/vtuad"
    banks = {"vtuad": load_vtuad(vt_dir, vt_dir / "metadata.csv"),
             "vtuad_ambient": load_vtuad_backgrounds(vt_dir, vt_dir / "metadata.csv")}
    prior = TargetPrior.named("P_B")
    results = {}
    for name, options in CONFIGS.items():
        xs, ys = [], []
        for i, gen in enumerate(V3_GENERATORS):
            sim = generate(args.n_per_generator, train, banks["vtuad"], prior, seed=args.seed + 100 * i,
                           generator_weights={gen: 1.0}, source_banks=banks, **options)
            xs.append(window_features(sim["X_db"]))
            ys.append(sim["y"])
        x, y = pd.concat(xs, ignore_index=True), np.concatenate(ys)
        reg = lgb.train(PARAMS, lgb.Dataset(x, label=y), ROUNDS)
        det = lgb.train({**PARAMS, "objective": "binary"}, lgb.Dataset(x, label=(y > 0).astype(int)), ROUNDS)
        share, score = reg.predict(held_f), det.predict(held_f)
        results[name] = {"mean_raw_share": float(share.mean()), "p90_raw_share": float(np.percentile(share, 90)),
                         "mean_detector": float(score.mean()), "train_mean": float(y.mean()),
                         "by_site": {int(s): float(share[held_meta.site_id.to_numpy() == s].mean())
                                     for s in sorted(held_meta.site_id.unique())}}
        print(name, results[name], flush=True)
    report = {"results": results, "n_held_windows": len(held_x), "heldout_sites": [2, 13],
              "prior": "P_B", "rounds": ROUNDS, "seconds": time.perf_counter() - started,
              "gate_3_pass": results["v4"]["mean_raw_share"] <= results["v3"]["mean_raw_share"]}
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
