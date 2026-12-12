"""Make a submission from Test.csv with a trained model directory. Inference only (rule 3.1).

Usage: VESSEL_DATA_ROOT=... uv run python scripts/predict.py --model models/gbm_v1 --out submissions/sub01.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from vessel.features import window_features
from vessel.grid import frame_to_grid
from vessel.shrink import apply
from vessel.submission import write


def model_outputs(model_dir: Path, x_db: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Raw share (clipped to [0, 1], not shrunk) and detector score of one model for (n, 15, 25) windows."""
    config_file = model_dir / "config.json"
    model_config = json.loads(config_file.read_text()) if config_file.exists() else {}
    if model_config.get("type") == "cnn":
        from vessel.cnn import load_model, predict_windows
        model = load_model(model_dir)
        share, score = predict_windows(model, x_db)
        share, score = np.asarray(share, dtype=float), np.asarray(score, dtype=float)
    else:
        import lightgbm as lgb  # GBM only; never in the same process as torch (T31)

        feats = window_features(x_db)
        expected = json.loads((model_dir / "features.json").read_text())
        # A model may use a subset (train_v3.py --drop-static); take its columns in its own order.
        if missing := [c for c in expected if c not in feats.columns]:
            raise ValueError(f"model features missing from the computed features: {missing[:5]}")
        feats = feats[expected]

        share = lgb.Booster(model_file=str(model_dir / "share.txt")).predict(feats)
        score = lgb.Booster(model_file=str(model_dir / "detector.txt")).predict(feats)
    # Clip before shrinkage, as validation does (logo_validation.py clips fold predictions; D26).
    return np.clip(share, 0, 1), score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", action="store_true", help="skip shrinkage (blend members, D26)")
    args = parser.parse_args()
    raw = Path(os.environ["VESSEL_DATA_ROOT"]) / "raw"

    test = pd.read_csv(raw / "Test.csv", dtype={"ID": str})
    x_db, _ = frame_to_grid(test)
    share, score = model_outputs(args.model, x_db)
    shrink_file = args.model / "shrink.json"
    if shrink_file.exists() and not args.raw:
        # k and centre come from our own validation (ruling D15.4), never from Test.
        rule = json.loads(shrink_file.read_text())
        share = apply(share, rule["centre"], rule["k"])
        print(f"shrink applied: k {rule['k']:.3f}, centre {rule['centre']:.4f}")
    share, score = np.clip(share, 0, 1), np.clip(score, 0, 1)
    frame = write(test["ID"], share, score, raw / "sample_submission.csv", args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    print(f"wrote {args.out} ({len(frame)} rows, sha256 {digest})")
    print(f"share: mean {share.mean():.4f} median {np.median(share):.4f}; score: mean {score.mean():.4f}")


if __name__ == "__main__":
    main()
