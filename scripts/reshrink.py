"""Copy a trained model directory and write a new shrink.json under another pre-declared k rule (D21).

The model files are not retrained. k still comes from our own LOGO validation archive.

Usage: python scripts/reshrink.py --model models/v5_PB --logo <npz> --simulator v5 --prior P_B \
    --k-rule fixed --k-fixed 0.2 --out models/v5_PB_k020
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from logo_validation import SIMULATOR_MODES, simulator_options
from train_v3 import K_RULES, choose_logo_k, load_logo

from vessel.simulate import TARGET_PRIORS


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--logo", type=Path, required=True)
    parser.add_argument("--simulator", choices=SIMULATOR_MODES, required=True)
    parser.add_argument("--prior", choices=TARGET_PRIORS, required=True)
    parser.add_argument("--k-rule", choices=K_RULES, required=True)
    parser.add_argument("--k-fixed", type=float, default=None)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    folds, _ = load_logo(args.logo, args.simulator, args.prior, simulator_options(args.simulator))
    k, criterion, info = choose_logo_k(folds, args.k_rule, args.k_fixed)
    shutil.copytree(args.model, args.out, dirs_exist_ok=True)
    shrink = json.loads((args.model / "shrink.json").read_text())
    shrink.update({"k": k, "criterion": criterion, "worst_fold": info.get("regret_fold", info.get("worst_fold")),
                   "n_beats_constant": info["n_beats_constant"], "n_folds": info["n_folds"],
                   "reshrunk_from": str(args.model)})
    (args.out / "shrink.json").write_text(json.dumps(shrink, indent=2))
    print(json.dumps(shrink, indent=2))


if __name__ == "__main__":
    main()
