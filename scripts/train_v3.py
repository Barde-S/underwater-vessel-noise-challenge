"""Train a v3, v5 or v5.1 model on all SA sites and VTUAD hulls under D15.3.

Choose the shrink slope from held-out LOGO folds and the centre from the
simulated training shares under D15.4.

Usage: VESSEL_DATA_ROOT=... python scripts/train_v3.py --simulator v3 --prior P_B \
    --logo outputs/logo_v3_PB.npz --out models/v3_PB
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
    ROUNDS,
    SIMULATOR_MODES,
    lgb_params,
    load_backgrounds,
    recorded_settings,
    select_features,
    simulator_options,
    training_generators,
    training_seed,
    validation_generators,
)

from vessel.backgrounds import BackgroundSampler
from vessel.features import window_features
from vessel.shrink import choose_k
from vessel.simulate import TARGET_PRIORS, TargetPrior, generate
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds


def load_logo(path: Path, simulator: str, prior: str, options: dict, data_seed: int = 0) -> tuple[dict, bool]:
    """Read simulated held-out folds from a matching validation v2 archive. The archive's data seed
    (D28; missing in older archives, which used 0) must equal the training data seed."""
    names = validation_generators(simulator)
    with np.load(path, allow_pickle=False) as archive:
        if "settings" not in archive.files:
            raise ValueError("use a LOGO validation v2 NPZ with simulator settings")
        settings = json.loads(archive["settings"].item())
        expected = {
            "simulator": simulator,
            "prior": prior,
            "prior_config": asdict(TargetPrior.named(prior)),
            "simulator_options": recorded_settings(options),
            "training_generators": list(training_generators(simulator)),
            "validation_generators": list(names),
        }
        for key, value in expected.items():
            if settings.get(key) != value:
                raise ValueError(f"LOGO and training settings differ for {key}")
        if settings.get("data_seed", 0) != data_seed:
            raise ValueError("LOGO and training settings differ for data_seed")
        fields = ("y", "pred", "centre")
        required = {f"{name}__{field}" for name in names for field in fields}
        if not required <= set(archive.files):
            raise ValueError("LOGO NPZ is missing held-out fold arrays")
        folds = {name: tuple(archive[f"{name}__{field}"] for field in fields) for name in names}
    return folds, settings["drop_static_features"]


K_RULES = ("regret_all", "regret_vtuad", "fixed")


def choose_logo_k(folds: dict, rule: str = "regret_all", fixed: float | None = None) -> tuple[float, str, dict]:
    """Pick k by a pre-declared rule (D21). Every rule uses our own validation only.

    regret_all: regret over every held-out fold. regret_vtuad: regret over the VTUAD folds only
    (the organisers' stated source). fixed: a declared constant; the folds are still scored.
    """
    if rule not in K_RULES:
        raise ValueError(f"unknown k rule {rule!r}")
    used = {n: f for n, f in folds.items() if n.startswith("vtuad")} if rule == "regret_vtuad" else folds
    if not used:
        raise ValueError("no folds match the k rule")
    if rule == "fixed":
        if fixed is None or not 0.0 <= fixed <= 1.0:
            raise ValueError("fixed k must be in [0, 1]")
        _, info = choose_k(folds, grid=[fixed], criterion="regret")
        return float(fixed), "fixed", info
    k, info = choose_k(used, criterion="regret")
    return k, rule, info


def main() -> None:
    # LightGBM is imported here, not at module level, so the CNN scripts can import this module's
    # helpers without loading it: LightGBM and PyTorch in one process crash on macOS (T31).
    import lightgbm as lgb

    parser = argparse.ArgumentParser()
    parser.add_argument("--simulator", choices=SIMULATOR_MODES, default="v3",
                        help="simulator preset used to build the LOGO archive")
    parser.add_argument("--prior", choices=TARGET_PRIORS, required=True)
    parser.add_argument("--logo", type=Path, required=True, help="LOGO validation v2 NPZ for this simulator and prior")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-per-generator", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--k-rule", choices=K_RULES, default="regret_all")
    parser.add_argument("--k-fixed", type=float, default=None)
    parser.add_argument("--model-seed", type=int, default=0, help="LightGBM seed only (D27); data draws unchanged")
    parser.add_argument("--data-seed", type=int, default=0, help="training draws only (D28)")
    args = parser.parse_args()
    if args.data_seed < 0:
        parser.error("data seed must be zero or positive")
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    started = time.perf_counter()
    options = simulator_options(args.simulator)
    folds, drop_static = load_logo(args.logo, args.simulator, args.prior, options, args.data_seed)
    k, criterion, shrink_validation = choose_logo_k(folds, args.k_rule, args.k_fixed)

    x_bg, meta = load_backgrounds(root)
    sampler = BackgroundSampler(x_bg, meta, args.seed)
    vt_dir = root / "processed/vtuad"
    banks = {"vtuad": load_vtuad(vt_dir, vt_dir / "metadata.csv"),
             "vtuad_ambient": load_vtuad_backgrounds(vt_dir, vt_dir / "metadata.csv")}
    prior = TargetPrior.named(args.prior)
    xs, ys = [], []
    names = training_generators(args.simulator)
    for i, name in enumerate(names):
        sim = generate(args.n_per_generator, sampler, banks["vtuad"], prior, seed=training_seed(args.seed + 1000, i, args.data_seed),
                       generator_weights={name: 1.0}, source_banks=banks, **options)
        xs.append(select_features(window_features(sim["X_db"]), drop_static))
        ys.append(sim["y"])
        print(f"features ready: {name}", flush=True)
    x, y = pd.concat(xs, ignore_index=True), np.concatenate(ys)
    params = lgb_params(args.model_seed)
    model = lgb.train(params, lgb.Dataset(x, label=y), ROUNDS)
    detector = lgb.train({**params, "objective": "binary"}, lgb.Dataset(x, label=(y > 0).astype(int)), ROUNDS)

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_model(str(args.out / "share.txt"))
    detector.save_model(str(args.out / "detector.txt"))
    (args.out / "features.json").write_text(json.dumps(list(x.columns)))
    shrink = {"k": k, "centre": float(y.mean()), "criterion": criterion,
              "worst_fold": shrink_validation.get("regret_fold", shrink_validation.get("worst_fold")), "logo_npz": str(args.logo),
              "rule": "share = clip(centre + k * (model - centre), 0, 1). "
                      "k comes from LOGO validation and centre is the simulated training mean."}
    (args.out / "shrink.json").write_text(json.dumps(shrink, indent=2))
    report = {"simulator": args.simulator, "prior": args.prior, "prior_config": asdict(prior),
              "simulator_options": recorded_settings(options), "training_generators": names,
              "drop_static_features": drop_static, "n_per_generator": args.n_per_generator,
              "n_train": len(y), "train_mean": float(y.mean()),
              "zero_rate": float(np.mean(y == 0)), "shrink": shrink, "rounds": ROUNDS,
              "shrink_validation": shrink_validation,
              "params": params, "seed": args.seed, "model_seed": args.model_seed,
              "data_seed": args.data_seed, "seconds": time.perf_counter() - started}
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: v for key, v in report.items() if key not in ("params", "shrink_validation")}, indent=2))


if __name__ == "__main__":
    main()
