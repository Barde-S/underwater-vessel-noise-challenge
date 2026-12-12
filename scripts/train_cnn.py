"""Train the per-cell CNN on simulated mixtures.

Same data path as train_v3.py: the same simulator presets, priors,
generators, seeds and LOGO archive check. The shrink slope k comes from a
LOGO validation v2 NPZ through the same choose_logo_k rules (D21).

Usage: VESSEL_DATA_ROOT=... python scripts/train_cnn.py --simulator v5 --prior P_E \
    --logo outputs/logo_cnn_v5_PE.npz --out models/cnn_v5_PE
"""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from logo_validation import (
    SIMULATOR_MODES,
    load_backgrounds,
    recorded_settings,
    simulator_options,
    training_generators,
)
from train_v3 import K_RULES, choose_logo_k, load_logo

from vessel.backgrounds import BackgroundSampler
from vessel.cnn import (
    ARCHS,
    build_model,
    cnn_features,
    fit_cnn,
    pick_device,
    save_checkpoint,
    set_seed,
)
from vessel.simulate import TARGET_PRIORS, TargetPrior, generate
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds


def check_cnn_logo(path: Path, arch: str = "v1") -> None:
    """k for a CNN must come from CNN validation folds of the same architecture, not from a GBM archive.
    Archives written before D27 have no arch key; they hold v1 folds."""
    with np.load(path, allow_pickle=False) as archive:
        settings = json.loads(archive["settings"].item()) if "settings" in archive.files else {}
    if settings.get("model") != "cnn":
        raise ValueError("use a LOGO NPZ written by scripts/logo_cnn.py (settings model must be 'cnn')")
    if settings.get("arch", "v1") != arch:
        raise ValueError(f"the LOGO NPZ holds CNN {settings.get('arch', 'v1')} folds, not {arch}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--simulator", choices=SIMULATOR_MODES, default="v3")
    parser.add_argument("--prior", choices=TARGET_PRIORS, required=True)
    parser.add_argument("--logo", type=Path, required=True,
                        help="LOGO validation v2 NPZ for this simulator and prior")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n-per-generator", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--k-rule", choices=K_RULES, default="regret_vtuad")
    parser.add_argument("--k-fixed", type=float, default=None)
    parser.add_argument("--arch", choices=sorted(ARCHS), default="v1", help="v2 is CNN v2 (D27)")
    args = parser.parse_args()
    spec = ARCHS[args.arch]
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    started = time.perf_counter()
    options = simulator_options(args.simulator)
    check_cnn_logo(args.logo, args.arch)
    folds, _ = load_logo(args.logo, args.simulator, args.prior, options)
    k, criterion, shrink_validation = choose_logo_k(folds, args.k_rule, args.k_fixed)

    x_bg, meta = load_backgrounds(root)
    sampler = BackgroundSampler(x_bg, meta, args.seed)
    vt_dir = root / "processed/vtuad"
    banks = {"vtuad": load_vtuad(vt_dir, vt_dir / "metadata.csv"),
             "vtuad_ambient": load_vtuad_backgrounds(vt_dir, vt_dir / "metadata.csv")}
    prior = TargetPrior.named(args.prior)
    xs, ws, ss, ys, obs = [], [], [], [], []
    names = training_generators(args.simulator)
    for i, name in enumerate(names):
        sim = generate(args.n_per_generator, sampler, banks["vtuad"], prior,
                       seed=args.seed + 1000 + i * 101,
                       generator_weights={name: 1.0}, source_banks=banks, **options)
        xt, wt, _ = cnn_features(sim["X_db"], spec["feature_version"])
        xs.append(torch.from_numpy(xt))
        ws.append(torch.from_numpy(wt))
        ss.append(torch.from_numpy(sim["s"].astype(np.float32)))
        ys.append(torch.from_numpy(sim["y"].astype(np.float32)))
        obs.append(torch.from_numpy(sim["observed"]))
        print(f"features ready: {name}", flush=True)
    data = {"x": torch.cat(xs), "w": torch.cat(ws), "s": torch.cat(ss),
            "y": torch.cat(ys), "observed": torch.cat(obs)}
    y = data["y"].numpy()

    set_seed(args.seed)
    device = pick_device()
    model = build_model(args.arch)
    history = fit_cnn(model, data, epochs=args.epochs, batch_size=args.batch_size,
                      lr=args.lr, weight_decay=args.weight_decay,
                      device=device, seed=args.seed)

    args.out.mkdir(parents=True, exist_ok=True)
    config = {"type": "cnn", "arch": args.arch, **spec, "channels": 32, "blocks": 3,
              "epochs": args.epochs, "batch_size": args.batch_size,
              "lr": args.lr, "weight_decay": args.weight_decay, "seed": args.seed,
              "simulator": args.simulator, "prior": args.prior,
              "n_per_generator": args.n_per_generator, "n_train": len(y),
              "train_mean": float(y.mean()), "device": str(device),
              "loss": "mse(y_hat, y) + 0.5 * mean_windows(sum_observed_cells(w * (s_hat - s)^2)) "
                      "+ 0.2 * bce(presence on detached features, y > 0)", "torch": str(torch.__version__)}
    save_checkpoint(model, args.out / "model.pt", config)
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    shrink = {"k": k, "centre": float(y.mean()), "criterion": criterion,
              "worst_fold": shrink_validation.get("regret_fold",
                                                  shrink_validation.get("worst_fold")),
              "logo_npz": str(args.logo),
              "rule": "share = clip(centre + k * (model - centre), 0, 1). "
                      "k comes from LOGO validation and centre is the simulated training mean."}
    (args.out / "shrink.json").write_text(json.dumps(shrink, indent=2))
    report = {"simulator": args.simulator, "prior": args.prior,
              "prior_config": asdict(prior),
              "simulator_options": recorded_settings(options),
              "training_generators": names, "n_per_generator": args.n_per_generator,
              "n_train": len(y), "train_mean": float(y.mean()),
              "zero_rate": float(np.mean(y == 0)), "shrink": shrink,
              "k_rule": args.k_rule, "k_fixed": args.k_fixed,
              "epochs": args.epochs, "batch_size": args.batch_size,
              "lr": args.lr, "weight_decay": args.weight_decay,
              "device": str(device), "seed": args.seed,
              "loss_history": history,
              "seconds": time.perf_counter() - started}
    (args.out / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({key: v for key, v in report.items()
                      if key not in ("simulator_options", "loss_history", "shrink")}, indent=2))


if __name__ == "__main__":
    main()
