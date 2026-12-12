"""Leave-one-generator-out validation for the per-cell CNN.

Same folds, held-out sites, splits, seeds and .npz layout as
logo_validation.py (keys ``<fold>__y``, ``__pred``, ``__centre``,
``__detector`` plus ``settings``), so choose_k and train_cnn.load_logo
work unchanged. ``__pred`` is the raw CNN share and ``__detector`` is the
presence probability.

Usage: VESSEL_DATA_ROOT=... python scripts/logo_cnn.py --simulator v5 --prior P_E \
    --out outputs/logo_cnn_v5_PE.json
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
    auc,
    auc_by_share,
    holdout_sites,
    load_backgrounds,
    recorded_settings,
    simulator_options,
    slope,
    training_generators,
    validation_generators,
)

from vessel.backgrounds import BackgroundSampler, split_sites
from vessel.cnn import (
    ARCHS,
    build_model,
    cnn_features,
    fit_cnn,
    pick_device,
    predict_tensors,
    set_seed,
)
from vessel.passages import split_groups
from vessel.simulate import (
    AMBIENT_MODES,
    TARGET_PRIORS,
    TargetPrior,
    generate,
)
from vessel.submission import leaderboard_score
from vessel.time_shapes import JITTER_MODES
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds


def _tensors(sim: dict, feature_version: int = 1) -> dict:
    x, w, _ = cnn_features(sim["X_db"], feature_version)
    return {"x": torch.from_numpy(x), "w": torch.from_numpy(w),
            "s": torch.from_numpy(sim["s"].astype(np.float32)),
            "y": torch.from_numpy(sim["y"].astype(np.float32)),
            "observed": torch.from_numpy(sim["observed"])}


def _concat(parts: list[dict]) -> dict:
    return {key: torch.cat([part[key] for part in parts]) for key in parts[0]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True,
                        help="output JSON path; Markdown and NPZ use the same stem")
    parser.add_argument("--n-train", type=int, default=8000, help="per generator")
    parser.add_argument("--n-val", type=int, default=3000, help="per generator")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prior", choices=TARGET_PRIORS, default="P_A")
    parser.add_argument("--simulator", choices=SIMULATOR_MODES, default="v3")
    parser.add_argument("--holdout-sites", type=holdout_sites, default="1,7")
    parser.add_argument("--ambient-mode", choices=AMBIENT_MODES)
    parser.add_argument("--jitter-mode", choices=JITTER_MODES)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--arch", choices=sorted(ARCHS), default="v1", help="v2 is CNN v2 (D27)")
    args = parser.parse_args()
    feature_version = ARCHS[args.arch]["feature_version"]
    if args.n_train < 1 or args.n_val < 1 or args.epochs < 1:
        parser.error("sample sizes and epochs must be positive")
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    started = time.perf_counter()
    x_bg, meta = load_backgrounds(root)
    sites = set(meta["site_id"])
    held_sites = set(args.holdout_sites)
    if not held_sites <= sites or len(sites - held_sites) < 2:
        parser.error("holdout sites must exist and leave at least two training sites for self-blend")
    split = split_sites(meta, args.holdout_sites)
    bg = {name: BackgroundSampler(x_bg[split == name], meta.loc[split == name].reset_index(drop=True), args.seed)
          for name in ("train", "val")}
    vt_dir = root / "processed/vtuad"
    vessel = load_vtuad(vt_dir, vt_dir / "metadata.csv")
    ambient = load_vtuad_backgrounds(vt_dir, vt_dir / "metadata.csv")
    hulls = sorted({p.group for p in vessel.passages})
    held = set(np.random.default_rng(args.seed).choice(hulls, size=max(1, len(hulls) // 5), replace=False))
    v_train, v_val = split_groups(vessel, held)
    ambient_groups = sorted({p.group for p in ambient.passages})
    ambient_held = set(np.random.default_rng(args.seed + 1).choice(
        ambient_groups, size=max(1, len(ambient_groups) // 5), replace=False))
    a_train, a_val = split_groups(ambient, ambient_held)
    banks = {"train": {"vtuad": v_train, "vtuad_ambient": a_train},
             "val": {"vtuad": v_val, "vtuad_ambient": a_val}}
    train_names = training_generators(args.simulator)
    val_names = validation_generators(args.simulator)
    prior = TargetPrior.named(args.prior)
    options = simulator_options(args.simulator)
    options.update(
        ambient_mode=args.ambient_mode or options["ambient_mode"],
        jitter_mode=args.jitter_mode or options["jitter_mode"],
    )
    data = {}
    for i, name in enumerate(val_names):
        data[name] = {}
        for part, count in (("train", args.n_train), ("val", args.n_val)):
            if part == "train" and name not in train_names:
                continue
            shared = part == "val"
            sim = generate(count, bg[part], banks[part]["vtuad"], prior,
                           seed=args.seed + (10000 if shared else i * 101),
                           generator_weights={name: 1.0}, source_banks=banks[part],
                           **{**options, "shared_draws": shared})
            data[name][part] = _tensors(sim, feature_version)
        print(f"features ready: {name}", flush=True)

    settings = {"simulator": args.simulator, "prior": args.prior, "prior_config": asdict(prior),
                "simulator_options": recorded_settings(options),
                "training_generators": train_names, "validation_generators": val_names,
                "drop_static_features": False, "model": "cnn", "arch": args.arch}
    report = {**settings, "seed": args.seed, "n_train_per_generator": args.n_train,
              "n_val_per_generator": args.n_val, "heldout_sa_sites": args.holdout_sites,
              "heldout_vtuad_hulls": len(held), "heldout_ambient_clips": len(ambient_held),
              "validation_shared_draws": True, "validation_seed": args.seed + 10000,
              "epochs": args.epochs, "batch_size": args.batch_size,
              "lr": args.lr, "weight_decay": args.weight_decay,
              "device": str(pick_device()), "groups": {}}
    fold_predictions = {"settings": np.asarray(json.dumps(settings))}
    for fold in [*val_names, "all"]:
        training = [name for name in train_names if name != fold]
        validation = val_names if fold == "all" else [fold]
        train_data = _concat([data[name]["train"] for name in training])
        val_data = _concat([data[name]["val"] for name in validation])
        y_val = val_data["y"].numpy()
        set_seed(args.seed)
        model = build_model(args.arch)
        fit_cnn(model, train_data, epochs=args.epochs, batch_size=args.batch_size,
                lr=args.lr, weight_decay=args.weight_decay,
                device=pick_device(), seed=args.seed)
        pred, d_pred = predict_tensors(model, val_data["x"], val_data["w"],
                                       pick_device(), args.batch_size)
        pred = np.clip(pred, 0, 1)
        centre = float(train_data["y"].mean())
        fold_predictions[f"{fold}__y"] = y_val
        fold_predictions[f"{fold}__pred"] = pred
        fold_predictions[f"{fold}__centre"] = np.full(len(y_val), centre)
        fold_predictions[f"{fold}__detector"] = d_pred
        ambient_data = data["vtuad_ambient"]["val"]
        _, ambient_pred = predict_tensors(model, ambient_data["x"], ambient_data["w"],
                                          pick_device(), args.batch_size)
        ambient_y = ambient_data["y"].numpy()
        report["groups"][fold] = {
            "score": leaderboard_score(y_val, pred),
            "constant_score": leaderboard_score(y_val, np.full(len(y_val), centre)),
            "detector_auc": auc(y_val > 0, d_pred),
            "detector_auc_by_share": auc_by_share(y_val, d_pred),
            "slope_k": slope(y_val, pred, centre),
            "ambient_only_auc": auc(ambient_y > 0, ambient_pred),
            "train_mean": centre, "n_train": int(train_data["y"].numel()),
            "n_val": len(y_val),
        }
        print(f"trained: {fold}", flush=True)
    report["seconds"] = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_suffix(".npz"), **fold_predictions)
    report["fold_predictions_npz"] = str(args.out.with_suffix(".npz"))
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    sites_text = ", ".join(map(str, args.holdout_sites))
    lines = [f"# LOGO validation v2 CNN {args.arch} ({args.simulator}, {args.prior}, seed {args.seed})", "",
             f"Held-out SA sites {sites_text}. VTUAD validation hulls and ambient clips are disjoint.",
             "Detector AUC in each positive-share bin uses the same zero windows.", "",
             ("| Held-out generator | Score | Constant | Detector AUC | Slope k | Ambient-only AUC | "
              "(0, 0.05] | (0.05, 0.15] | (0.15, 0.30] | >0.30 |"),
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in report["groups"].items():
        binned = " | ".join("n/a" if value is None else f"{value:.3f}"
                            for value in row["detector_auc_by_share"].values())
        lines.append(f"| {name} | {row['score']:.4f} | {row['constant_score']:.4f} | "
                     f"{row['detector_auc']:.3f} | {row['slope_k']:.3f} | "
                     f"{row['ambient_only_auc']:.3f} | {binned} |")
    args.out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
