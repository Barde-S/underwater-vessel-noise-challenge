"""Leave-one-generator-out validation on released SA backgrounds and VTUAD clips."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict
from pathlib import Path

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
from vessel.channel import ChannelConfig
from vessel.features import window_features
from vessel.masks import MaskConfig
from vessel.passages import split_groups
from vessel.simulate import (
    AMBIENT_MODES,
    BACKGROUND_CHANNEL_CONFIG,
    TARGET_PRIORS,
    V3_GENERATORS,
    HardBackgroundConfig,
    TargetPrior,
    generate,
)
from vessel.submission import leaderboard_score
from vessel.time_shapes import JITTER_MODES
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds

PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 63,
          "min_data_in_leaf": 50, "feature_fraction": 0.8, "bagging_fraction": 0.8,
          "bagging_freq": 1, "lambda_l2": 1.0, "seed": 0,
          "deterministic": True, "num_threads": 4, "verbose": -1}
ROUNDS = 300


def lgb_params(model_seed: int = 0) -> dict:
    """LightGBM parameters with the model seed (D27). Seed 0 is the setting of every earlier model;
    another seed changes only the bagging and feature-fraction draws, not the simulated data."""
    return {**PARAMS, "seed": int(model_seed)}


DATA_SEED_STRIDE = 1_000_000


def training_seed(base: int, index: int, data_seed: int = 0) -> int:
    """Simulation seed of the index-th training generator (D28). Data seed 0 gives the earlier seeds
    exactly. Another data seed moves every training draw by a multiple of 1,000,000, far from the
    validation seed (base + 10000) and from the other generators (base + index * 101)."""
    if data_seed < 0:
        raise ValueError("data seed must be zero or positive")
    return int(base) + int(index) * 101 + DATA_SEED_STRIDE * int(data_seed)


SIMULATOR_MODES = {
    "v3": ("envelope", "iid"),
    "v5": ("mean_flat", "correlated"),
    "v5_1": ("mean_flat_drift", "correlated_v5_1"),
}
SHARE_BINS = ((0.0, 0.05), (0.05, 0.15), (0.15, 0.30), (0.30, 1.0))


def training_generators(simulator: str) -> tuple[str, ...]:
    return V3_GENERATORS if simulator == "v3" else (*V3_GENERATORS, "vtuad+two_spectrum")


def validation_generators(simulator: str) -> tuple[str, ...]:
    return (*training_generators(simulator), "selfblend_recorded")


def simulator_options(simulator: str) -> dict:
    ambient_mode, jitter_mode = SIMULATOR_MODES[simulator]
    options = {
        "mask_config": MaskConfig(),
        "second_source_probability": 0.15,
        "channel_config": ChannelConfig(),
        "hard_background_probability": 0.0,
        "hard_background_config": HardBackgroundConfig(),
        "background_channel_probability": 0.0,
        "background_channel_config": BACKGROUND_CHANNEL_CONFIG,
        "ambient_mode": ambient_mode,
        "jitter_mode": jitter_mode,
        "shared_draws": False,
    }
    if simulator == "v5_1":
        options["two_spectrum_ambient"] = True
    return options


def recorded_settings(options: dict) -> dict:
    return {key: asdict(value) if hasattr(value, "__dataclass_fields__") else value
            for key, value in options.items()}


def holdout_sites(value: str) -> tuple[int, ...]:
    try:
        sites = tuple(int(site) for site in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("use comma-separated numeric site IDs") from exc
    if len(set(sites)) != len(sites) or len(sites) < 2:
        raise argparse.ArgumentTypeError("use at least two distinct holdout sites for self-blend")
    return sites


def load_backgrounds(root: Path) -> tuple[np.ndarray, pd.DataFrame]:
    xs, metas = [], []
    for path in sorted((root / "processed/sa_acoustics/acoustics").glob("*.parquet")):
        frame, _ = clean(load_site(path))
        x, meta = windows_slotted(frame)
        if len(x):
            xs.append(x)
            metas.append(meta)
    if not xs:
        raise ValueError("no SA backgrounds found")
    return np.concatenate(xs), pd.concat(metas, ignore_index=True)


def slope(y: np.ndarray, pred: np.ndarray, centre: float) -> float:
    x = pred - centre
    return float(np.dot(x, y - centre) / np.dot(x, x)) if np.dot(x, x) > 0 else float("nan")


def auc(y: np.ndarray, pred: np.ndarray) -> float:
    return float(roc_auc_score(y, pred)) if len(np.unique(y)) == 2 else float("nan")


def auc_by_share(y: np.ndarray, pred: np.ndarray) -> dict[str, float | None]:
    zero = y == 0
    scores = {}
    for low, high in SHARE_BINS:
        positive = (y > low) & (y <= high)
        keep = positive | zero
        label = f"({low:.2f}, {high:.2f}]"
        scores[label] = auc(positive[keep], pred[keep]) if positive.any() and zero.any() else None
    return scores


def select_features(frame: pd.DataFrame, drop_static: bool) -> pd.DataFrame:
    if not drop_static:
        return frame
    static = {"low_energy_share", "mid_energy_share", "high_energy_share",
              "slope_peak", "slope_quiet"}
    static.update(f"b{i:02d}_{suffix}" for i in range(25)
                  for suffix in ("mean", "energy_share"))
    return frame.drop(columns=sorted(static.intersection(frame.columns)))


def main() -> None:
    # LightGBM is imported here, not at module level, so the CNN scripts can import this module's
    # helpers without loading it: LightGBM and PyTorch in one process crash on macOS (T31).
    import lightgbm as lgb

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True, help="output JSON path; Markdown uses .md")
    parser.add_argument("--n-train", type=int, default=8000, help="per generator")
    parser.add_argument("--n-val", type=int, default=3000, help="per generator")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--prior", choices=TARGET_PRIORS, default="P_A")
    parser.add_argument("--simulator", choices=SIMULATOR_MODES, default="v3")
    parser.add_argument("--holdout-sites", type=holdout_sites, default="1,7")
    parser.add_argument("--ambient-mode", choices=AMBIENT_MODES)
    parser.add_argument("--jitter-mode", choices=JITTER_MODES)
    parser.add_argument("--hard-background-probability", type=float, default=0.0)
    parser.add_argument("--contaminant-ratio-min-db", type=float, default=-20)
    parser.add_argument("--contaminant-ratio-max-db", type=float, default=5)
    parser.add_argument("--contaminant-envelope-probability", type=float, default=0.5)
    parser.add_argument("--background-channel-probability", type=float, default=0.0)
    for field in ("tilt_min_db_decade", "tilt_max_db_decade", "corner_min_hz", "corner_max_hz",
                  "low_cut_max_db_octave", "low_cut_cap_db", "ripple_sigma_min_db",
                  "ripple_sigma_max_db", "ripple_cap_db"):
        parser.add_argument("--background-channel-" + field.replace("_", "-"), type=float,
                            default=getattr(BACKGROUND_CHANNEL_CONFIG, field))
    parser.add_argument("--drop-static-features", action="store_true")
    parser.add_argument("--model-seed", type=int, default=0, help="LightGBM seed only (D27); data draws unchanged")
    parser.add_argument("--data-seed", type=int, default=0,
                        help="training draws only (D28); validation draws, held-out sites and hulls unchanged")
    args = parser.parse_args()
    if args.n_train < 1 or args.n_val < 1:
        parser.error("sample sizes must be positive")
    if args.data_seed < 0:
        parser.error("data seed must be zero or positive")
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
    # Ambient clips have no hull ID. Split by clip group so no clip is shared.
    ambient_groups = sorted({p.group for p in ambient.passages})
    ambient_held = set(np.random.default_rng(args.seed + 1).choice(
        ambient_groups, size=max(1, len(ambient_groups) // 5), replace=False))
    a_train, a_val = split_groups(ambient, ambient_held)
    banks = {"train": {"vtuad": v_train, "vtuad_ambient": a_train},
             "val": {"vtuad": v_val, "vtuad_ambient": a_val}}
    train_names = training_generators(args.simulator)
    val_names = validation_generators(args.simulator)
    prior = TargetPrior.named(args.prior)
    hard_config = HardBackgroundConfig(args.contaminant_ratio_min_db,
                                       args.contaminant_ratio_max_db,
                                       args.contaminant_envelope_probability)
    background_channel_config = ChannelConfig(**{
        **vars(BACKGROUND_CHANNEL_CONFIG),
        **{field: getattr(args, "background_channel_" + field) for field in (
            "tilt_min_db_decade", "tilt_max_db_decade", "corner_min_hz", "corner_max_hz",
            "low_cut_max_db_octave", "low_cut_cap_db", "ripple_sigma_min_db",
            "ripple_sigma_max_db", "ripple_cap_db")}})
    options = simulator_options(args.simulator)
    options.update(
        ambient_mode=args.ambient_mode or options["ambient_mode"],
        jitter_mode=args.jitter_mode or options["jitter_mode"],
        hard_background_probability=args.hard_background_probability,
        hard_background_config=hard_config,
        background_channel_probability=args.background_channel_probability,
        background_channel_config=background_channel_config,
    )
    data = {}
    for i, name in enumerate(val_names):
        data[name] = {}
        for part, count in (("train", args.n_train), ("val", args.n_val)):
            if part == "train" and name not in train_names:
                continue
            shared = part == "val"
            sim = generate(count, bg[part], banks[part]["vtuad"], prior,
                           seed=args.seed + 10000 if shared else training_seed(args.seed, i, args.data_seed),
                           generator_weights={name: 1.0}, source_banks=banks[part],
                           **{**options, "shared_draws": shared})
            data[name][part] = (select_features(window_features(sim["X_db"]),
                                                args.drop_static_features), sim["y"])
        print(f"features ready: {name}", flush=True)

    settings = {"simulator": args.simulator, "prior": args.prior, "prior_config": asdict(prior),
                "simulator_options": recorded_settings(options),
                "training_generators": train_names, "validation_generators": val_names,
                "drop_static_features": args.drop_static_features, "model_seed": args.model_seed,
                "data_seed": args.data_seed}
    params = lgb_params(args.model_seed)
    report = {**settings, "seed": args.seed, "n_train_per_generator": args.n_train,
              "n_val_per_generator": args.n_val, "heldout_sa_sites": args.holdout_sites,
              "heldout_vtuad_hulls": len(held), "heldout_ambient_clips": len(ambient_held),
              "validation_shared_draws": True, "validation_seed": args.seed + 10000,
              "rounds": ROUNDS, "hard_background_probability": args.hard_background_probability,
              "hard_background_config": vars(hard_config),
              "background_channel_probability": args.background_channel_probability,
              "background_channel_config": vars(background_channel_config),
              "drop_static_features": args.drop_static_features, "groups": {}}
    fold_predictions = {"settings": np.asarray(json.dumps(settings))}
    for fold in [*val_names, "all"]:
        training = [name for name in train_names if name != fold]
        validation = val_names if fold == "all" else [fold]
        f_train = pd.concat([data[name]["train"][0] for name in training], ignore_index=True)
        y_train = np.concatenate([data[name]["train"][1] for name in training])
        f_val = pd.concat([data[name]["val"][0] for name in validation], ignore_index=True)
        y_val = np.concatenate([data[name]["val"][1] for name in validation])
        model = lgb.train(params, lgb.Dataset(f_train, label=y_train), ROUNDS)
        detector = lgb.train({**params, "objective": "binary"},
                             lgb.Dataset(f_train, label=(y_train > 0).astype(int)), ROUNDS)
        pred = np.clip(model.predict(f_val), 0, 1)
        d_pred = detector.predict(f_val)
        centre = float(y_train.mean())
        fold_predictions[f"{fold}__y"] = y_val
        fold_predictions[f"{fold}__pred"] = pred
        fold_predictions[f"{fold}__centre"] = np.full(len(y_val), centre)
        fold_predictions[f"{fold}__detector"] = d_pred
        ambient_f, ambient_y = data["vtuad_ambient"]["val"]
        ambient_pred = detector.predict(ambient_f)
        report["groups"][fold] = {
            "score": leaderboard_score(y_val, pred),
            "constant_score": leaderboard_score(y_val, np.full(len(y_val), centre)),
            "detector_auc": auc(y_val > 0, d_pred),
            "detector_auc_by_share": auc_by_share(y_val, d_pred),
            "slope_k": slope(y_val, pred, centre),
            "ambient_only_auc": auc(ambient_y > 0, ambient_pred),
            "train_mean": centre, "n_train": len(y_train), "n_val": len(y_val),
        }
        print(f"trained: {fold}", flush=True)
    report["seconds"] = time.perf_counter() - started
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out.with_suffix(".npz"), **fold_predictions)
    report["fold_predictions_npz"] = str(args.out.with_suffix(".npz"))
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    sites_text = ", ".join(map(str, args.holdout_sites))
    title = (f"# LOGO validation v2 ({args.simulator}, {args.prior}, seed {args.seed}, "
             f"model seed {args.model_seed}, data seed {args.data_seed})")
    lines = [title, "",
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
