"""T25: score the GBM when the added spectrum comes from HearMyShip, a recorder it has never seen.

Evaluation only (D27 item 5): HearMyShip sets no k, weight, prior or range, and no model trains on
it. The design was declared in DECISIONS.md (D27 addendum) before any result:

- Model: the validation v2 "all" fold GBM (share and detector) of simulator v5, prior P_E, model
  seed 0. It trains on the SA training sites (all but 1 and 7), the training VTUAD hulls and ambient
  clips, and every v5 training generator, with the same seeds and calls as logo_validation.py, so
  it is the model behind data/processed/logo2_v5_P_E.npz.
- Two paired arms on held-out sites 1 and 7, with the validation seed (seed + 10000) and shared
  draws: (a) vtuad+spectrum_envelope with the held-out VTUAD hulls; (b) hearmyship+spectrum_envelope
  with all HearMyShip spectra. Shared draws give both arms the same backgrounds, masks and target
  shares; only the added spectrum differs. Windows with a zero target are identical in both arms.
- k comes from the deployed GBM's shrink.json; the centre is the model's training mean.
- Per arm: scores (raw, shrunk, constant), detector AUC, a no-training baseline AUC (excess_db),
  slope k, mean raw share on zero and on positive windows. Paired differences (b - a) carry a 90%
  bootstrap interval that resamples whole background windows. HearMyShip is also broken down by
  vessel category.

Usage: VESSEL_DATA_ROOT=... python scripts/hearmyship_eval.py --table <hearmyship_bands.csv> \
    --shrink-from @models/v5_E_vtuadk --out out/hearmyship_eval.json
"""

from __future__ import annotations

import argparse
import hashlib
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
    auc_by_share,
    holdout_sites,
    lgb_params,
    load_backgrounds,
    simulator_options,
    slope,
    training_generators,
    validation_generators,
)
from sa_analysis import acoustic_baselines
from station_holdout import auc, cluster_bootstrap

from vessel.backgrounds import BackgroundSampler, split_sites
from vessel.features import window_features
from vessel.grid import energy_to_db
from vessel.hearmyship import category_of, load_bank
from vessel.passages import PassageBank, split_groups
from vessel.shrink import apply
from vessel.simulate import (
    EVALUATION_ONLY_SOURCES,
    GENERATORS,
    TARGET_PRIORS,
    TargetPrior,
    generate,
)
from vessel.submission import leaderboard_score
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds

ARMS = {"vtuad": "vtuad+spectrum_envelope", "hearmyship": "hearmyship+spectrum_envelope"}
LOW_BANDS = 9  # 31.6 Hz to 199.5 Hz


def check_training_generators(names) -> None:
    """D27 item 5: an evaluation-only source must never reach a training set."""
    bad = [name for name in names if GENERATORS[name].source in EVALUATION_ONLY_SOURCES]
    if bad:
        raise SystemExit(f"evaluation-only generators in the training list: {bad}")


def spectrum_profile(bank: PassageBank) -> dict:
    """Median relative spectrum (dB minus the passage's mean dB over bands) and low-band energy share."""
    spectra = np.stack([np.nan_to_num(p.energy, nan=0.0).mean(axis=0) for p in bank.passages])
    positive = spectra[(spectra > 0).all(axis=1)]
    level = energy_to_db(positive)
    relative = level - level.mean(axis=1, keepdims=True)
    low_share = positive[:, :LOW_BANDS].sum(axis=1) / positive.sum(axis=1)
    return {"passages": len(spectra), "used": len(positive),
            "median_relative_db": np.round(np.median(relative, axis=0), 2).tolist(),
            "low_band_energy_share_median": float(np.median(low_share)),
            "low_band_energy_share_q10_q90": np.percentile(low_share, [10, 90]).round(4).tolist()}


def arm_metrics(y, raw, shrunk, centre, detector, excess_db, clusters, reps, seed) -> dict:
    positive = y > 0
    constant = np.full(len(y), centre)
    gain = lambda i: leaderboard_score(y[i], shrunk[i]) - leaderboard_score(y[i], constant[i])
    return {
        "n": len(y), "positive_rate": float(positive.mean()),
        "score_raw": leaderboard_score(y, raw), "score_shrunk": leaderboard_score(y, shrunk),
        "score_constant": leaderboard_score(y, constant),
        "gain_shrunk_vs_constant": leaderboard_score(y, shrunk) - leaderboard_score(y, constant),
        "gain_ci90": cluster_bootstrap(clusters, gain, reps, seed),
        "auc_detector": auc(positive, detector),
        "auc_detector_ci90": cluster_bootstrap(clusters, lambda i: auc(positive[i], detector[i]), reps, seed),
        "auc_detector_by_share": auc_by_share(y, detector),
        "auc_excess_db": auc(positive, excess_db),
        "slope_k": slope(y, raw, centre),
        "raw_share_on_zero": float(raw[~positive].mean()) if (~positive).any() else None,
        "raw_share_on_positive": float(raw[positive].mean()) if positive.any() else None,
        "target_on_positive": float(y[positive].mean()) if positive.any() else None,
    }


def paired_differences(y, arms: dict, clusters, reps, seed) -> dict:
    """HearMyShip minus VTUAD on the same windows: shrunk score and detector AUC."""
    a, b = arms["vtuad"], arms["hearmyship"]
    positive = y > 0
    score = lambda arm, i: leaderboard_score(y[i], arm["shrunk"][i])
    area = lambda arm, i: auc(positive[i], arm["detector"][i])

    def auc_diff(i):
        first, second = area(a, i), area(b, i)
        return None if first is None or second is None else second - first

    every = np.arange(len(y))
    return {
        "score_shrunk": score(b, every) - score(a, every),
        "score_shrunk_ci90": cluster_bootstrap(clusters, lambda i: score(b, i) - score(a, i), reps, seed),
        "auc_detector": auc_diff(every),
        "auc_detector_ci90": cluster_bootstrap(clusters, auc_diff, reps, seed),
    }


def category_metrics(y, raw, shrunk, detector, categories) -> dict:
    """Positives of one category against all zero windows (the zero windows are the same in both arms)."""
    zero = y == 0
    rows = {}
    for category in sorted(set(categories[y > 0])):
        chosen = (y > 0) & (categories == category)
        keep = chosen | zero
        rows[category] = {
            "n_positive": int(chosen.sum()),
            "auc_detector": auc(chosen[keep], detector[keep]),
            "raw_share_on_positive": float(raw[chosen].mean()),
            "target_on_positive": float(y[chosen].mean()),
            "rmse_shrunk_on_positive": float(np.sqrt(np.mean((y[chosen] - shrunk[chosen]) ** 2))),
        }
    return rows


def vtuad_banks(root: Path, seed: int) -> dict:
    """The seeded hull and ambient-clip split of logo_validation.py (lines building `banks`)."""
    vt_dir = root / "processed/vtuad"
    vessel = load_vtuad(vt_dir, vt_dir / "metadata.csv")
    ambient = load_vtuad_backgrounds(vt_dir, vt_dir / "metadata.csv")
    hulls = sorted({p.group for p in vessel.passages})
    held = set(np.random.default_rng(seed).choice(hulls, size=max(1, len(hulls) // 5), replace=False))
    v_train, v_val = split_groups(vessel, held)
    ambient_groups = sorted({p.group for p in ambient.passages})
    ambient_held = set(np.random.default_rng(seed + 1).choice(
        ambient_groups, size=max(1, len(ambient_groups) // 5), replace=False))
    a_train, a_val = split_groups(ambient, ambient_held)
    return {"train": {"vtuad": v_train, "vtuad_ambient": a_train},
            "val": {"vtuad": v_val, "vtuad_ambient": a_val}}


def markdown(report: dict) -> str:
    arms, diff = report["arms"], report["paired_hearmyship_minus_vtuad"]
    fmt = lambda v: "n/a" if v is None else f"{v:.4f}"
    lines = [f"# HearMyShip test (T25): {report['simulator']}, {report['prior']}, k = {report['k']:.3f}", "",
             (f"Held-out SA sites {report['heldout_sa_sites']}; {report['n_val_per_arm']} windows per arm; "
              "same backgrounds, masks and targets in both arms."), "",
             ("| Arm | Shrunk | Constant | Gain (90% CI) | Detector AUC (90% CI) | excess_db AUC | Slope k | "
              "Raw on zero | Raw on positive |"), "|---|---:|---:|---|---|---:|---:|---:|---:|"]
    for name, row in arms.items():
        lo, hi = row["gain_ci90"]
        alo, ahi = row["auc_detector_ci90"]
        lines.append(f"| {name} | {fmt(row['score_shrunk'])} | {fmt(row['score_constant'])} | "
                     f"{fmt(row['gain_shrunk_vs_constant'])} ({fmt(lo)}, {fmt(hi)}) | "
                     f"{fmt(row['auc_detector'])} ({fmt(alo)}, {fmt(ahi)}) | {fmt(row['auc_excess_db'])} | "
                     f"{fmt(row['slope_k'])} | {fmt(row['raw_share_on_zero'])} | {fmt(row['raw_share_on_positive'])} |")
    lo, hi = diff["score_shrunk_ci90"]
    alo, ahi = diff["auc_detector_ci90"]
    lines += ["", (f"HearMyShip minus VTUAD: shrunk score {fmt(diff['score_shrunk'])} ({fmt(lo)}, {fmt(hi)}); "
                   f"detector AUC {fmt(diff['auc_detector'])} ({fmt(alo)}, {fmt(ahi)})."), "",
              ("| HearMyShip category | Positives | Detector AUC | Raw on positive | Target on positive | "
               "RMSE shrunk on positive |"), "|---|---:|---:|---:|---:|---:|"]
    for name, row in report["hearmyship_by_category"].items():
        lines.append(f"| {name} | {row['n_positive']} | {fmt(row['auc_detector'])} | "
                     f"{fmt(row['raw_share_on_positive'])} | {fmt(row['target_on_positive'])} | "
                     f"{fmt(row['rmse_shrunk_on_positive'])} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    import lightgbm as lgb  # imported here, as in logo_validation.py (T31)

    parser = argparse.ArgumentParser()
    parser.add_argument("--table", type=Path, required=True, help="hearmyship_bands.csv")
    parser.add_argument("--shrink-from", type=Path, required=True, help="model folder whose shrink.json gives k")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--simulator", choices=SIMULATOR_MODES, default="v5")
    parser.add_argument("--prior", choices=TARGET_PRIORS, default="P_E")
    parser.add_argument("--holdout-sites", type=holdout_sites, default="1,7")
    parser.add_argument("--n-train", type=int, default=8000, help="per training generator")
    parser.add_argument("--n-val", type=int, default=3000, help="per arm")
    parser.add_argument("--bootstrap", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.n_train < 1 or args.n_val < 1:
        parser.error("sample sizes must be positive")
    started = time.perf_counter()
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    k = float(json.loads((args.shrink_from / "shrink.json").read_text())["k"])
    hms = load_bank(args.table)
    x_bg, meta = load_backgrounds(root)
    split = split_sites(meta, args.holdout_sites)
    bg = {part: BackgroundSampler(x_bg[split == part], meta.loc[split == part].reset_index(drop=True), args.seed)
          for part in ("train", "val")}
    banks = vtuad_banks(root, args.seed)
    banks["val"]["hearmyship"] = hms
    train_names = training_generators(args.simulator)
    check_training_generators(train_names)
    val_names = validation_generators(args.simulator)
    options = simulator_options(args.simulator)
    prior = TargetPrior.named(args.prior)
    feats, ys = [], []
    for name in train_names:
        # Same seed as the training data of this generator in logo_validation.py.
        sim = generate(args.n_train, bg["train"], banks["train"]["vtuad"], prior,
                       seed=args.seed + val_names.index(name) * 101, generator_weights={name: 1.0},
                       source_banks=banks["train"], **{**options, "shared_draws": False})
        feats.append(window_features(sim["X_db"]))
        ys.append(sim["y"])
        print(f"training data ready: {name}", flush=True)
    f_train, y_train = pd.concat(feats, ignore_index=True), np.concatenate(ys)
    params = lgb_params(0)
    model = lgb.train(params, lgb.Dataset(f_train, label=y_train), ROUNDS)
    detector = lgb.train({**params, "objective": "binary"}, lgb.Dataset(f_train, label=(y_train > 0).astype(int)),
                         ROUNDS)
    centre = float(y_train.mean())
    outputs, arrays = {}, {}
    for arm, name in ARMS.items():
        sim = generate(args.n_val, bg["val"], banks["val"]["vtuad"], prior, seed=args.seed + 10000,
                       generator_weights={name: 1.0}, source_banks=banks["val"],
                       **{**options, "shared_draws": True})
        f_val = window_features(sim["X_db"])[list(f_train.columns)]
        raw = np.clip(model.predict(f_val), 0, 1)
        outputs[arm] = {"y": sim["y"], "raw": raw, "shrunk": apply(raw, centre, k),
                        "detector": detector.predict(f_val),
                        "excess_db": acoustic_baselines(sim["X_db"])["excess_db"].to_numpy(),
                        "clusters": np.char.add(sim["metadata"]["recorder"].astype(str),
                                                sim["metadata"]["start"].astype(str)),
                        "groups": sim["metadata"]["passage_group"].astype(str)}
        print(f"arm ready: {arm}", flush=True)
    a, b = outputs["vtuad"], outputs["hearmyship"]
    # Shared draws must give both arms the same windows and targets; stop if they do not.
    if not (np.array_equal(a["clusters"], b["clusters"]) and np.allclose(a["y"], b["y"], rtol=0, atol=1e-12)):
        raise SystemExit("the two arms do not share backgrounds and targets")
    y, clusters = a["y"], a["clusters"]
    categories = np.array([category_of(g) for g in b["groups"]])
    report = {"simulator": args.simulator, "prior": args.prior, "prior_config": asdict(prior), "k": k,
              "k_source": str(args.shrink_from / "shrink.json"), "centre": centre, "seed": args.seed,
              "validation_seed": args.seed + 10000, "heldout_sa_sites": list(args.holdout_sites),
              "n_train_per_generator": args.n_train, "n_train": len(y_train), "n_val_per_arm": args.n_val,
              "training_generators": list(train_names), "arm_generators": ARMS, "rounds": ROUNDS,
              "model_seed": 0, "table": str(args.table),
              "table_sha256": hashlib.sha256(args.table.read_bytes()).hexdigest(),
              "hearmyship_passages": len(hms.passages),
              "spectrum_profiles": {"vtuad_train_hulls": spectrum_profile(banks["train"]["vtuad"]),
                                    "vtuad_heldout_hulls": spectrum_profile(banks["val"]["vtuad"]),
                                    "hearmyship": spectrum_profile(hms)},
              "arms": {arm: arm_metrics(y, out["raw"], out["shrunk"], centre, out["detector"], out["excess_db"],
                                        clusters, args.bootstrap, args.seed) for arm, out in outputs.items()},
              "paired_hearmyship_minus_vtuad": paired_differences(y, outputs, clusters, args.bootstrap, args.seed),
              "hearmyship_by_category": category_metrics(y, b["raw"], b["shrunk"], b["detector"], categories)}
    report["seconds"] = time.perf_counter() - started
    for arm, out in outputs.items():
        arrays.update({f"{arm}__{key}": out[key] for key in ("raw", "shrunk", "detector", "excess_db")})
    arrays.update({"y": y, "clusters": clusters, "hearmyship__category": categories, "centre": np.asarray(centre),
                   "k": np.asarray(k)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(args.out.with_suffix(".npz"), **arrays)
    args.out.with_suffix(".md").write_text(markdown(report))
    print(markdown(report), flush=True)


if __name__ == "__main__":
    main()
