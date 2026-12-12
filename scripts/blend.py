"""Blend members that share one prior and one validation protocol (D26, D27).

fit (no data needed; reads the members' validation v2 archives):
    python scripts/blend.py fit --member cnn_v5_PE=data/processed/logo_cnn_v5_P_E.npz \
        --member v5_E_vtuadk=data/processed/logo2_v5_P_E.npz --out blends/blend_cnn_gbm_v5_PE
Sides (D27): --side-a and --side-b each take one or more members; a side is the equal-weight mean
of its members, and the D26 grid chooses the weight between the two side means. With --side-a only,
the result is an equal-weight ensemble (w = 1) with k from the same regret rule.
Pooled centres (D28): with --pooled-centres, members may differ in training data, so their centres
may differ (by at most 0.01). A side uses the mean of its members' centres, a two-side blend uses
w * centre A + (1 - w) * centre B, and predict uses the member weights on the shrink.json centres.
predict (inference only; the blend folder sits next to the member model folders):
    VESSEL_DATA_ROOT=... python scripts/blend.py predict --blend models/blend_cnn_gbm_v5_PE --out sub.csv

Each member runs predict.py --raw in its own process, because LightGBM and PyTorch must not share one (T31).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from vessel.shrink import apply, choose_k
from vessel.submission import leaderboard_score, write

W_GRID = np.round(np.linspace(0.0, 1.0, 21), 2)
TOL = 1e-6
POOLED_TOL = 0.01  # D28: members trained on other draws of the same prior


def load_folds(path: Path) -> dict:
    """Fold name -> (y, clipped raw prediction, scalar centre) from a validation v2 archive."""
    with np.load(path, allow_pickle=False) as archive:
        names = [key[:-3] for key in archive.files if key.endswith("__y")]
        folds = {}
        for name in names:
            centre = np.ravel(archive[f"{name}__centre"]).astype(float)
            if np.ptp(centre) > TOL:
                raise ValueError(f"{path}: fold {name} has more than one centre")
            folds[name] = (archive[f"{name}__y"].astype(float),
                           np.clip(archive[f"{name}__pred"].astype(float), 0, 1), float(centre[0]))
    if not folds:
        raise ValueError(f"{path} holds no fold predictions")
    return folds


def check_members(members: dict, max_members: int = 2, pooled: bool = False) -> list[str]:
    """The members must have the same folds, targets and centres, so their predictions can be mixed.
    A blend mixes one or two sides (D26, D27); a side may average more members (max_members=None).
    With pooled centres (D28) the centres need only agree within POOLED_TOL."""
    if not members or (max_members is not None and len(members) > max_members):
        raise ValueError(f"a blend has one to {max_members} sides (D26, D27)")
    (name_a, a), *others = members.items()
    for name_b, b in others:
        _check_pair(name_a, a, name_b, b, pooled)
    return sorted(a)


def _check_pair(name_a: str, a: dict, name_b: str, b: dict, pooled: bool = False) -> None:
    if sorted(a) != sorted(b):
        raise ValueError(f"{name_a} and {name_b} have different folds")
    for fold in a:
        if a[fold][0].shape != b[fold][0].shape or np.max(np.abs(a[fold][0] - b[fold][0])) > TOL:
            raise ValueError(f"{name_a} and {name_b} have different targets in fold {fold}")
        if abs(a[fold][2] - b[fold][2]) > (POOLED_TOL if pooled else TOL):
            raise ValueError(f"{name_a} and {name_b} have different centres in fold {fold}")


def average(members: dict, pooled: bool = False) -> dict:
    """Equal-weight mean of members' (already clipped) fold predictions (D27 seed ensemble).
    Pooled (D28): the centre is the mean of the members' centres; otherwise the shared centre."""
    check_members(members, max_members=None, pooled=pooled)
    parts = list(members.values())
    return {fold: (y, np.mean([part[fold][1] for part in parts], axis=0),
                   float(np.mean([part[fold][2] for part in parts])) if pooled else centre)
            for fold, (y, _, centre) in parts[0].items()}


def mix(members: dict, w: float, pooled: bool = False) -> dict:
    """Fold name -> (y, w * first + (1 - w) * second, centre). One side alone is returned as it is.
    The centre is the first side's (they are equal), or w * first + (1 - w) * second when pooled (D28)."""
    sides = list(members.values())
    if len(sides) == 1:
        return dict(sides[0])
    a, b = sides
    return {fold: (a[fold][0], w * a[fold][1] + (1 - w) * b[fold][1],
                   w * a[fold][2] + (1 - w) * b[fold][2] if pooled else a[fold][2]) for fold in a}


def choose_blend(members: dict, w_grid=W_GRID, prefix: str = "vtuad", pooled: bool = False) -> dict:
    """D26: per w, k by regret over the VTUAD folds; best w by (max regret, mean regret, w)."""
    folds = check_members(members, pooled=pooled)
    used = [fold for fold in folds if fold.startswith(prefix)]
    if not used:
        raise ValueError("no VTUAD folds to choose the blend on")
    if len(members) == 1:
        w_grid = np.array([1.0])
    rows = []
    for w in w_grid:
        mixed = mix(members, float(w), pooled)
        k, info = choose_k({fold: mixed[fold] for fold in used}, criterion="regret")
        rows.append({"w": float(w), "k": float(k), "max_regret": float(info["max_regret"]),
                     "mean_regret": float(info["mean_regret"]), "regret_fold": info["regret_fold"]})
    best = min(rows, key=lambda r: (round(r["max_regret"], 12), round(r["mean_regret"], 12), r["w"]))
    mixed = mix(members, best["w"], pooled)
    scores = {}
    for fold, (y, pred, centre) in mixed.items():
        scores[fold] = {"score": leaderboard_score(y, apply(pred, centre, best["k"])),
                        "constant": leaderboard_score(y, np.full(len(y), centre)),
                        "raw_share_on_zero": float(pred[y == 0].mean()) if np.any(y == 0) else None,
                        "used_for_choice": fold in used}
    return {**best, "per_w": rows, "folds": scores, "folds_used": used}


def read_side(specs: list[str], sources: dict) -> dict:
    """Member name -> folds for one side, from --member/--side NAME=ARCHIVE specs."""
    side = {}
    for spec in specs:
        name, _, path = spec.partition("=")
        if not name or not path:
            raise SystemExit("use <model folder name>=<validation archive>")
        if name in sources:
            raise SystemExit(f"member {name} is given twice")
        side[name] = load_folds(Path(path))
        sources[name] = {"archive": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}
    return side


def fit(args) -> None:
    sources = {}
    if args.member:
        if args.side_a or args.side_b or len(args.member) != 2:
            raise SystemExit("use exactly two --member (D26), or --side-a [--side-b] (D27)")
        sides = [read_side([spec], sources) for spec in args.member]
    elif args.side_a:
        sides = [read_side(args.side_a, sources)] + ([read_side(args.side_b, sources)] if args.side_b else [])
    else:
        raise SystemExit("give --member twice or --side-a")
    pooled = bool(getattr(args, "pooled_centres", False))
    check_members({name: folds for side in sides for name, folds in side.items()}, max_members=None, pooled=pooled)
    labels = ["+".join(side) for side in sides]
    result = choose_blend({label: average(side, pooled) for label, side in zip(labels, sides, strict=True)},
                          pooled=pooled)
    side_weights = [result["w"], 1 - result["w"]][:len(sides)]
    members = [{"name": name, "weight": weight / len(side)}
               for side, weight in zip(sides, side_weights, strict=True) for name in side]
    blend = {"type": "blend", "rule": "D26" if args.member else "D26/D27", "members": members,
             "sides": [{"members": list(side), "weight": weight} for side, weight in zip(sides, side_weights, strict=True)],
             "k": result["k"], "w_grid": W_GRID.tolist(), "sources": sources, "selection": result}
    if pooled:
        blend["centres"] = "pooled"  # D28; absent means the D26 rule (equal centres)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "blend.json").write_text(json.dumps(blend, indent=2))
    print("; ".join(f"{label} {weight:.2f}" for label, weight in zip(labels, side_weights, strict=True))
          + f"; k {result['k']:.2f}; max regret {result['max_regret']:.5f} ({result['regret_fold']})")
    for fold, row in result["folds"].items():
        mark = "" if row["used_for_choice"] else "  (not used for the choice)"
        print(f"  {fold:24s} {row['score']:.4f}  constant {row['constant']:.4f}{mark}")


def member_predictions(model: Path) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "raw.csv"
        subprocess.run([sys.executable, str(Path(__file__).with_name("predict.py")), "--model", str(model),
                        "--out", str(out), "--raw"], check=True)
        return pd.read_csv(out, dtype={"ID": str})


def predict(args) -> None:
    blend = json.loads((args.blend / "blend.json").read_text())
    if blend.get("type") != "blend":
        raise ValueError("not a blend folder")
    rule = blend.get("centres", "equal")
    if rule not in ("equal", "pooled"):
        raise ValueError(f"unknown centre rule {rule!r}")
    root = args.blend.parent
    centres = {m["name"]: json.loads((root / m["name"] / "shrink.json").read_text())["centre"]
               for m in blend["members"]}
    if max(centres.values()) - min(centres.values()) > (POOLED_TOL if rule == "pooled" else TOL):
        raise ValueError(f"members have different training centres: {centres}")
    frames = [member_predictions(root / m["name"]) for m in blend["members"]]
    if any(not frames[0]["ID"].equals(frame["ID"]) for frame in frames[1:]):
        raise ValueError("members wrote different IDs")
    if abs(sum(m["weight"] for m in blend["members"]) - 1) > TOL:
        raise ValueError("member weights do not sum to 1")
    weights = [m["weight"] for m in blend["members"]]
    share = sum(w * f["share_added_vessel"].to_numpy() for w, f in zip(weights, frames, strict=True))
    score = sum(w * f["score_added_vessel"].to_numpy() for w, f in zip(weights, frames, strict=True))
    if rule == "pooled":
        centre = sum(m["weight"] * centres[m["name"]] for m in blend["members"])
    else:
        centre = next(iter(centres.values()))
    share = apply(share, centre, blend["k"])
    raw = Path(os.environ["VESSEL_DATA_ROOT"]) / "raw"
    frame = write(frames[0]["ID"], share, np.clip(score, 0, 1), raw / "sample_submission.csv", args.out)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    print(f"wrote {args.out} ({len(frame)} rows, sha256 {digest}); weights {weights}, k {blend['k']}, "
          f"centre {centre:.4f}; share mean {share.mean():.4f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p_fit = sub.add_parser("fit")
    p_fit.add_argument("--member", action="append", default=[])
    p_fit.add_argument("--side-a", action="append", default=[])
    p_fit.add_argument("--side-b", action="append", default=[])
    p_fit.add_argument("--out", type=Path, required=True)
    p_fit.add_argument("--pooled-centres", action="store_true",
                       help="members trained on different draws (D28): mix centres like predictions")
    p_pred = sub.add_parser("predict")
    p_pred.add_argument("--blend", type=Path, required=True)
    p_pred.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fit(args) if args.command == "fit" else predict(args)


if __name__ == "__main__":
    main()
