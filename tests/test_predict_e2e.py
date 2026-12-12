"""End to end: model folders -> scripts/predict.py and scripts/blend.py predict -> submission CSV.

LightGBM runs only in subprocesses, so this test never loads it next to torch (T31). The expected
values come from the boosters directly, with the D26 order: clip each member, mix, shrink once.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'scripts'}", "PYTHONDONTWRITEBYTECODE": "1"}

BUILD = r'''
import json, sys
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from vessel.backgrounds import BAND_CENTRES
from vessel.features import window_features

root = Path(sys.argv[1]); rng = np.random.default_rng(0); n = 60
x = 80 + rng.normal(0, 5, (n, 15, 25)); x[:6, 0, :] = np.nan; x[6:9, 7, 3:9] = np.nan
cols = [f"m{m:02d}_TOL_{f:g}" for m in range(1, 16) for f in BAND_CENTRES]
test = pd.DataFrame(x.reshape(n, -1), columns=cols); test.insert(0, "ID", [f"ID_{i:03d}" for i in range(n)])
(root / "raw").mkdir(parents=True)
test.to_csv(root / "raw/Test.csv", index=False)
pd.DataFrame({"ID": test["ID"][::-1], "share_added_vessel": 0.0, "score_added_vessel": 0.0}).to_csv(
    root / "raw/sample_submission.csv", index=False)
feats = window_features(x)
y = feats.iloc[:, 0].rank(pct=True).to_numpy() * 1.6 - 0.3  # wide targets push raw predictions outside [0, 1]
params = {"objective": "regression", "min_data_in_leaf": 2, "verbose": -1, "seed": 0, "deterministic": True,
          "num_threads": 1}
expected = {"ID": test["ID"]}
for name, shift, columns in (("a", 0.0, list(feats.columns)), ("b", 0.1, list(feats.columns)),
                             ("c", 0.0, list(feats.columns[::2]))):
    d = root / "models" / name; d.mkdir(parents=True)
    f = feats[columns]
    share = lgb.train(params, lgb.Dataset(f, y + shift), 40)
    det = lgb.train({**params, "objective": "binary"}, lgb.Dataset(f, (y > 0.4).astype(int)), 10)
    share.save_model(str(d / "share.txt")); det.save_model(str(d / "detector.txt"))
    (d / "features.json").write_text(json.dumps(columns))
    (d / "shrink.json").write_text(json.dumps({"k": 0.3, "centre": 0.12}))
    expected[f"raw_{name}"] = share.predict(f)
    expected[f"det_{name}"] = det.predict(f)
(root / "models/blend").mkdir()
(root / "models/blend/blend.json").write_text(json.dumps(
    {"type": "blend", "rule": "D26", "members": [{"name": "a", "weight": 0.25}, {"name": "b", "weight": 0.75}],
     "k": 0.5}))
pd.DataFrame(expected).to_csv(root / "expected.csv", index=False)
'''


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    subprocess.run([sys.executable, "-c", BUILD, str(root)], check=True, env=ENV, cwd=ROOT)
    return root, pd.read_csv(root / "expected.csv", dtype={"ID": str}).set_index("ID")


def run(root: Path, *args: str) -> pd.DataFrame:
    out = root / f"out_{abs(hash(args))}.csv"
    subprocess.run([sys.executable, *args, "--out", str(out)], check=True, env={**ENV, "VESSEL_DATA_ROOT": str(root)},
                   cwd=ROOT, capture_output=True)
    frame = pd.read_csv(out, dtype={"ID": str})
    sample = pd.read_csv(root / "raw/sample_submission.csv", dtype={"ID": str})
    assert frame["ID"].tolist() == sample["ID"].tolist()  # rows follow the sample order, not Test order
    return frame.set_index("ID")


def shrink(pred, k=0.3, centre=0.12):
    return np.clip(centre + k * (pred - centre), 0, 1)


def test_fixture_has_raw_predictions_outside_the_unit_interval(built):
    _, exp = built
    assert (exp["raw_a"] < 0).any() and (exp["raw_a"] > 1).any()


def test_predict_clips_before_shrinkage(built):
    root, exp = built
    got = run(root, "scripts/predict.py", "--model", str(root / "models/a")).reindex(exp.index)
    want = shrink(np.clip(exp["raw_a"], 0, 1))
    np.testing.assert_allclose(got["share_added_vessel"], want, atol=1e-12)
    np.testing.assert_allclose(got["score_added_vessel"], np.clip(exp["det_a"], 0, 1), atol=1e-12)
    # The old order (shrink, then clip; tag sub-05) gives a different answer on this fixture.
    assert np.abs(np.clip(shrink(exp["raw_a"]), 0, 1) - want).max() > 1e-3


def test_predict_raw_skips_shrinkage(built):
    root, exp = built
    got = run(root, "scripts/predict.py", "--model", str(root / "models/a"), "--raw").reindex(exp.index)
    np.testing.assert_allclose(got["share_added_vessel"], np.clip(exp["raw_a"], 0, 1), atol=1e-12)


def test_predict_uses_the_feature_subset_in_features_json(built):
    root, exp = built
    got = run(root, "scripts/predict.py", "--model", str(root / "models/c")).reindex(exp.index)
    np.testing.assert_allclose(got["share_added_vessel"], shrink(np.clip(exp["raw_c"], 0, 1)), atol=1e-12)


def test_predict_fails_when_a_model_feature_is_missing(built, tmp_path):
    root, _ = built
    model = tmp_path / "model"
    model.mkdir()
    for name in ("share.txt", "detector.txt", "shrink.json"):
        (model / name).write_bytes((root / "models/a" / name).read_bytes())
    (model / "features.json").write_text(json.dumps(["not_a_feature"]))
    with pytest.raises(subprocess.CalledProcessError):
        run(root, "scripts/predict.py", "--model", str(model))


def test_blend_predict_clips_members_mixes_then_shrinks_once(built):
    root, exp = built
    got = run(root, "scripts/blend.py", "predict", "--blend", str(root / "models/blend")).reindex(exp.index)
    mixed = 0.25 * np.clip(exp["raw_a"], 0, 1) + 0.75 * np.clip(exp["raw_b"], 0, 1)
    np.testing.assert_allclose(got["share_added_vessel"], np.clip(0.12 + 0.5 * (mixed - 0.12), 0, 1), atol=1e-12)
    score = 0.25 * np.clip(exp["det_a"], 0, 1) + 0.75 * np.clip(exp["det_b"], 0, 1)
    np.testing.assert_allclose(got["score_added_vessel"], score, atol=1e-12)


def test_blend_predict_with_three_members_uses_every_weight(built):
    # D27: a side may hold several members; blend.json lists each with its share of the weight.
    root, exp = built
    folder = root / "models/blend3"
    folder.mkdir(exist_ok=True)
    weights = {"a": 0.5, "b": 0.3, "c": 0.2}
    (folder / "blend.json").write_text(json.dumps({"type": "blend", "rule": "D26/D27", "k": 0.4, "members": [
        {"name": n, "weight": w} for n, w in weights.items()]}))
    got = run(root, "scripts/blend.py", "predict", "--blend", str(folder)).reindex(exp.index)
    mixed = sum(w * np.clip(exp[f"raw_{n}"], 0, 1) for n, w in weights.items())
    np.testing.assert_allclose(got["share_added_vessel"], np.clip(0.12 + 0.4 * (mixed - 0.12), 0, 1), atol=1e-12)
    score = sum(w * np.clip(exp[f"det_{n}"], 0, 1) for n, w in weights.items())
    np.testing.assert_allclose(got["score_added_vessel"], score, atol=1e-12)


def test_blend_predict_refuses_weights_that_do_not_sum_to_one(built):
    root, _ = built
    folder = root / "models/blend_bad"
    folder.mkdir(exist_ok=True)
    (folder / "blend.json").write_text(json.dumps({"type": "blend", "k": 0.4, "members": [
        {"name": "a", "weight": 0.5}, {"name": "b", "weight": 0.4}]}))
    with pytest.raises(subprocess.CalledProcessError):
        run(root, "scripts/blend.py", "predict", "--blend", str(folder))


# ---- D28: pooled centres at prediction time ----

def pooled_folder(root: Path, name: str, centres: dict, weights: dict, rule="pooled") -> Path:
    """Copies of members a and b with their own shrink.json centres, and a blend that pools them."""
    import shutil
    for member, centre in centres.items():
        target = root / "models" / f"{name}_{member}"
        if not target.exists():
            shutil.copytree(root / "models" / member, target)
        (target / "shrink.json").write_text(json.dumps({"k": 0.3, "centre": centre}))
    folder = root / "models" / name
    folder.mkdir(exist_ok=True)
    blend = {"type": "blend", "rule": "D28", "k": 0.5, "centres": rule,
             "members": [{"name": f"{name}_{m}", "weight": w} for m, w in weights.items()]}
    (folder / "blend.json").write_text(json.dumps(blend))
    return folder


def test_blend_predict_pools_the_member_centres_with_their_weights(built):
    root, exp = built
    folder = pooled_folder(root, "pool", {"a": 0.10, "b": 0.106}, {"a": 0.25, "b": 0.75})
    got = run(root, "scripts/blend.py", "predict", "--blend", str(folder)).reindex(exp.index)
    mixed = 0.25 * np.clip(exp["raw_a"], 0, 1) + 0.75 * np.clip(exp["raw_b"], 0, 1)
    centre = 0.25 * 0.10 + 0.75 * 0.106
    np.testing.assert_allclose(got["share_added_vessel"], np.clip(centre + 0.5 * (mixed - centre), 0, 1), atol=1e-12)


@pytest.mark.parametrize("case", ["too far apart", "unpooled", "unknown rule"])
def test_blend_predict_refuses_centres_it_cannot_pool(built, case):
    root, _ = built
    centres, rule = {"too far apart": ({"a": 0.10, "b": 0.12}, "pooled"),
                     "unpooled": ({"a": 0.10, "b": 0.106}, "equal"),
                     "unknown rule": ({"a": 0.10, "b": 0.10}, "median")}[case]
    folder = pooled_folder(root, f"bad_{case.replace(' ', '_')}", centres, {"a": 0.5, "b": 0.5}, rule)
    with pytest.raises(subprocess.CalledProcessError):
        run(root, "scripts/blend.py", "predict", "--blend", str(folder))
