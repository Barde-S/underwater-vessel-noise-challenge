"""Tests for the real-data analysis (scripts/sa_analysis.py) and the held-out station test helpers.

LightGBM runs only in subprocesses here, so it never loads next to torch in the test process (T31).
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
from sa_analysis import (
    SHIP_BANDS,
    acoustic_baselines,
    build_windows,
    minute_energy,
    select_cases,
    select_days,
)
from station_holdout import cluster_bootstrap, recorder_groups

from vessel.backgrounds import BANDS

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'scripts'}", "PYTHONDONTWRITEBYTECODE": "1"}


def flat(level: float, n: int = 1) -> np.ndarray:
    return np.full((n, 15, 25), level, dtype=float)


def test_ship_bands_end_at_one_kilohertz():
    assert SHIP_BANDS == 16 and BANDS[SHIP_BANDS - 1] == "TOL_1000"


def test_baselines_of_a_flat_window():
    base = acoustic_baselines(flat(60.0)).iloc[0]
    assert base["level_db"] == pytest.approx(60 + 10 * np.log10(25))
    assert base["ship_band_db"] == pytest.approx(60 + 10 * np.log10(16))
    assert base["high_band_db"] == pytest.approx(60 + 10 * np.log10(9))
    assert base["excess_db"] == pytest.approx(0.0)
    assert base["floor_share"] == pytest.approx(0.0)


def test_excess_is_the_loudest_minute_above_the_window_median():
    x = flat(60.0)
    x[0, 4] += 10.0
    assert acoustic_baselines(x).iloc[0]["excess_db"] == pytest.approx(10.0)


def test_a_missing_minute_is_ignored_not_counted_as_silence():
    x = flat(60.0)
    x[0, 3] = np.nan
    assert np.isnan(minute_energy(x)[0, 3])
    base = acoustic_baselines(x).iloc[0]
    assert base["level_db"] == pytest.approx(60 + 10 * np.log10(25))
    assert base["excess_db"] == pytest.approx(0.0)


def test_profiles_of_a_window_with_one_loud_minute_and_one_missing_minute():
    from sa_analysis import window_profiles

    x = flat(60.0)
    x[0, 2] += 10.0
    x[0, 5] = np.nan
    prof = window_profiles(x).iloc[0]
    assert prof["m02"] == pytest.approx(70 + 10 * np.log10(25), abs=1e-4)
    assert prof["m00"] == pytest.approx(60 + 10 * np.log10(25), abs=1e-4)
    assert prof["s02"] == pytest.approx(70 + 10 * np.log10(16), abs=1e-4)
    assert prof["h02"] == pytest.approx(70 + 10 * np.log10(9), abs=1e-4)
    assert np.isnan(prof["h05"])
    assert np.isnan(prof["m05"]) and np.isnan(prof["s05"])
    # Band level is the energy mean over the 14 observed minutes: one at +10 dB, 13 at 0 dB.
    assert prof["b00"] == pytest.approx(60 + 10 * np.log10((10 + 13) / 14), abs=1e-4)


def test_a_weak_high_band_keeps_its_level():
    from sa_analysis import window_profiles

    x = flat(60.0)
    x[0, :, 16:] = -20.0  # 80 dB below the low bands: a subtraction from the total would lose it
    assert window_profiles(x).iloc[0]["h00"] == pytest.approx(-20 + 10 * np.log10(9), abs=1e-3)


def write_station(path: Path, site: str, recorders: dict[str, int], start="2022-01-01") -> None:
    frames = []
    for recorder, minutes in recorders.items():
        t = pd.date_range(start, periods=minutes, freq="60s")
        frame = pd.DataFrame({"site": site, "recorder": recorder, "t": t, "dur": 60.0})
        rng = np.random.default_rng(len(recorder) + minutes)
        for band in BANDS:
            frame[band] = 70 + rng.normal(0, 3, minutes)
        frames.append(frame)
    pd.concat(frames, ignore_index=True).to_parquet(path, index=False)


def test_build_windows_gives_non_overlapping_windows_with_unique_ids(tmp_path):
    write_station(tmp_path / "01_A.parquet", "1 A", {"r1": 45, "r2": 31})
    write_station(tmp_path / "09_B.parquet", "9 B", {"r1": 16})
    x, meta, counts = build_windows(sorted(tmp_path.glob("*.parquet")))
    assert x.shape == (3 + 2 + 1, 15, 25)
    assert meta["window_id"].is_unique
    assert meta["window_id"].iloc[0] == "01|r1|2022-01-01T00:00:00"
    assert counts["01_A"]["windows"] == 5 and counts["09_B"]["recorders"] == ["r1"]


def table_for_cases() -> pd.DataFrame:
    rows = []
    for site in (1, 2):
        for i in range(20):
            rows.append({"window_id": f"{site}-{i}", "site_id": site, "recorder": "r",
                         "start": pd.Timestamp("2022-01-01") + pd.Timedelta(minutes=15 * i),
                         "blend_score": (i * 7 % 20) / 20, "excess_db": float(i), "n_missing_minutes": i % 3})
    return pd.DataFrame(rows)


def test_case_rules_pick_the_declared_windows():
    table = table_for_cases()
    cases = select_cases(table)
    site1 = table[table["site_id"] == 1]
    top = cases[(cases["site_id"] == 1) & (cases["reason"] == "strongest detection")]
    assert top["row"].tolist() == [site1["blend_score"].idxmax()]
    loud = cases[(cases["site_id"] == 1) & (cases["reason"] == "loud event, low score")]
    picked = table.loc[loud["row"].iloc[0]]
    assert picked["blend_score"] <= site1["blend_score"].median()
    assert picked["excess_db"] == site1.loc[site1["blend_score"] <= site1["blend_score"].median(), "excess_db"].max()
    assert (cases["reason"] == "random").sum() == 4
    pd.testing.assert_frame_equal(cases, select_cases(table))  # fixed seed


def test_day_rules_need_enough_windows():
    table = table_for_cases()
    assert select_days(table).empty  # 20 windows per day is below the 80-window minimum
    long = pd.concat([table.assign(start=table["start"] + pd.Timedelta(minutes=15 * 20 * j),
                                   window_id=table["window_id"] + f"-{j}") for j in range(5)], ignore_index=True)
    days = select_days(long)
    assert set(days["site_id"]) == {1, 2} and (days["windows"] >= 80).all()


def test_recorder_groups_join_stations_that_share_a_recorder():
    meta = pd.DataFrame({"site_id": [1, 2, 6, 9, 10, 10, 13, 7, 3],
                         "recorder": ["a", "b", "b", "c", "c", "d", "d", "e", "f"]})
    assert recorder_groups(meta) == [[1], [2, 6], [3], [7], [9, 10, 13]]


def test_cluster_bootstrap_resamples_whole_clusters():
    clusters = np.array(["a", "a", "b", "b"])
    values = np.array([1.0, 1.0, 3.0, 3.0])
    low, high = cluster_bootstrap(clusters, lambda i: float(values[i].mean()), reps=200, seed=0)
    assert 1.0 <= low <= high <= 3.0
    # Each cluster is all-or-nothing, so a mean of exactly 2 needs one copy of each cluster.
    same = cluster_bootstrap(np.array(["a", "a"]), lambda i: float(values[:2][i].mean()), reps=50, seed=0)
    assert same == [1.0, 1.0]


BUILD = r'''
import json, sys
from pathlib import Path
import lightgbm as lgb, numpy as np, pandas as pd
from sa_analysis import build_windows
from vessel.backgrounds import BANDS
from vessel.features import window_features

root = Path(sys.argv[1]); acoustics = root / "processed/sa_acoustics/acoustics"; acoustics.mkdir(parents=True)
rng = np.random.default_rng(1)
for name, site, minutes in (("01_A", "1 A", 600), ("05_B", "5 B", 450)):
    t = pd.date_range("2023-03-01", periods=minutes, freq="60s")
    frame = pd.DataFrame({"site": site, "recorder": f"rec_{name}", "t": t, "dur": 60.0})
    for band in BANDS:
        frame[band] = 75 + rng.normal(0, 4, minutes)
    frame.to_parquet(acoustics / f"{name}.parquet", index=False)
x, meta, _ = build_windows(sorted(acoustics.glob("*.parquet")))
feats = window_features(x.astype(float))
y = feats.iloc[:, 0].rank(pct=True).to_numpy() * 1.6 - 0.3
params = {"objective": "regression", "min_data_in_leaf": 2, "verbose": -1, "seed": 0, "deterministic": True,
          "num_threads": 1}
expected = {"window_id": meta["window_id"]}
for name, shift, centre in (("a", 0.0, 0.12), ("b", 0.1, 0.12), ("c", 0.0, 0.2)):
    d = root / "models" / name; d.mkdir(parents=True)
    share = lgb.train(params, lgb.Dataset(feats, y + shift), 30)
    det = lgb.train({**params, "objective": "binary"}, lgb.Dataset(feats, (y > 0.4).astype(int)), 10)
    share.save_model(str(d / "share.txt")); det.save_model(str(d / "detector.txt"))
    (d / "features.json").write_text(json.dumps(list(feats.columns)))
    (d / "shrink.json").write_text(json.dumps({"k": 0.3, "centre": centre}))
    expected[f"raw_{name}"] = share.predict(feats)
    expected[f"det_{name}"] = det.predict(feats)
(root / "models/blend").mkdir()
(root / "models/blend/blend.json").write_text(json.dumps(
    {"type": "blend", "members": [{"name": "a", "weight": 0.25}, {"name": "b", "weight": 0.75}], "k": 0.5}))
pd.DataFrame(expected).to_parquet(root / "expected.parquet", index=False)
'''


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    root = tmp_path_factory.mktemp("sa")
    subprocess.run([sys.executable, "-c", BUILD, str(root)], check=True, env=ENV, cwd=ROOT)
    out = root / "out"
    env = {**ENV, "VESSEL_DATA_ROOT": str(root)}
    steps = [["windows"], *[["predict", "--model", str(root / "models" / m)] for m in "abc"],
             ["combine", "--blend", str(root / "models/blend"), "--model", str(root / "models/c")]]
    for step in steps:
        subprocess.run([sys.executable, "scripts/sa_analysis.py", step[0], "--out", str(out), *step[1:]],
                       check=True, env=env, cwd=ROOT, capture_output=True)
    exp = pd.read_parquet(root / "expected.parquet")
    return out, pd.read_parquet(out / "sa_windows.parquet"), exp


def test_pipeline_rows_follow_the_windows(pipeline):
    _, got, exp = pipeline
    assert got["window_id"].tolist() == exp["window_id"].tolist()


def test_pipeline_blend_matches_the_submission_rule(pipeline):
    _, got, exp = pipeline
    assert (exp["raw_a"] < 0).any() or (exp["raw_a"] > 1).any()  # the fixture exercises clipping
    mixed = 0.25 * np.clip(exp["raw_a"], 0, 1) + 0.75 * np.clip(exp["raw_b"], 0, 1)
    np.testing.assert_allclose(got["blend_share_raw"], mixed, atol=1e-12)
    np.testing.assert_allclose(got["blend_share"], np.clip(0.12 + 0.5 * (mixed - 0.12), 0, 1), atol=1e-12)
    score = 0.25 * np.clip(exp["det_a"], 0, 1) + 0.75 * np.clip(exp["det_b"], 0, 1)
    np.testing.assert_allclose(got["blend_score"], score, atol=1e-12)


def test_pipeline_single_model_uses_its_own_shrink_rule(pipeline):
    _, got, exp = pipeline
    np.testing.assert_allclose(got["c_share"], np.clip(0.2 + 0.3 * (np.clip(exp["raw_c"], 0, 1) - 0.2), 0, 1),
                               atol=1e-12)


def test_profiles_rows_match_the_window_table(pipeline):
    out, got, _ = pipeline
    root = out.parent
    subprocess.run([sys.executable, "scripts/sa_analysis.py", "profiles", "--out", str(root / "prof")], check=True,
                   env={**ENV, "VESSEL_DATA_ROOT": str(root)}, cwd=ROOT, capture_output=True)
    prof = pd.read_parquet(root / "prof/profiles.parquet")
    assert prof["window_id"].tolist() == got["window_id"].tolist()
    # The minute levels reproduce the window's received-energy level.
    minutes = 10 ** (prof[[f"m{i:02d}" for i in range(15)]].to_numpy(float) / 10)
    np.testing.assert_allclose(10 * np.log10(np.nanmean(minutes, axis=1)), got["level_db"], atol=1e-3)


def test_pipeline_keeps_only_small_outputs(pipeline):
    out, got, _ = pipeline
    assert sorted(p.name for p in out.iterdir()) == ["cases.csv", "cases.npz", "counts.json", "days.csv",
                                                     "sa_windows.parquet"]
    cases = pd.read_csv(out / "cases.csv")
    with np.load(out / "cases.npz") as arrays:
        assert arrays["x"].shape == (len(cases), 15, 25)
    counts = json.loads((out / "counts.json").read_text())
    assert sum(c["windows"] for c in counts.values()) == len(got)


def test_every_feature_has_exactly_one_family():
    import re

    from feature_importance import FAMILIES, family, summarise

    from vessel.features import window_features

    names = list(window_features(flat(60.0) + np.random.default_rng(0).normal(0, 1, (1, 15, 25))).columns)
    for name in names:
        assert sum(bool(re.match(p, name)) for _, p in FAMILIES) == 1, name
    result = summarise(names, [1.0] * len(names))
    assert sum(result["family_gain_share"].values()) == pytest.approx(1.0)
    assert result["per_band_gain_share_by_region"]["bands <= 1 kHz"] == pytest.approx(16 * 5 / len(names))
    assert family("b15_rise") == "per-band time variation (rise, range, std)"


def test_block_bootstrap_resamples_whole_days():
    from writeup_figures import block_mean_ci

    values = np.array([0.0, 0.0, 0.0, 1.0])
    blocks = np.array(["d1", "d1", "d1", "d2"])
    mean, low, high = block_mean_ci(values, blocks, reps=500, seed=0)
    assert mean == pytest.approx(0.25)
    # A day is kept or dropped whole: every resample is 0 (only d1), 1 (only d2) or 0.25 (both, any mix).
    assert low == pytest.approx(0.0) and high == pytest.approx(1.0)
    same = block_mean_ci(np.array([0.2, 0.4]), np.array(["d1", "d1"]), reps=50, seed=0)
    assert same == pytest.approx((0.3, 0.3, 0.3))


def test_window_groups_keep_spikes_out_of_both_comparison_groups():
    from writeup_figures import window_groups

    table = pd.DataFrame({"site_id": [1] * 100, "blend_share_raw": np.linspace(0, 1, 100),
                          "excess_db": [25.0 if i in (99, 10) else 3.0 for i in range(100)]})
    top, low, spike = window_groups(table)
    assert spike.sum() == 2 and not (top & spike).any() and not (low & spike).any()
    assert top.sum() == 1 and top[98]  # top 2% is rows 98 and 99; row 99 is a spike
    assert low.sum() == 49 and not low[10]
