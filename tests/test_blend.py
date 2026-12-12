"""Blend rule D26: weights and k from our own validation folds only."""

from __future__ import annotations

import json

import numpy as np
import pytest
from blend import W_GRID, check_members, choose_blend, load_folds, mix

from vessel.shrink import apply, choose_k

FOLDS = ("vtuad+place", "vtuad_ambient", "parametric")


def member(rng, y, noise, centre=0.1):
    return {f: (y[f], np.clip(y[f] + rng.normal(0, noise, len(y[f])), 0, 1), centre) for f in FOLDS}


def targets(rng, n=400):
    return {f: np.where(rng.random(n) < 0.6, 0.0, rng.beta(1, 3, n)) for f in FOLDS}


def test_a_perfect_member_takes_all_the_weight():
    rng = np.random.default_rng(0)
    y = targets(rng)
    result = choose_blend({"good": member(rng, y, 0.0), "bad": member(rng, y, 0.3)})
    assert result["w"] == 1.0 and result["k"] == 1.0
    swapped = choose_blend({"bad": member(rng, y, 0.3), "good": member(rng, y, 0.0)})
    assert swapped["w"] == 0.0


def test_two_equal_members_blend_better_than_either_alone():
    rng = np.random.default_rng(1)
    y = targets(rng, 2000)
    a, b = member(rng, y, 0.15), member(rng, y, 0.15)
    result = choose_blend({"a": a, "b": b})
    assert 0.3 <= result["w"] <= 0.7
    rows = {row["w"]: row for row in result["per_w"]}
    assert rows[result["w"]]["max_regret"] < min(rows[0.0]["max_regret"], rows[1.0]["max_regret"])


def test_only_vtuad_folds_drive_the_choice():
    rng = np.random.default_rng(2)
    y = targets(rng)
    a, b = member(rng, y, 0.0), member(rng, y, 0.3)
    # Make member a useless on the parametric fold only; the choice must ignore that fold.
    a["parametric"] = (y["parametric"], rng.random(len(y["parametric"])), 0.1)
    result = choose_blend({"a": a, "b": b})
    assert result["w"] == 1.0
    assert result["folds"]["parametric"]["used_for_choice"] is False
    assert result["folds_used"] == ["vtuad+place", "vtuad_ambient"]


def test_k_at_each_weight_is_choose_k_on_the_mixed_vtuad_folds():
    rng = np.random.default_rng(3)
    y = targets(rng)
    members = {"a": member(rng, y, 0.1), "b": member(rng, y, 0.2)}
    result = choose_blend(members)
    for row in result["per_w"][::5]:
        mixed = mix(members, row["w"])
        k, _ = choose_k({f: mixed[f] for f in ("vtuad+place", "vtuad_ambient")}, criterion="regret")
        assert row["k"] == pytest.approx(k)
    mixed = mix(members, result["w"])
    y0, pred, centre = mixed["vtuad+place"]
    expected = 1 - np.sqrt(np.mean((apply(pred, centre, result["k"]) - y0) ** 2))
    assert result["folds"]["vtuad+place"]["score"] == pytest.approx(expected)


def test_identical_members_tie_and_the_smallest_weight_wins():
    rng = np.random.default_rng(4)
    y = targets(rng)
    a = member(rng, y, 0.1)
    assert choose_blend({"a": a, "b": a})["w"] == 0.0


@pytest.mark.parametrize("change", ["folds", "targets", "centre", "count"])
def test_members_that_cannot_be_mixed_are_rejected(change):
    rng = np.random.default_rng(5)
    y = targets(rng)
    a, b = member(rng, y, 0.1), member(rng, y, 0.1)
    members = {"a": a, "b": b}
    if change == "folds":
        del b["parametric"]
    elif change == "targets":
        b["vtuad+place"] = (b["vtuad+place"][0] + 0.01, b["vtuad+place"][1], 0.1)
    elif change == "centre":
        b["vtuad_ambient"] = (*b["vtuad_ambient"][:2], 0.2)
    else:
        members["c"] = a
    with pytest.raises(ValueError):
        check_members(members)


def test_load_folds_clips_predictions_and_reads_one_centre(tmp_path):
    path = tmp_path / "logo.npz"
    np.savez(path, settings=np.asarray(json.dumps({})), **{
        "vtuad+place__y": np.array([0.0, 0.5]), "vtuad+place__pred": np.array([-0.2, 1.3]),
        "vtuad+place__centre": np.array([0.1, 0.1]), "vtuad+place__detector": np.array([0.2, 0.9])})
    folds = load_folds(path)
    np.testing.assert_array_equal(folds["vtuad+place"][1], [0.0, 1.0])
    assert folds["vtuad+place"][2] == pytest.approx(0.1)
    np.savez(path, x__y=np.zeros(2), x__pred=np.zeros(2), x__centre=np.array([0.1, 0.2]))
    with pytest.raises(ValueError, match="more than one centre"):
        load_folds(path)


def test_weight_grid_is_the_declared_one():
    assert W_GRID[0] == 0.0 and W_GRID[-1] == 1.0 and len(W_GRID) == 21


# ---- D27: sides with several members, and the one-sided seed ensemble ----

def save_archive(path, folds):
    arrays = {}
    for fold, (y, pred, centre) in folds.items():
        arrays[f"{fold}__y"], arrays[f"{fold}__pred"] = y, pred
        arrays[f"{fold}__centre"] = np.full(len(y), centre)
    np.savez(path, settings=np.asarray(json.dumps({})), **arrays)
    return path


def test_average_is_the_equal_weight_mean_and_checks_members():
    from blend import average
    rng = np.random.default_rng(6)
    y = targets(rng)
    parts = {f"s{i}": member(rng, y, 0.2) for i in range(3)}
    mean = average(parts)
    for fold in FOLDS:
        np.testing.assert_allclose(mean[fold][1], np.mean([p[fold][1] for p in parts.values()], axis=0))
        assert mean[fold][2] == 0.1 and mean[fold][0] is y[fold]
    parts["s2"] = {**parts["s2"], "parametric": (y["parametric"] + 0.01, parts["s2"]["parametric"][1], 0.1)}
    with pytest.raises(ValueError, match="different targets"):
        average(parts)


def test_one_side_is_an_ensemble_with_w_one_and_the_regret_k():
    rng = np.random.default_rng(7)
    y = targets(rng)
    a = member(rng, y, 0.15)
    result = choose_blend({"a": a})
    assert result["w"] == 1.0 and [row["w"] for row in result["per_w"]] == [1.0]
    k, _ = choose_k({f: a[f] for f in ("vtuad+place", "vtuad_ambient")}, criterion="regret")
    assert result["k"] == pytest.approx(k)


def fit_args(out, member=(), side_a=(), side_b=()):
    import argparse
    return argparse.Namespace(member=list(member), side_a=list(side_a), side_b=list(side_b), out=out)


def test_fit_with_sides_flattens_members_and_matches_choose_blend(tmp_path):
    from blend import average, fit
    rng = np.random.default_rng(8)
    y = targets(rng, 1000)
    cnn, g0, g1 = member(rng, y, 0.15), member(rng, y, 0.2), member(rng, y, 0.2)
    paths = {name: save_archive(tmp_path / f"{name}.npz", f) for name, f in (("cnn", cnn), ("g0", g0), ("g1", g1))}
    fit(fit_args(tmp_path / "two", side_a=[f"cnn={paths['cnn']}"], side_b=[f"g0={paths['g0']}", f"g1={paths['g1']}"]))
    blend = json.loads((tmp_path / "two/blend.json").read_text())
    expected = choose_blend({"cnn": load_folds(paths["cnn"]), "g0+g1": average(
        {"g0": load_folds(paths["g0"]), "g1": load_folds(paths["g1"])})})
    w = expected["w"]
    assert 0 < w < 1
    assert blend["members"] == [{"name": "cnn", "weight": w}, {"name": "g0", "weight": (1 - w) / 2},
                                {"name": "g1", "weight": (1 - w) / 2}]
    assert blend["k"] == pytest.approx(expected["k"]) and blend["rule"] == "D26/D27"
    fit(fit_args(tmp_path / "ens", side_a=[f"g0={paths['g0']}", f"g1={paths['g1']}"]))
    ens = json.loads((tmp_path / "ens/blend.json").read_text())
    assert ens["members"] == [{"name": "g0", "weight": 0.5}, {"name": "g1", "weight": 0.5}]
    assert ens["selection"]["w"] == 1.0


def test_fit_with_two_members_keeps_the_d26_result(tmp_path):
    from blend import fit
    rng = np.random.default_rng(9)
    y = targets(rng, 1000)
    a, b = member(rng, y, 0.1), member(rng, y, 0.2)
    pa, pb = save_archive(tmp_path / "a.npz", a), save_archive(tmp_path / "b.npz", b)
    fit(fit_args(tmp_path / "d26", member=[f"a={pa}", f"b={pb}"]))
    blend = json.loads((tmp_path / "d26/blend.json").read_text())
    expected = choose_blend({"a": load_folds(pa), "b": load_folds(pb)})
    assert blend["members"] == [{"name": "a", "weight": expected["w"]}, {"name": "b", "weight": 1 - expected["w"]}]
    assert blend["k"] == expected["k"] and blend["rule"] == "D26"


@pytest.mark.parametrize("bad", ["mixed flags", "three members", "duplicate", "nothing"])
def test_fit_refuses_ambiguous_input(tmp_path, bad):
    from blend import fit
    rng = np.random.default_rng(10)
    y = targets(rng)
    p = save_archive(tmp_path / "a.npz", member(rng, y, 0.1))
    args = {"mixed flags": fit_args(tmp_path / "o", member=[f"a={p}", f"b={p}"], side_a=[f"c={p}"]),
            "three members": fit_args(tmp_path / "o", member=[f"a={p}", f"b={p}", f"c={p}"]),
            "duplicate": fit_args(tmp_path / "o", side_a=[f"a={p}"], side_b=[f"a={p}"]),
            "nothing": fit_args(tmp_path / "o")}[bad]
    with pytest.raises(SystemExit):
        fit(args)


# ---- D28: pooled centres for members trained on different simulated draws ----

def shifted(folds, centre):
    return {fold: (y, pred, centre) for fold, (y, pred, _) in folds.items()}


def test_pooled_average_and_mix_use_the_mean_centres():
    from blend import average
    rng = np.random.default_rng(11)
    y = targets(rng)
    a, b = shifted(member(rng, y, 0.2), 0.100), shifted(member(rng, y, 0.2), 0.104)
    with pytest.raises(ValueError, match="different centres"):
        average({"a": a, "b": b})  # the D26 rule is unchanged without the flag
    pooled = average({"a": a, "b": b}, pooled=True)
    for fold in FOLDS:
        assert pooled[fold][2] == pytest.approx(0.102)
        np.testing.assert_allclose(pooled[fold][1], (a[fold][1] + b[fold][1]) / 2)
    mixed = mix({"a": a, "b": b}, 0.25, pooled=True)
    for fold in FOLDS:
        assert mixed[fold][2] == pytest.approx(0.25 * 0.100 + 0.75 * 0.104)
    assert mix({"a": a, "b": b}, 0.25)[FOLDS[0]][2] == 0.100  # unpooled keeps the first centre


def test_pooled_centres_must_still_agree_within_one_percent():
    from blend import POOLED_TOL, average
    rng = np.random.default_rng(12)
    y = targets(rng)
    a, b = shifted(member(rng, y, 0.2), 0.10), shifted(member(rng, y, 0.2), 0.10 + POOLED_TOL * 1.5)
    with pytest.raises(ValueError, match="different centres"):
        average({"a": a, "b": b}, pooled=True)
    a["parametric"] = (a["parametric"][0] + 0.01, *a["parametric"][1:])
    with pytest.raises(ValueError, match="different targets"):
        check_members({"a": a, "b": shifted(b, 0.10)}, pooled=True)


def test_pooled_choice_is_choose_k_on_the_pooled_folds():
    from blend import average
    rng = np.random.default_rng(13)
    y = targets(rng)
    parts = {f"d{i}": shifted(member(rng, y, 0.2), 0.10 + 0.002 * i) for i in range(3)}
    pooled = average(parts, pooled=True)
    result = choose_blend({"ens": pooled}, pooled=True)
    used = {f: pooled[f] for f in ("vtuad+place", "vtuad_ambient")}
    k, _ = choose_k(used, criterion="regret")
    assert result["w"] == 1.0 and result["k"] == pytest.approx(k)
    fold = result["folds"]["vtuad+place"]
    assert fold["score"] == pytest.approx(
        1 - np.sqrt(np.mean((y["vtuad+place"] - apply(pooled["vtuad+place"][1], 0.102, k)) ** 2)))


def test_fit_with_pooled_centres_records_the_rule(tmp_path):
    from blend import average, fit
    rng = np.random.default_rng(14)
    y = targets(rng, 1000)
    cnn = member(rng, y, 0.15)
    g = [shifted(member(rng, y, 0.2), 0.10 + 0.003 * i) for i in range(3)]
    paths = {name: save_archive(tmp_path / f"{name}.npz", f) for name, f in
             (("cnn", cnn), ("g0", g[0]), ("g1", g[1]), ("g2", g[2]))}
    side_b = [f"g{i}={paths[f'g{i}']}" for i in range(3)]
    with pytest.raises(ValueError, match="different centres"):
        fit(fit_args(tmp_path / "plain", side_a=[f"cnn={paths['cnn']}"], side_b=side_b))
    args = fit_args(tmp_path / "pooled", side_a=[f"cnn={paths['cnn']}"], side_b=side_b)
    args.pooled_centres = True
    fit(args)
    blend = json.loads((tmp_path / "pooled/blend.json").read_text())
    assert blend["centres"] == "pooled"
    expected = choose_blend({"cnn": load_folds(paths["cnn"]), "g0+g1+g2": average(
        {f"g{i}": load_folds(paths[f"g{i}"]) for i in range(3)}, pooled=True)}, pooled=True)
    assert blend["k"] == pytest.approx(expected["k"]) and blend["selection"]["w"] == expected["w"]
    assert sum(m["weight"] for m in blend["members"]) == pytest.approx(1.0)
    fit(fit_args(tmp_path / "same", side_a=[f"cnn={paths['cnn']}"], side_b=[f"g0={paths['g0']}"]))
    assert "centres" not in json.loads((tmp_path / "same/blend.json").read_text())  # D26/D27 output unchanged


def test_pooled_two_side_choice_uses_the_mixed_centre_at_every_weight():
    # Independent of choose_blend: mix predictions and centres by hand, then choose_k.
    rng = np.random.default_rng(15)
    y = targets(rng, 1000)
    a, b = shifted(member(rng, y, 0.15), 0.100), shifted(member(rng, y, 0.25), 0.108)
    result = choose_blend({"a": a, "b": b}, pooled=True)
    used = ("vtuad+place", "vtuad_ambient")
    for row in result["per_w"]:
        w = row["w"]
        folds = {f: (y[f], w * a[f][1] + (1 - w) * b[f][1], w * a[f][2] + (1 - w) * b[f][2]) for f in used}
        k, info = choose_k(folds, criterion="regret")
        assert row["k"] == pytest.approx(k) and row["max_regret"] == pytest.approx(info["max_regret"])
    w, k = result["w"], result["k"]
    centre = w * 0.100 + (1 - w) * 0.108
    pred = w * a["parametric"][1] + (1 - w) * b["parametric"][1]
    assert result["folds"]["parametric"]["score"] == pytest.approx(
        1 - np.sqrt(np.mean((y["parametric"] - apply(pred, centre, k)) ** 2)))
    assert result["folds"]["parametric"]["constant"] == pytest.approx(
        1 - np.sqrt(np.mean((y["parametric"] - centre) ** 2)))
