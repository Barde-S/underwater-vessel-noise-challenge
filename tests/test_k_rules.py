import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from train_v3 import choose_logo_k


def _folds():
    rng = np.random.default_rng(0)
    y = rng.beta(1, 3, 4000) * (rng.random(4000) < 0.5)
    good = np.clip(y + rng.normal(0, 0.05, y.size), 0, 1)
    useless = rng.permutation(good) + 0.1
    return {"vtuad+place": (y, good, 0.125), "vtuad_ambient": (y, good, 0.125),
            "parametric": (y, useless, 0.125)}


def test_regret_all_is_held_back_by_the_useless_fold():
    k_all, name, info = choose_logo_k(_folds(), "regret_all")
    k_vtuad, name_v, _ = choose_logo_k(_folds(), "regret_vtuad")
    assert name == "regret_all" and name_v == "regret_vtuad"
    assert k_all < 0.2 < k_vtuad
    assert info["n_folds"] == 3


def test_fixed_rule_returns_the_declared_value_and_scores_all_folds():
    k, name, info = choose_logo_k(_folds(), "fixed", 0.2)
    assert (k, name) == (0.2, "fixed")
    assert info["n_folds"] == 3 and info["n_beats_constant"] == 2


@pytest.mark.parametrize("rule,fixed", [("fixed", None), ("fixed", 1.5), ("other", None)])
def test_invalid_rules_are_rejected(rule, fixed):
    with pytest.raises(ValueError):
        choose_logo_k(_folds(), rule, fixed)


def test_vtuad_rule_needs_vtuad_folds():
    folds = {"parametric": _folds()["parametric"]}
    with pytest.raises(ValueError):
        choose_logo_k(folds, "regret_vtuad")


@pytest.mark.parametrize("rule,fixed", [("regret_all", None), ("regret_vtuad", None), ("fixed", 0.2)])
def test_every_rule_reports_the_fold_that_limits_it(rule, fixed):
    # Regression: the regret criterion names this fold "regret_fold", not "worst_fold";
    # train_v3.py crashed after training because it read only "worst_fold".
    _, _, info = choose_logo_k(_folds(), rule, fixed)
    assert info.get("regret_fold", info.get("worst_fold")) in _folds()
    assert {"n_beats_constant", "n_folds"} <= set(info)
