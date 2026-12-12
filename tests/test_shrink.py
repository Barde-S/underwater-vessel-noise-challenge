import numpy as np
import pytest

from vessel.shrink import apply, choose_k, fit_slope, robust_slope


def test_fit_slope_recovers_a_known_slope():
    rng = np.random.default_rng(0)
    pred = rng.uniform(0, 1, 500)
    y = np.clip(0.2 + 0.5 * (pred - 0.2) + rng.normal(0, 0.001, 500), 0, 1)
    assert fit_slope(y, pred, 0.2) == pytest.approx(0.5, abs=0.01)


def test_fit_slope_is_zero_for_uncorrelated_predictions():
    y = np.array([0.6, 0.4, 0.5, 0.5])
    # (y - centre) and (pred - centre) have zero covariance by construction.
    pred = np.array([0.6, 0.6, 0.4, 0.4])
    assert fit_slope(y, pred, 0.5) == pytest.approx(0.0, abs=1e-12)


def test_fit_slope_clips_to_unit_interval():
    y = np.array([0.0, 1.0, 0.0, 1.0])
    pred = np.array([0.2, 0.9, 0.3, 0.8])
    # Raw slope is above 1; the clip keeps it at 1.
    assert fit_slope(y, pred, 0.5) == 1.0
    # Anti-correlated predictions give a negative slope, clipped to 0.
    assert fit_slope(y, pred[::-1], 0.5) == 0.0


@pytest.mark.parametrize(
    "y,pred,centre",
    [
        ([], [0.1], 0.1),
        ([0.1], [0.1, 0.2], 0.1),
        ([np.nan, 0.2], [0.1, 0.2], 0.1),
        ([0.1, 0.2], [0.1, 0.2], np.nan),
        ([0.1, 0.2], [0.3, 0.3], 0.1),
        ([0.1, 0.2], [0.1, 0.2], [0.1, 0.2, 0.3]),
    ],
)
def test_fit_slope_rejects_invalid_input(y, pred, centre):
    with pytest.raises(ValueError):
        fit_slope(y, pred, centre)


def test_robust_slope_takes_the_minimum_over_groups():
    pred = np.linspace(0, 1, 50)
    y_good = pred  # slope 1
    y_bad = 0.5 + 0.1 * (pred - 0.5)  # slope 0.1
    groups = {"good": (y_good, pred, 0.5), "bad": (y_bad, pred, 0.5)}
    assert robust_slope(groups) == pytest.approx(0.1)


def test_robust_slope_rejects_empty_groups():
    with pytest.raises(ValueError):
        robust_slope({})


def test_apply_shrinks_toward_the_centre_and_clips():
    pred = np.array([0.0, 0.5, 1.0])
    shrunk = apply(pred, 0.4, 0.5)
    assert list(shrunk) == pytest.approx([0.2, 0.45, 0.7])
    # k = 1 returns the prediction; k = 0 returns the constant.
    assert list(apply(pred, 0.4, 1.0)) == list(pred)
    assert list(apply(pred, 0.4, 0.0)) == [0.4, 0.4, 0.4]
    # Out-of-range inputs are clipped to [0, 1].
    assert list(apply(np.array([-1.0, 2.0]), 0.5, 1.0)) == [0.0, 1.0]


def test_choose_k_finds_the_interior_worst_fold_optimum():
    # "good" fold: perfect predictions, RMSE = 0.4 * (1 - k), best at k = 1.
    # "bad" fold: predictions uncorrelated with y = 0.5, RMSE = 0.21 * k, best at k = 0.
    # The worst fold is minimised where 0.4 (1 - k) = 0.21 k, near k = 0.66;
    # on the 0.05 grid that is k = 0.65 (worst RMSE 0.14 vs 0.147 at k = 0.70).
    folds = {
        "good": (np.array([0.1, 0.9]), np.array([0.1, 0.9]), 0.5),
        "bad": (np.array([0.5, 0.5]), np.array([0.29, 0.71]), 0.5),
    }
    k, info = choose_k(folds)
    assert k == pytest.approx(0.65)
    assert 0.0 < k < 1.0
    assert info["worst_rmse"] == pytest.approx(0.14, abs=1e-9)
    assert info["worst_fold"] == "good"
    assert info["chosen_k"] == k
    assert len(info["per_k"]) == 21


def test_choose_k_tie_breaks_to_the_smaller_k():
    # A constant prediction equal to the centre shrinks to the centre for every k,
    # so every grid point ties and the smallest k wins, whatever the grid order.
    folds = {"flat": (np.array([0.0, 1.0]), np.array([0.5, 0.5]), 0.5)}
    k, info = choose_k(folds, grid=[0.8, 0.2, 0.5])
    assert k == pytest.approx(0.2)
    assert all(row["worst_rmse"] == pytest.approx(0.5) for row in info["per_k"])


def test_choose_k_returns_zero_for_anti_correlated_predictions():
    # y and pred are mirror images around the centre, so shrinking toward the
    # centre only helps at k = 0; any k > 0 moves predictions away from y.
    folds = {"anti": (np.array([0.0, 1.0]), np.array([1.0, 0.0]), 0.5)}
    k, _ = choose_k(folds)
    assert k == 0.0


def test_choose_k_uses_the_worst_fold_not_the_mean():
    # "easy" fold: perfect predictions with rms deviation 0.3, so RMSE = 0.3 (1 - k).
    # "noisy" fold: constant y, predictions with rms deviation 0.1, so RMSE = 0.1 k.
    # The worst fold is minimised at k = 0.75 where both equal 0.075. The mean
    # RMSE keeps falling until k = 1 (0.05), so a mean rule would pick k = 1.
    folds = {
        "easy": (np.array([0.2, 0.8]), np.array([0.2, 0.8]), 0.5),
        "noisy": (np.array([0.5, 0.5]), np.array([0.4, 0.6]), 0.5),
    }
    k, info = choose_k(folds)
    assert k == pytest.approx(0.75)
    assert info["worst_rmse"] == pytest.approx(0.075, abs=1e-12)
    per_k = {row["k"]: row for row in info["per_k"]}
    assert per_k[1.0]["mean_rmse"] < info["mean_rmse"]


def test_choose_k_default_grid_covers_unit_interval():
    folds = {"f": (np.array([0.2, 0.8]), np.array([0.3, 0.7]), 0.5)}
    _, info = choose_k(folds)
    assert info["grid"] == pytest.approx([i * 0.05 for i in range(21)])
    assert info["grid"][0] == 0.0 and info["grid"][-1] == 1.0


@pytest.mark.parametrize(
    "folds,grid",
    [
        ({}, None),
        ({"f": ([], [0.1], 0.1)}, None),
        ({"f": ([0.1, 0.2], [0.1], 0.1)}, None),
        ({"f": ([np.nan, 0.2], [0.1, 0.2], 0.1)}, None),
        ({"f": ([0.1, 0.2], [0.1, 0.2], [0.1, 0.2, 0.3])}, None),
        ({"f": ([0.1, 0.2], [0.1, 0.2], 0.1)}, []),
        ({"f": ([0.1, 0.2], [0.1, 0.2], 0.1)}, [np.nan]),
        ({"f": ([0.1, 0.2], [0.1, 0.2], 0.1)}, [-0.1, 0.5]),
        ({"f": ([0.1, 0.2], [0.1, 0.2], 0.1)}, [1.1]),
    ],
)
def test_choose_k_rejects_invalid_input(folds, grid):
    with pytest.raises(ValueError):
        choose_k(folds, grid=grid)


def test_choose_k_regret_is_zero_at_k_zero():
    # Every fold's regret is RMSE(k) - RMSE(0), so the k = 0 row is exactly 0.
    folds = {"f": (np.array([0.2, 0.8]), np.array([0.3, 0.7]), 0.5)}
    _, info = choose_k(folds, criterion="regret")
    assert info["criterion"] == "regret"
    assert info["grid"] == pytest.approx([i * 0.02 for i in range(51)])
    row0 = next(row for row in info["per_k"] if row["k"] == 0.0)
    assert row0["max_regret"] == pytest.approx(0.0, abs=1e-12)
    assert row0["fold_regret"]["f"] == pytest.approx(0.0, abs=1e-12)


def test_choose_k_regret_picks_an_interior_k():
    # "perfect": y = pred, so RMSE(k) = 0.4 (1 - k) and regret = -0.4 k.
    # "weak": predictions overstate the spread; RMSE(k) = |0.05 - 0.2 k| and
    # regret = |0.05 - 0.2 k| - 0.05. The worst regret is minimised where the
    # two curves cross near k = 0.25; on the 0.02 grid k = 0.24 and 0.26 tie
    # at -0.048 and the tie goes to the smaller k.
    folds = {
        "perfect": (np.array([0.1, 0.9]), np.array([0.1, 0.9]), 0.5),
        "weak": (np.array([0.45, 0.55]), np.array([0.3, 0.7]), 0.5),
    }
    k, info = choose_k(folds, criterion="regret")
    assert k == pytest.approx(0.24)
    assert 0.0 < k < 1.0
    assert info["max_regret"] == pytest.approx(-0.048, abs=1e-12)
    assert info["regret_fold"] == "weak"
    assert info["n_beats_constant"] == 2
    assert info["fold_rmse_zero"]["perfect"] == pytest.approx(0.4)
    assert info["fold_rmse_zero"]["weak"] == pytest.approx(0.05)
    assert info["fold_rmse"]["perfect"] == pytest.approx(0.4 * 0.76)
    assert info["fold_rmse"]["weak"] == pytest.approx(0.002)


def test_choose_k_regret_is_not_dominated_by_fold_difficulty():
    # The "hard" fold has ten times the RMSE scale of the "easy" fold.
    # worst_rmse follows the hard fold's absolute RMSE and picks k = 0.8;
    # regret normalises each fold against its own constant and picks k = 0.24.
    folds = {
        "hard": (np.array([0.0, 1.0]), np.array([0.0, 1.0]), 0.5),
        "easy": (np.array([0.45, 0.55]), np.array([0.3, 0.7]), 0.5),
    }
    k_worst, _ = choose_k(folds)
    k_regret, info = choose_k(folds, criterion="regret")
    assert k_worst == pytest.approx(0.8)
    assert k_regret == pytest.approx(0.24)
    assert info["n_beats_constant"] == 2


def test_choose_k_rejects_unknown_criterion():
    folds = {"f": (np.array([0.2, 0.8]), np.array([0.3, 0.7]), 0.5)}
    with pytest.raises(ValueError):
        choose_k(folds, criterion="mean_rmse")


def test_choose_k_regret_tie_breaks_to_the_smaller_k():
    # Predictions equal to the centre give every fold the same RMSE for every
    # k, so every grid point has max regret 0 and the smallest k wins,
    # whatever the grid order.
    folds = {"flat": (np.array([0.0, 1.0]), np.array([0.5, 0.5]), 0.5)}
    k, info = choose_k(folds, grid=[0.8, 0.0, 0.4], criterion="regret")
    assert k == 0.0
    assert all(row["max_regret"] == pytest.approx(0.0) for row in info["per_k"])
    assert info["n_beats_constant"] == 0
