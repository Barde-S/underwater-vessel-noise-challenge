"""Shrinkage of predictions toward a centre fitted on our own validation data.

The slope k in ``centre + k * (pred - centre)`` is fitted on simulated
validation only (ruling D15.4). It is never fitted on Test or leaderboard
scores. k in [0, 1] interpolates between the constant centre (k = 0) and the
raw model prediction (k = 1).
"""

from __future__ import annotations

import numpy as np


def _fold_arrays(y, pred, centre):
    """Validate one ``(y, pred, centre)`` fold and return flat arrays."""
    y = np.asarray(y, dtype=float).ravel()
    pred = np.asarray(pred, dtype=float).ravel()
    centre = np.asarray(centre, dtype=float)
    if y.size == 0 or y.size != pred.size:
        raise ValueError("y and pred must be non-empty and the same shape")
    if centre.size not in (1, y.size):
        raise ValueError("centre must be a scalar or match y and pred")
    if not (np.isfinite(y).all() and np.isfinite(pred).all()
            and np.isfinite(centre).all()):
        raise ValueError("y, pred and centre must be finite")
    c = centre.reshape(-1)[0] if centre.size == 1 else centre.ravel()
    return y, pred, c


def fit_slope(y, pred, centre) -> float:
    """Least-squares slope of ``y ~ centre + k (pred - centre)``, clipped to [0, 1].

    ``centre`` may be a scalar or broadcastable to ``y`` and ``pred``.
    Raises ValueError on empty inputs, mismatched shapes, non-finite values,
    or a constant ``pred`` (the slope is then unidentified).
    """
    y, pred, c = _fold_arrays(y, pred, centre)
    if np.ptp(pred) == 0:
        # A constant prediction ranks nothing. Around a fixed centre it would still give a
        # "slope", but that slope only measures mean bias, so reject it explicitly.
        raise ValueError("pred is constant; the slope is unidentified")
    x = pred - c
    denom = float(np.sum(x * x))
    k = float(np.sum((y - c) * x) / denom)
    return float(np.clip(k, 0.0, 1.0))


def robust_slope(groups) -> float:
    """Smallest slope over validation groups.

    ``groups`` maps a group name to ``(y, pred, centre)`` triples, for example
    one entry per leave-one-generator-out validation group. The minimum is the
    conservative choice: it keeps the model close to the constant whenever any
    group says the predictions transfer poorly.
    """
    slopes = [fit_slope(y, pred, centre) for y, pred, centre in groups.values()]
    if not slopes:
        raise ValueError("groups must not be empty")
    return min(slopes)


def choose_k(folds, grid=None, criterion="worst_rmse"):
    """Pick the shrink slope k on our own validation.

    ``folds`` maps a fold name to ``(y, pred, centre)`` triples, for example
    one entry per leave-one-generator-out validation group. For every k in
    ``grid`` the shrunk predictions ``apply(pred, centre, k)`` are scored by
    RMSE in each fold. A constant ``pred`` is allowed here: the RMSE is
    still defined, unlike the slope.

    ``criterion`` selects the objective:

    - ``"worst_rmse"`` (default): k minimises the worst fold's RMSE. Default
      grid is 0.00 to 1.00 in steps of 0.05.
    - ``"regret"``: k minimises the worst fold's regret, that is
      ``RMSE_fold(k) - RMSE_fold(0)`` against the fold's own constant. Because
      every fold's regret is 0 at k = 0, the chosen k can never be worse than
      the constant on any fold, and a fold with a large absolute RMSE cannot
      dominate the choice. Default grid is 0.00 to 1.00 in steps of 0.02.

    Ties go to the smaller k in both modes. The returned dict has ``grid``,
    ``per_k`` (one row per grid point), ``criterion``, ``chosen_k``,
    ``fold_rmse`` (per-fold RMSE at the chosen k), ``fold_rmse_zero`` (per-fold
    RMSE at k = 0) and ``n_beats_constant`` (folds strictly better than their
    constant at the chosen k). ``"worst_rmse"`` rows add ``worst_rmse``,
    ``mean_rmse`` and ``fold_rmse`` per k, and the info dict adds ``worst_rmse``,
    ``worst_fold`` and ``mean_rmse``. ``"regret"`` rows add ``max_regret``,
    ``mean_regret`` and ``fold_regret`` per k, and the info dict adds
    ``max_regret``, ``mean_regret`` and ``regret_fold``.

    Fitted on our own validation only (ruling D15.4). Never pass Test
    predictions or leaderboard-derived quantities.
    """
    if criterion not in ("worst_rmse", "regret"):
        raise ValueError(f"unknown criterion {criterion!r}; "
                         "expected 'worst_rmse' or 'regret'")
    if not folds:
        raise ValueError("folds must not be empty")
    if grid is None:
        grid = np.linspace(0.0, 1.0, 51 if criterion == "regret" else 21)
    ks = np.asarray(grid, dtype=float).ravel()
    if ks.size == 0 or not np.isfinite(ks).all():
        raise ValueError("grid must be non-empty and finite")
    if np.any(ks < 0) or np.any(ks > 1):
        raise ValueError("grid values must be in [0, 1]")
    checked = {}
    for name, fold in folds.items():
        y, pred, centre = fold
        checked[name] = _fold_arrays(y, pred, centre)
    rmse0 = {name: float(np.sqrt(np.mean((y - apply(pred, centre, 0.0)) ** 2)))
             for name, (y, pred, centre) in checked.items()}

    rows = []
    for k in ks:
        fold_rmse = {}
        for name, (y, pred, centre) in checked.items():
            shrunk = apply(pred, centre, float(k))
            fold_rmse[name] = float(np.sqrt(np.mean((y - shrunk) ** 2)))
        if criterion == "worst_rmse":
            rows.append({"k": float(k), "worst_rmse": max(fold_rmse.values()),
                         "mean_rmse": float(np.mean(list(fold_rmse.values()))),
                         "fold_rmse": fold_rmse})
        else:
            fold_regret = {name: fold_rmse[name] - rmse0[name] for name in fold_rmse}
            rows.append({"k": float(k), "max_regret": max(fold_regret.values()),
                         "mean_regret": float(np.mean(list(fold_regret.values()))),
                         "fold_rmse": fold_rmse, "fold_regret": fold_regret})
    if criterion == "worst_rmse":
        best = min(rows, key=lambda row: (row["worst_rmse"], row["k"]))
        extra = {"worst_rmse": best["worst_rmse"],
                 "worst_fold": max(best["fold_rmse"], key=best["fold_rmse"].get),
                 "mean_rmse": best["mean_rmse"]}
    else:
        best = min(rows, key=lambda row: (row["max_regret"], row["k"]))
        extra = {"max_regret": best["max_regret"], "mean_regret": best["mean_regret"],
                 "regret_fold": max(best["fold_regret"], key=best["fold_regret"].get)}
    return float(best["k"]), {
        "grid": [float(k) for k in ks],
        "per_k": rows,
        "criterion": criterion,
        "chosen_k": float(best["k"]),
        "fold_rmse": best["fold_rmse"],
        "fold_rmse_zero": rmse0,
        "n_beats_constant": sum(1 for name, value in best["fold_rmse"].items()
                                if value < rmse0[name]),
        "n_folds": len(checked),
        **extra,
    }


def apply(pred, centre, k: float):
    """Return ``centre + k (pred - centre)`` clipped to [0, 1]."""
    pred = np.asarray(pred, dtype=float)
    centre = np.asarray(centre, dtype=float)
    result = centre + float(k) * (pred - centre)
    return np.clip(result, 0.0, 1.0)
