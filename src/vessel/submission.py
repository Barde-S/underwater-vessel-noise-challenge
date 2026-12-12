"""Write and validate submission files, and score predictions the way the leaderboard does.

Format source: docs/zindi_pages/evaluation.md and the starter notebook (cell 8).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["ID", "share_added_vessel", "score_added_vessel"]


def validate(submission: pd.DataFrame, sample: pd.DataFrame) -> None:
    """Raise ValueError if the submission would fail Zindi processing or break the rules."""
    if list(submission.columns) != COLUMNS:
        raise ValueError(f"columns must be exactly {COLUMNS}, got {list(submission.columns)}")
    ids = submission["ID"]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("IDs must be present and unique")
    if len(submission) != len(sample) or set(ids) != set(sample["ID"]):
        raise ValueError("IDs must match the sample submission exactly")
    values = submission[COLUMNS[1:]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("predictions must be finite")
    if ((values < 0) | (values > 1)).any():
        raise ValueError("predictions must be in [0, 1]")


def write(ids, share, score, sample_path: Path, out_path: Path) -> pd.DataFrame:
    """Build, validate and save a submission. Rows follow the sample order."""
    sample = pd.read_csv(sample_path, dtype={"ID": str})
    frame = pd.DataFrame({"ID": pd.Series(ids, dtype=str), COLUMNS[1]: share, COLUMNS[2]: score})
    frame = sample[["ID"]].merge(frame, on="ID", how="left")
    validate(frame, sample)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out_path, index=False)
    return frame


def leaderboard_score(y_true, y_pred) -> float:
    """1 - RMSE, as the leaderboard computes it."""
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    if y_true.shape != y_pred.shape or y_true.size == 0:
        raise ValueError("y_true and y_pred must be non-empty and the same shape")
    return 1.0 - float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def bootstrap_score(y_true, y_pred, n_public=450, n_boot=2000, seed=0) -> tuple[float, float, float]:
    """Score on random public-sized subsets: (mean, 2.5th, 97.5th percentile).

    This estimates how much the public leaderboard can move from sampling alone.
    """
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y_true), size=(n_boot, min(n_public, len(y_true))))
    scores = 1.0 - np.sqrt(np.mean((y_true[idx] - y_pred[idx]) ** 2, axis=1))
    return float(scores.mean()), float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
