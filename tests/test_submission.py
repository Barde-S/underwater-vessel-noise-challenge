import numpy as np
import pandas as pd
import pytest

from vessel.submission import (
    COLUMNS,
    bootstrap_score,
    leaderboard_score,
    validate,
    write,
)


@pytest.fixture
def sample(tmp_path):
    frame = pd.DataFrame({"ID": ["a", "b", "c"], COLUMNS[1]: 0.0, COLUMNS[2]: 0.0})
    path = tmp_path / "sample.csv"
    frame.to_csv(path, index=False)
    return path, frame


def _sub(ids=("a", "b", "c"), share=(0.1, 0.2, 0.3), score=(0.5, 0.5, 0.5)):
    return pd.DataFrame({"ID": list(ids), COLUMNS[1]: list(share), COLUMNS[2]: list(score)})


def test_valid_submission_passes(sample):
    validate(_sub(), sample[1])


@pytest.mark.parametrize(
    "bad",
    [
        _sub(share=(0.1, np.nan, 0.3)),
        _sub(share=(0.1, np.inf, 0.3)),
        _sub(share=(0.1, 1.01, 0.3)),
        _sub(score=(-0.01, 0.5, 0.5)),
        _sub(ids=("a", "a", "c")),
        _sub(ids=("a", "b", "x")),
        _sub(ids=("a", "b"), share=(0.1, 0.2), score=(0.5, 0.5)),
        _sub()[["ID", COLUMNS[2], COLUMNS[1]]],
    ],
)
def test_invalid_submissions_are_rejected(sample, bad):
    with pytest.raises(ValueError):
        validate(bad, sample[1])


def test_write_follows_sample_order_and_rejects_missing_ids(sample, tmp_path):
    path, _ = sample
    out = tmp_path / "sub.csv"
    frame = write(["c", "a", "b"], [0.3, 0.1, 0.2], [0.5, 0.5, 0.5], path, out)
    assert list(frame["ID"]) == ["a", "b", "c"]
    assert list(frame[COLUMNS[1]]) == [0.1, 0.2, 0.3]
    assert pd.read_csv(out).columns.tolist() == COLUMNS
    with pytest.raises(ValueError):
        write(["a", "b"], [0.1, 0.2], [0.5, 0.5], path, tmp_path / "bad.csv")


def test_leaderboard_score_matches_the_organiser_baseline_arithmetic():
    # A constant 0.1 against targets with mean m and variance v scores 1 - sqrt(v + (m - 0.1)^2).
    y = np.array([0.0, 0.2, 0.4, 0.0])
    expected = 1 - np.sqrt(np.var(y) + (np.mean(y) - 0.1) ** 2)
    assert leaderboard_score(y, np.full(4, 0.1)) == pytest.approx(expected)
    assert leaderboard_score(y, y) == 1.0


def test_bootstrap_interval_contains_the_full_score_and_is_seeded():
    rng = np.random.default_rng(1)
    y = rng.uniform(0, 1, 1500)
    pred = np.clip(y + rng.normal(0, 0.1, 1500), 0, 1)
    mean, low, high = bootstrap_score(y, pred)
    assert low < leaderboard_score(y, pred) < high
    assert bootstrap_score(y, pred) == (mean, low, high)
