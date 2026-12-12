import numpy as np
import pytest

from vessel.baselines import floor_excess_share
from vessel.grid import added_share, db_to_energy, energy_to_db


def test_steady_window_has_no_excess():
    x = np.full((1, 15, 25), 80.0)
    assert floor_excess_share(x)[0] == pytest.approx(0.0)


def test_short_passage_on_steady_background_is_recovered_exactly():
    background = db_to_energy(np.full((15, 25), 80.0))
    added = np.zeros((15, 25))
    added[5:8] = background[5:8] * 3.0  # three loud minutes, all bands
    x = energy_to_db(background + added)[None]
    assert floor_excess_share(x, 0.2)[0] == pytest.approx(added_share(added, background))


def test_missing_cells_are_ignored_not_treated_as_silence():
    x = np.full((1, 15, 25), 80.0)
    x[0, 7, :] = np.nan
    x[0, :, 3] = np.nan
    assert floor_excess_share(x)[0] == pytest.approx(0.0)


def test_missing_cells_are_left_out_of_the_denominator():
    background = db_to_energy(np.full((15, 25), 80.0))
    added = np.zeros((15, 25))
    added[5:8] = background[5:8] * 3.0
    mixture = background + added
    mixture[0, :] = np.nan
    mixture[:, 20:] = np.nan
    observed_background = np.where(np.isfinite(mixture), background, np.nan)
    expected = added_share(added, observed_background)
    assert floor_excess_share(energy_to_db(mixture)[None], 0.2)[0] == pytest.approx(expected)


def test_output_is_in_unit_interval_on_random_windows():
    rng = np.random.default_rng(0)
    x = rng.normal(90, 10, (200, 15, 25))
    x[rng.uniform(size=x.shape) < 0.2] = np.nan
    x[:, 0, 0] = 90.0  # keep each window non-empty
    share = floor_excess_share(x)
    assert np.all((share >= 0) & (share <= 1))


def test_invalid_inputs_are_rejected():
    with pytest.raises(ValueError):
        floor_excess_share(np.full((1, 15, 25), 80.0), quantile=1.5)
    with pytest.raises(ValueError):
        floor_excess_share(np.full((1, 15, 25), np.nan))
