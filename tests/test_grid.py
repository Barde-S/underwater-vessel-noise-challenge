import numpy as np
import pandas as pd
import pytest

from vessel.grid import (
    N_BANDS,
    N_MINUTES,
    added_share,
    db_to_energy,
    energy_to_db,
    frame_to_grid,
    parse_feature_columns,
)

BANDS = [round(10 ** (n / 10), 1) for n in range(15, 40)]


def _columns(bands=BANDS, minutes=range(1, 16)):
    return [f"m{m:02d}_TOL_{b:g}" for m in minutes for b in bands]


def test_evaluation_page_example():
    # evaluation.md: 2 units added in a mixture of 10 units gives 0.20.
    added = np.zeros((N_MINUTES, N_BANDS))
    background = np.full((N_MINUTES, N_BANDS), 8.0 / (N_MINUTES * N_BANDS))
    added[0, 0] = 2.0
    assert added_share(added, background) == pytest.approx(0.20)


def test_no_addition_gives_zero():
    background = np.ones((2, N_MINUTES, N_BANDS))
    assert np.array_equal(added_share(np.zeros_like(background), background), [0.0, 0.0])


def test_missing_cells_are_excluded_not_silence():
    background = np.ones((N_MINUTES, N_BANDS))
    added = np.zeros((N_MINUTES, N_BANDS))
    added[0, 0] = 1000.0
    background[0, 0] = np.nan  # this cell is missing, so its added energy must not count
    assert added_share(added, background) == pytest.approx(0.0)


def test_energy_is_summed_linearly_not_in_db():
    # Two equal sources in one cell: share is 0.5, and the level rises by about 3 dB.
    background = np.full((N_MINUTES, N_BANDS), np.nan)
    background[3, 4] = db_to_energy(100.0)
    added = np.zeros_like(background)
    added[3, 4] = db_to_energy(100.0)
    assert added_share(added, background) == pytest.approx(0.5)
    assert energy_to_db(added[3, 4] + background[3, 4]) == pytest.approx(103.0103, abs=1e-3)


def test_window_without_observed_cells_is_an_error():
    background = np.full((N_MINUTES, N_BANDS), np.nan)
    with pytest.raises(ValueError):
        added_share(np.zeros_like(background), background)


def test_negative_added_energy_is_an_error():
    with pytest.raises(ValueError):
        added_share(-np.ones((N_MINUTES, N_BANDS)), np.ones((N_MINUTES, N_BANDS)))


def test_db_round_trip_keeps_nan():
    levels = np.array([60.0, np.nan, 120.5])
    back = energy_to_db(db_to_energy(levels))
    assert np.isnan(back[1])
    assert back[[0, 2]] == pytest.approx([60.0, 120.5])


def test_columns_are_ordered_by_minute_then_band_even_if_shuffled():
    cols = _columns()
    rng = np.random.default_rng(0)
    shuffled = list(rng.permutation(cols))
    ordered, bands = parse_feature_columns(["ID", *shuffled])
    assert ordered == cols
    assert bands[0] == pytest.approx(31.6) and bands[-1] == pytest.approx(7943.3)


def test_incomplete_grid_is_rejected():
    with pytest.raises(ValueError):
        parse_feature_columns(_columns()[:-1])
    with pytest.raises(ValueError):
        parse_feature_columns(_columns(minutes=range(1, 15)))


def test_frame_to_grid_places_each_value_in_its_cell():
    cols = _columns()
    row = np.arange(len(cols), dtype=float)
    frame = pd.DataFrame([row], columns=cols).assign(ID="x")
    grid, _ = frame_to_grid(frame)
    assert grid.shape == (1, N_MINUTES, N_BANDS)
    assert grid[0, 2, 5] == row[2 * N_BANDS + 5]
