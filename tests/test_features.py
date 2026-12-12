import numpy as np
import pytest

from vessel.features import window_features


def _windows(n=40, seed=0, missing=0.15):
    rng = np.random.default_rng(seed)
    x = rng.normal(90, 6, (n, 15, 25))
    x[:, 4:7, :12] += 15  # a loud low-frequency event in some minutes
    x[rng.uniform(size=x.shape) < missing] = np.nan
    x[:, 0, 0] = 90.0
    return x


def test_one_row_per_window_and_no_infinite_values():
    f = window_features(_windows())
    assert len(f) == 40
    values = f.to_numpy(float)
    assert not np.isinf(values).any()


def test_features_do_not_change_with_a_calibration_offset():
    x = _windows()
    a = window_features(x)
    b = window_features(x + 17.3)
    np.testing.assert_allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True)


def test_missing_cells_do_not_act_like_silence():
    x = _windows(missing=0.0)
    y = x.copy()
    y[:, 10, :] = np.nan
    fx, fy = window_features(x), window_features(y)
    assert (fy["missing_minutes"] == 1).all()
    # The range of a subset can never exceed the range of the full set. If a missing cell were
    # read as silence (0 dB or -inf), the range would jump instead.
    for band in ("b00", "b12", "b24"):
        assert (fy[f"{band}_range"] <= fx[f"{band}_range"] + 1e-9).all()


def test_a_blank_minute_does_not_flip_the_time_features():
    # Regression (found in diagnosis D-R1): a fully blank minute entered trend_corr as
    # log10(1e-30) = -30, flipping a clean upward trend from +1.0 to -0.42.
    x = np.full((1, 15, 25), 80.0) + np.linspace(0, 3, 15)[None, :, None]
    full = window_features(x)
    for minute in (0, 7, 14):
        y = x.copy()
        y[0, minute, :] = np.nan
        f = window_features(y)
        assert f["trend_corr"][0] > 0.99
        assert f["minute_share_rank14"][0] > 0.03  # no fake zero-energy minute
        assert f["peak_minute"][0] == (13 if minute == 14 else 14)
    assert full["trend_corr"][0] == pytest.approx(1.0)


def test_a_half_blank_minute_is_not_mistaken_for_the_quietest():
    x = np.full((1, 15, 25), 80.0)
    x[0, 9, :] = 75.0  # the truly quietest minute
    x[0, 3, 12:] = np.nan  # half the bands missing in an ordinary minute
    f = window_features(x)
    assert f["slope_quiet"][0] == pytest.approx(window_features(np.where(np.arange(15)[None, :, None] == 3, 80.0, x))["slope_quiet"][0])
    # The smallest share is the truly quiet minute, about 5 dB (x 0.316) below the next one.
    # Without the fill, the half-blank minute would hold about half the energy and rank last.
    ranked = f.filter(like="minute_share_rank").to_numpy()[0]
    assert 0.30 < ranked[-1] / ranked[-2] < 0.34


def test_a_louder_event_raises_the_excess_features():
    base = np.full((1, 15, 25), 80.0)
    weak, strong = base.copy(), base.copy()
    weak[0, 6:8] += 3
    strong[0, 6:8] += 15
    fw, fs = window_features(weak), window_features(strong)
    assert fs["floor_excess_q20"][0] > fw["floor_excess_q20"][0] > 0
    assert fs["top1_share"][0] > fw["top1_share"][0]


def test_invalid_shapes_and_empty_windows_are_rejected():
    with pytest.raises(ValueError):
        window_features(np.zeros((2, 15, 24)))
    with pytest.raises(ValueError):
        window_features(np.full((1, 15, 25), np.nan))
