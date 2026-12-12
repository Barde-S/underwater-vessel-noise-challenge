import numpy as np
import pytest

from vessel.audio_bands import BAND_CENTRES, minute_band_power, segment_band_power

FS = 32000


def _tone(freq, amplitude, seconds, fs=FS):
    t = np.arange(int(seconds * fs)) / fs
    return amplitude * np.sin(2 * np.pi * freq * t)


def test_band_centres_match_test_columns():
    assert BAND_CENTRES[0] == pytest.approx(31.62, abs=0.01)
    assert BAND_CENTRES[15] == pytest.approx(1000.0)
    assert BAND_CENTRES[-1] == pytest.approx(7943.3, abs=0.1)


def test_tone_power_lands_in_its_band_with_mean_square_level():
    # A sine of amplitude a has mean-square a^2 / 2. A Hann window spreads it over a few bins,
    # all inside the 1 kHz band.
    power = minute_band_power(segment_band_power(_tone(1000.0, 0.5, 60), FS))
    assert power.shape == (1, 25)
    assert power[0, 15] == pytest.approx(0.125, rel=1e-3)
    others = np.delete(power[0], 15)
    assert np.nanmax(others) < 1e-6 * power[0, 15]


def test_white_noise_power_scales_with_bandwidth():
    rng = np.random.default_rng(0)
    sigma = 0.1
    power = minute_band_power(segment_band_power(rng.normal(0, sigma, FS * 60), FS))[0]
    # One-sided PSD of white noise is 2 sigma^2 / fs, so band power is about that times the width.
    width = BAND_CENTRES * (10**0.05 - 10**-0.05)
    expected = 2 * sigma**2 / FS * width
    # Narrow low bands hold few bins, so allow more error there.
    assert power[10:] == pytest.approx(expected[10:], rel=0.1)
    assert power[0] == pytest.approx(expected[0], rel=0.5)


def test_power_is_averaged_linearly_not_in_db():
    loud = _tone(1000.0, 1.0, 30)
    quiet = _tone(1000.0, 0.0, 30)
    power = minute_band_power(segment_band_power(np.concatenate([loud, quiet]), FS))
    # Linear mean of 0.5 (first half) and 0 (second half) is 0.25. A mean of dB would be -inf.
    assert power[0, 15] == pytest.approx(0.25, rel=1e-3)


def test_bands_above_nyquist_are_nan_not_zero():
    power = segment_band_power(_tone(1000.0, 0.5, 4, fs=12000), 12000)
    assert np.isnan(power[:, -1]).all()  # 7943 Hz band edge 8913 Hz is above 6 kHz
    assert np.isfinite(power[:, 15]).all()


def test_incomplete_minute_and_segment_are_dropped():
    seg = segment_band_power(_tone(1000.0, 0.5, 125.5), FS)
    assert seg.shape[0] == 62
    assert minute_band_power(seg).shape[0] == 2


@pytest.mark.parametrize("bad", [np.zeros((2, 10)), np.array([0.0, np.nan] * FS)])
def test_invalid_audio_is_rejected(bad):
    with pytest.raises(ValueError):
        segment_band_power(bad, FS)


def test_too_short_inputs_are_rejected():
    with pytest.raises(ValueError):
        segment_band_power(np.zeros(FS), FS)
    with pytest.raises(ValueError):
        minute_band_power(np.ones((29, 25)))
