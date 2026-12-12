"""Check v5.1 shapes and pin v5 outputs from the pre-T26 simulator."""


import golden_outputs
import numpy as np
import pytest
from test_simulator_v3 import fixtures

import vessel.simulate as simulator
from vessel.grid import db_to_energy
from vessel.masks import MaskConfig
from vessel.passages import Passage, PassageBank
from vessel.simulate import TargetPrior, generate
from vessel.time_shapes import ShapeConfig, shape, spectrum_envelope, two_spectrum


class FixedDraws:
    def __init__(self, uniforms, innovations=None):
        self.uniforms = iter(uniforms)
        self.innovations = innovations

    def uniform(self, low, high):
        expected_low, expected_high, value = next(self.uniforms)
        assert (low, high) == pytest.approx((expected_low, expected_high))
        return value

    def normal(self, *, size):
        assert self.innovations.shape == size
        return self.innovations.copy()


def _stationary_field(innovations, sigma, band_rho, minute_rho):
    band_distance = np.abs(np.arange(25)[:, None] - np.arange(25))
    minute_distance = np.abs(np.arange(15)[:, None] - np.arange(15))
    bands = np.linalg.cholesky(band_rho**band_distance)
    minutes = np.linalg.cholesky(minute_rho**minute_distance)
    return sigma * (minutes @ innovations @ bands.T)


def test_v5_1_jitter_draws_new_ranges_and_filters_both_axes():
    innovations = np.random.default_rng(42).normal(size=(15, 25))
    clip = Passage(np.ones((1, 25)), "test", "unit-spectrum")
    cfg = ShapeConfig(exponent_min=20, exponent_max=20, width_min_min=6, width_max_min=6,
                      t0_min_min=7.5, t0_max_min=7.5)
    envelope = 1 / (1 + (np.arange(15) - 7)**2)
    settings = ((0.7, 0.65, 0.55), (1.9, 0.83, 0.78))
    draws = []
    for sigma, band_rho, minute_rho in settings:
        draws.extend([(20, 20, 20), (np.log(6), np.log(6), np.log(6)), (7.5, 7.5, 7.5),
                      (0.5, 2.0, sigma), (0.6, 0.85, band_rho), (0.5, 0.8, minute_rho)])
    rng = FixedDraws(draws, innovations)
    for sigma, band_rho, minute_rho in settings:
        energy = spectrum_envelope(rng, clip, cfg, jitter_mode="correlated_v5_1")
        residual = 10 * np.log10(energy / envelope[:, None])
        np.testing.assert_allclose(residual, _stationary_field(innovations, sigma, band_rho, minute_rho),
                                   rtol=0, atol=1e-12)
        assert np.linalg.matrix_rank(residual) == 15


@pytest.mark.parametrize("width,pad,t0,below_db", [(6, 3, 7.5, 7), (90, 15, 23.5, 17)])
def test_v5_1_two_spectrum_uses_ambient_mean_and_width_dependent_cpa(width, pad, t0, below_db):
    quiet_third = np.full(25, 5.0)
    loud_a = np.r_[np.full(12, 120.0), np.full(13, 70.0)]
    loud_b = loud_a * 2
    minutes = np.stack([quiet_third, loud_a, quiet_third, quiet_third, loud_b, quiet_third])
    steps = np.stack([minutes * 0.5, minutes * 1.5], axis=1).reshape(-1, 25)
    vessel = Passage(np.vstack([steps, np.full(25, 2000.0)]), "vtuad", "vessel", 30)
    ambient_energy = np.arange(1, 76, dtype=float).reshape(3, 25)
    ambient_energy[0, 0] = np.nan
    ambient = Passage(ambient_energy, "vtuad-background", "ambient", 30)
    rng = FixedDraws([(3, 20, below_db), (np.log(2), np.log(90), np.log(width)),
                      (-pad, 15 + pad, t0)])
    energy = two_spectrum(rng, vessel, ambient_passage=ambient)
    loud = (loud_a + loud_b) / 2
    quiet = np.nan_to_num(ambient_energy).mean(axis=0)
    quiet *= loud.sum() / quiet.sum() * 10**(-below_db / 10)
    h = 1 / (1 + ((np.arange(15) + 0.5 - t0) / (width / 6))**2)
    np.testing.assert_allclose(energy, (1 - h[:, None]) * quiet + h[:, None] * loud)
    if width == 6:
        np.testing.assert_array_equal(energy[7], loud)
        np.testing.assert_allclose(energy[4], 0.9 * quiet + 0.1 * loud)


def test_v5_1_ambient_drift_applies_to_full_clip_mean():
    source = np.arange(1, 1 + 61 * 25, dtype=float).reshape(61, 25)
    source[:, 0] = np.nan
    ambient = Passage(source, "vtuad-background", "ambient", 2)
    innovations = np.random.default_rng(43).normal(size=(15, 25))
    energy, metadata = shape(FixedDraws([(0.5, 1.5, 1.2)], innovations), ambient, "mean_flat_drift")
    drift = _stationary_field(innovations, 1.2, 0.8, 0.85)
    expected = np.nan_to_num(source).mean(axis=0)[None, :] * np.power(10, drift / 10)
    np.testing.assert_allclose(energy, expected, rtol=1e-12)
    assert metadata["crop_mode"] == "mean_flat_drift"


def test_v5_1_two_spectrum_samples_the_supplied_ambient_bank_and_preserves_masked_share(monkeypatch):
    sampler, vessel, _ = fixtures()
    ambient = PassageBank([Passage(np.roll(np.arange(1, 26)[None, :], i),
                                   "vtuad-background", f"ambient-{i}") for i in range(3)])
    channel = np.linspace(0.5, 2.0, 25)
    quiet_groups, raw, requested = [], [], []
    original_mix = simulator.mix

    def capture_shape(rng, passage, mode, *, ambient_passage, **kwargs):
        quiet_groups.append(ambient_passage.group)
        energy, metadata = shape(rng, passage, mode, ambient_passage=ambient_passage, **kwargs)
        raw.append(energy)
        return energy, metadata

    def capture_mix(background, added, mask, share):
        requested.append(share)
        return original_mix(background, added, mask, share)

    monkeypatch.setattr(simulator, "shape", capture_shape)
    monkeypatch.setattr(simulator, "mix", capture_mix)
    monkeypatch.setattr(simulator, "random_channel", lambda *_: channel)
    result = generate(12, sampler, vessel, TargetPrior(p0=0), MaskConfig(none_probability=0), seed=7,
                      generator_weights={"vtuad+two_spectrum": 1}, source_banks={"vtuad_ambient": ambient},
                      second_source_probability=0, two_spectrum_ambient=True, shared_draws=True)
    assert set(quiet_groups) == {clip.group for clip in ambient.passages}
    assert (~result["observed"]).any()
    np.testing.assert_allclose(result["y"], requested, atol=1e-9, rtol=0)
    meta = result["metadata"]
    for i, ref in enumerate(raw):
        observed = result["observed"][i]
        added = meta["gain"][i] * ref * channel[None, :]
        background = db_to_energy(sampler.X_db[int(meta["start"][i])])
        mixture = db_to_energy(result["X_db"][i])
        np.testing.assert_allclose(mixture[observed], (background + added)[observed], rtol=1e-12)


def test_v5_1_two_spectrum_requires_ambient_bank():
    sampler, vessel, _ = fixtures()
    with pytest.raises(ValueError, match="empty bank for vtuad_ambient"):
        generate(1, sampler, vessel, generator_weights={"vtuad+two_spectrum": 1},
                 source_banks={"vtuad_ambient": PassageBank()}, two_spectrum_ambient=True)


@pytest.mark.parametrize("shared,digest", [
    (False, "c4bad320ca2da4f359f93c81858bd2a7319dad50356e29de295d02dc0ea6547e"),
    (True, "f184016b0477f1c85e850469ceba9e127975722283db80fa4f6e687ed0ca241e"),
])
def test_v5_preset_matches_pre_t26_outputs(shared, digest, monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from logo_validation import simulator_options, validation_generators

    sampler, _, _ = fixtures()
    sampler.X_db += np.arange(15)[None, :, None] * 0.1
    sampler.X_db[0, 2] = np.nan
    energy = np.arange(1, 61 * 25 + 1, dtype=float).reshape(61, 25)
    vessel = PassageBank([Passage(energy, "vtuad", "hull", 2)])
    ambient = PassageBank([Passage(energy[::-1, ::-1] + 3, "vtuad-background", "ambient", 2)])
    # The digest froze these outputs on macOS arm64 before T26. Compare with the stored arrays within
    # float noise (golden_outputs.py), then check that the stored arrays, taken in the order the
    # current run produces them, still hash to the digest: same keys, same order, same frozen values.
    stored = golden_outputs.stored()
    expected = []
    for name in validation_generators("v5"):
        result = generate(8, sampler, vessel, TargetPrior.named("P_E"), seed=39,
                          generator_weights={name: 1}, source_banks={"vtuad_ambient": ambient},
                          **{**simulator_options("v5"), "shared_draws": shared})
        for key in ("X_db", "y", "s", "observed"):
            expected.append(stored[f"v5|{shared}|{name}|{key}"])
            golden_outputs.assert_matches(result[key], expected[-1], f"{name} {key}")
        for meta, values in result["metadata"].items():
            expected.append(stored[f"v5|{shared}|{name}|meta|{meta}"])
            golden_outputs.assert_matches(values, expected[-1], f"{name} metadata {meta}")
    assert golden_outputs.digest(expected) == digest
