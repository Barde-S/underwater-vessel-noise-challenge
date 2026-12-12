"""Simulator v5 checks with known source powers and paired validation draws."""

import numpy as np
import pytest
from test_simulator_v3 import fixtures

import vessel.simulate as simulator
from vessel.channel import ChannelConfig
from vessel.grid import db_to_energy
from vessel.masks import MaskConfig
from vessel.passages import Passage, PassageBank
from vessel.simulate import GENERATORS, TargetPrior, generate
from vessel.time_shapes import ShapeConfig, shape, spectrum_envelope, two_spectrum


def test_two_spectrum_recovers_loud_state_and_half_width():
    quiet_a = np.array([1, 4, *([1] * 23)])
    quiet_b = np.array([3, 6, *([1] * 23)])
    loud_a = np.array([10, 2, *([12] * 23)])
    loud_b = np.array([14, 4, *([14] * 23)])
    minutes = np.array([loud_a, quiet_b, np.full(25, 5), quiet_a, loud_b, np.full(25, 7)])
    steps = np.stack([minutes * 0.5, minutes * 1.5], axis=1).reshape(-1, 25)
    clip = Passage(np.vstack([steps, np.full(25, 1000)]), "test", "two-state", 30)
    calls = iter([(np.log(2), np.log(60), np.log(6)), (-15, 30, 7.5)])

    class FixedCurve:
        def uniform(self, low, high):
            expect_low, expect_high, value = next(calls)
            assert (low, high) == (expect_low, expect_high)
            return value

    ref = two_spectrum(FixedCurve(), clip)
    quiet, loud = (quiet_a + quiet_b) / 2, (loud_a + loud_b) / 2
    assert ref.shape == (15, 25)
    np.testing.assert_array_equal(ref[7], loud)
    np.testing.assert_allclose(ref[[4, 10]], np.stack([0.9 * quiet + 0.1 * loud] * 2))
    assert np.all(ref > 0)


@pytest.mark.parametrize("n_steps", [1, 2])
def test_two_spectrum_handles_less_than_two_complete_minutes(n_steps):
    steps = np.arange(1, 1 + n_steps * 25).reshape(n_steps, 25)
    clip = Passage(steps, "test", "short", 30)
    ref = two_spectrum(np.random.default_rng(0), clip)
    np.testing.assert_allclose(ref, np.tile(steps.mean(axis=0), (15, 1)))


def test_two_spectrum_channel_and_masked_gain(monkeypatch):
    sampler, _, _ = fixtures()
    clip = Passage(np.arange(1, 151).reshape(6, 25), "vtuad", "two-state")
    channel = np.linspace(0.5, 2.0, 25)
    raw = []
    requested = []
    original_mix = simulator.mix

    def capture_shape(rng, passage, mode, **kwargs):
        energy, metadata = shape(rng, passage, mode, **kwargs)
        assert mode == "two_spectrum"
        raw.append(energy.copy())
        return energy, metadata

    def capture_mix(background, added, mask, share):
        requested.append(share)
        return original_mix(background, added, mask, share)

    monkeypatch.setattr(simulator, "shape", capture_shape)
    monkeypatch.setattr(simulator, "mix", capture_mix)
    monkeypatch.setattr(simulator, "random_channel", lambda *_: channel)
    result = generate(10, sampler, PassageBank([clip]), TargetPrior(p0=0),
                      MaskConfig(none_probability=0), seed=1,
                      generator_weights={"vtuad+two_spectrum": 1}, second_source_probability=0)
    meta = result["metadata"]
    assert (~result["observed"]).any()
    np.testing.assert_allclose(result["y"], requested, atol=1e-9, rtol=0)
    for i, ref in enumerate(raw):
        observed = result["observed"][i]
        added = meta["gain"][i] * ref * channel[None, :]
        background = db_to_energy(sampler.X_db[int(meta["start"][i])])
        mixture = db_to_energy(result["X_db"][i])
        np.testing.assert_allclose(mixture[observed], (background + added)[observed], rtol=1e-12)


def test_mean_flat_repeats_the_linear_clip_mean(monkeypatch):
    sampler, vessel, _ = fixtures()
    energy = np.arange(1, 1 + 61 * 25, dtype=float).reshape(61, 25)
    ambient = PassageBank([Passage(energy, "vtuad-background", "ambient", 2)])
    original_mix = simulator.mix
    expected = np.tile(energy.mean(axis=0), (15, 1))

    def check_mix(background, added, mask, share):
        np.testing.assert_array_equal(added, expected)
        return original_mix(background, added, mask, share)

    monkeypatch.setattr(simulator, "mix", check_mix)
    result = generate(8, sampler, vessel, TargetPrior(p0=1), seed=0,
                      generator_weights={"vtuad_ambient": 1}, source_banks={"vtuad_ambient": ambient},
                      second_source_probability=0, channel_config=ChannelConfig(enabled=False),
                      ambient_mode="mean_flat", jitter_mode="correlated")
    assert np.all(result["y"] == 0)
    assert np.all(result["metadata"]["crop_mode"] == "mean_flat")


def test_recorded_selfblend_uses_the_other_site_as_recorded(monkeypatch):
    sampler, vessel, _ = fixtures()
    sampler.X_db += np.arange(15)[None, :, None]
    sampler.X_db[2, 4] = np.nan
    original_mix = simulator.mix
    references = []

    def capture_mix(background, added, mask, share):
        references.append(added.copy())
        return original_mix(background, added, mask, share)

    monkeypatch.setattr(simulator, "mix", capture_mix)
    result = generate(12, sampler, vessel, generator_weights={"selfblend_recorded": 1},
                      second_source_probability=0, ambient_mode="mean_flat", jitter_mode="correlated")
    meta = result["metadata"]
    assert np.all(meta["crop_mode"] == "recorded")
    assert np.all(meta["background_site"] != meta["reference_site"])
    for group, ref in zip(meta["passage_group"], references):
        index = int(group.rsplit("-", 1)[1])
        expected = np.nan_to_num(db_to_energy(sampler.X_db[index]), nan=0.0)
        np.testing.assert_array_equal(ref, expected)


def test_shared_draws_match_all_generators_even_after_reference_retry(monkeypatch):
    sampler, vessel, ambient = fixtures()
    sampler.X_db[::2, 4] = np.nan
    original_mix = simulator.mix
    requested, masks = [], []
    place_calls = 0

    def capture_mix(background, added, mask, share):
        requested.append(share)
        masks.append(mask.copy())
        return original_mix(background, added, mask, share)

    def retry_first_place(rng, passage, mode, **kwargs):
        nonlocal place_calls
        energy, metadata = shape(rng, passage, mode, **kwargs)
        if mode == "place":
            place_calls += 1
            if place_calls == 1:
                energy[:] = 0
        return energy, metadata

    monkeypatch.setattr(simulator, "mix", capture_mix)
    monkeypatch.setattr(simulator, "shape", retry_first_place)
    # One-step spectra, as HearMyShip gives them (T25); several, so the passage draw varies.
    hearmyship = PassageBank([Passage(np.full((1, 25), 10.0**i), "hearmyship", f"ferry:{i}") for i in range(3)])
    paired = {}
    for name in GENERATORS:
        result = generate(32, sampler, vessel, TargetPrior.named("P_B"),
                          MaskConfig(none_probability=0), seed=13, generator_weights={name: 1},
                          source_banks={"vtuad_ambient": ambient, "hearmyship": hearmyship},
                          second_source_probability=0,
                          ambient_mode="mean_flat", jitter_mode="correlated", shared_draws=True)
        paired[name] = (result, np.array(requested), np.array(masks))
        requested.clear()
        masks.clear()
    assert place_calls > 32
    base, base_requested, base_masks = paired["vtuad+place"]
    assert (~base_masks).any() and np.any(base_requested == 0) and np.any(base_requested > 0)
    for result, shares, drawn_masks in paired.values():
        for field in ("background_site", "recorder", "start"):
            np.testing.assert_array_equal(result["metadata"][field], base["metadata"][field])
        np.testing.assert_array_equal(shares, base_requested)
        np.testing.assert_array_equal(drawn_masks, base_masks)
        np.testing.assert_array_equal(result["observed"], base["observed"])
        np.testing.assert_allclose(result["y"], base_requested, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(result["X_db"][shares == 0], base["X_db"][shares == 0])
    hms = paired["hearmyship+spectrum_envelope"][0]["metadata"]
    assert set(hms["passage_source"]) == {"hearmyship"} and len(set(hms["passage_group"])) > 1


def test_correlated_jitter_has_separable_stationary_correlations():
    clip = Passage(np.ones((1, 25)), "test", "unit-spectrum")
    cfg = ShapeConfig(exponent_min=20, exponent_max=20, width_min_min=6, width_max_min=6,
                      t0_min_min=7.5, t0_max_min=7.5)
    rng = np.random.default_rng(42)
    envelope = 1 / (1 + (np.arange(15) - 7) ** 2)
    grids = [spectrum_envelope(rng, clip, cfg, jitter_mode="correlated") for _ in range(400)]
    residual = 10 * np.log10(np.stack(grids) / envelope[None, :, None])

    def corr(a, b):
        return np.corrcoef(a.ravel(), b.ravel())[0, 1]

    assert corr(residual[:, :, :-1], residual[:, :, 1:]) == pytest.approx(0.8, abs=0.015)
    assert corr(residual[:, :-1], residual[:, 1:]) == pytest.approx(0.6, abs=0.015)
    assert corr(residual[:, :-1, :-1], residual[:, 1:, 1:]) == pytest.approx(0.48, abs=0.02)
    assert residual.std() == pytest.approx(np.sqrt(7 / 3), abs=0.04)
    assert residual[:, 0, 0].std() == pytest.approx(residual.std(), rel=0.12)


@pytest.mark.parametrize("name,zero_rate", [("P_D", 0.6), ("P_E", 0.7)])
def test_new_priors(name, zero_rate):
    prior = TargetPrior.named(name)
    assert (prior.p0, prior.family, prior.a, prior.b) == (zero_rate, "beta", 1, 3)
