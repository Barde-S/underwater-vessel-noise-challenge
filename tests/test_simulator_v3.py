"""Simulator v3 invariants on small, fully synthetic fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vessel.backgrounds import BackgroundSampler
from vessel.channel import ChannelConfig, random_channel
from vessel.grid import db_to_energy
from vessel.masks import MaskConfig
from vessel.passages import Passage, PassageBank
from vessel.simulate import TargetPrior, generate
from vessel.time_shapes import (
    ShapeConfig,
    minute_summary,
    shape,
    spectrum_envelope,
    tile_full,
)


def fixtures():
    x = np.stack([np.full((15, 25), 80.0 + i) for i in range(4)])
    meta = pd.DataFrame({"site_id": [1, 1, 2, 2], "recorder": ["a", "a", "b", "b"],
                         "start": ["0", "1", "2", "3"], "n_missing_minutes": [0] * 4})
    sampler = BackgroundSampler(x, meta)
    vessel = PassageBank([Passage(np.full((90, 25), 2.0), "vtuad", "hull", 2)])
    ambient = PassageBank([Passage(np.full((90, 25), 1.0), "vtuad-background", "ambient", 2)])
    return sampler, vessel, ambient


def test_channel_identity_and_bounds():
    rng = np.random.default_rng(4)
    assert np.array_equal(random_channel(rng, ChannelConfig(enabled=False)), np.ones(25))
    for _ in range(1000):
        gains = random_channel(rng)
        assert gains.shape == (25,)
        assert np.isfinite(gains).all() and (gains > 0).all()
        assert (gains > 1e-8).all() and (gains < 1e8).all()
    low_cut = ChannelConfig(part_probability=1, tilt_min_db_decade=0, tilt_max_db_decade=0,
                            ripple_sigma_min_db=0, ripple_sigma_max_db=0)
    gains = random_channel(np.random.default_rng(1), low_cut)
    assert gains[0] < gains[-1]


def test_time_modes_nonnegative_and_accounted_energy():
    passage = Passage(np.arange(1, 61, dtype=float)[:, None] * np.ones((1, 25)), "test", "g", 2)
    for mode in ("place", "minute_summary", "spectrum_envelope", "tile_full"):
        for seed in range(20):
            out, info = shape(np.random.default_rng(seed), passage, mode)
            assert out.shape == (15, 25)
            assert np.isfinite(out).all() and (out >= 0).all()
            assert out.sum() > 0
            assert info["crop_mode"] == mode
    constant = Passage(np.full((30, 25), 3.0), "test", "g", 2)
    tiled = tile_full(np.random.default_rng(1), constant)
    assert np.allclose(tiled, 3.0)
    # The one-minute summary is 3 in every occupied minute. It is zero outside.
    summary = minute_summary(np.random.default_rng(1), constant)
    assert set(np.unique(summary)) <= {0.0, 3.0}
    # A constant spectrum remains constant across bands under the envelope.
    envelope = spectrum_envelope(np.random.default_rng(1), constant)
    assert np.all(envelope > 0)


@pytest.mark.parametrize("name", ["vtuad+place", "vtuad+minute_summary",
                                  "vtuad+spectrum_envelope", "vtuad+tile_full",
                                  "vtuad_ambient", "parametric", "selfblend"])
def test_exact_target_for_every_generator(name):
    sampler, vessel, ambient = fixtures()
    result = generate(12, sampler, vessel, TargetPrior.named("P_C"),
                      MaskConfig(max_missing=0), seed=5, generator_weights={name: 1},
                      source_banks={"vtuad_ambient": ambient}, second_source_probability=1,
                      hard_background_probability=0, background_channel_probability=0)
    assert set(result) == {"X_db", "y", "s", "observed", "metadata"}
    assert set(result["metadata"]["generator"]) == {name}
    assert set(result["metadata"]["second_generator"]) == {name}
    assert np.any(result["y"] > 0)
    for i in range(12):
        observed = result["observed"][i]
        b = db_to_energy(sampler.X_db[np.flatnonzero(
            (sampler.meta.site_id == result["metadata"]["background_site"][i]) &
            (sampler.meta.start == result["metadata"]["start"][i]))[0]])
        m = db_to_energy(result["X_db"][i])
        added = np.where(observed, m - b, 0)
        exact = added[observed].sum() / m[observed].sum()
        assert abs(exact - result["y"][i]) < 1e-9
    if name == "selfblend":
        assert np.all(result["metadata"]["reference_site"] != result["metadata"]["background_site"])
        assert np.all(result["metadata"]["second_reference_site"] != result["metadata"]["background_site"])


def test_zero_path_and_determinism():
    sampler, vessel, ambient = fixtures()
    kwargs = {"generator_weights": {"vtuad+place": 1},
              "source_banks": {"vtuad_ambient": ambient}, "second_source_probability": 1,
              "prior": TargetPrior(p0=1), "mask_config": MaskConfig(max_missing=0)}
    a = generate(10, sampler, vessel, seed=11, **kwargs)
    b = generate(10, sampler, vessel, seed=11, **kwargs)
    assert np.array_equal(a["X_db"], b["X_db"])
    assert np.array_equal(a["y"], b["y"])
    assert np.array_equal(a["s"], b["s"])
    assert np.all(a["y"] == 0)
    assert np.all(a["s"] == 0)
    assert np.all(a["metadata"]["gain"] == 0)
    assert np.all(a["metadata"]["second_generator"] == "vtuad+place")


def test_registry_weights():
    sampler, vessel, ambient = fixtures()
    result = generate(120, sampler, vessel, seed=13,
                      generator_weights={"vtuad+place": 1, "vtuad+tile_full": 3},
                      source_banks={"vtuad_ambient": ambient}, second_source_probability=0)
    names = result["metadata"]["generator"]
    assert set(names) == {"vtuad+place", "vtuad+tile_full"}
    assert 0.15 < np.mean(names == "vtuad+place") < 0.35
    assert np.all(result["metadata"]["second_generator"] == "")


def test_prior_definitions():
    assert TargetPrior.named("P_A").p0 == 0.2
    assert TargetPrior.named("P_B").p0 == 0.5
    c = TargetPrior.named("P_C")
    assert c.p0 == 0.3 and c.log_snr_min_db == -25 and c.log_snr_max_db == 18


def _fixed(**kw):
    base = {"jitter_min_db": 0.0, "jitter_max_db": 0.0}
    base.update(kw)
    return ShapeConfig(**base)


def test_envelope_width_sets_peakedness():
    # Reviewer mutations showed the envelope shape was untested (a flat line passed).
    constant = Passage(np.full((30, 25), 1.0), "test", "g", 2)
    narrow = _fixed(width_min_min=1, width_max_min=1, t0_min_min=7.5, t0_max_min=7.5,
                    exponent_min=20, exponent_max=20)
    wide = _fixed(width_min_min=60, width_max_min=60, t0_min_min=7.5, t0_max_min=7.5,
                  exponent_min=20, exponent_max=20)
    for seed in range(5):
        n = spectrum_envelope(np.random.default_rng(seed), constant, narrow)[:, 0]
        w = spectrum_envelope(np.random.default_rng(seed), constant, wide)[:, 0]
        assert 10 * np.log10(n.max() / n.min()) > 20  # a narrow passage is a sharp peak
        assert 10 * np.log10(w.max() / w.min()) < 3  # a 60-minute passage drops about 2 dB over 15 min
        assert n.argmax() == 7


def test_envelope_10db_width_matches_the_config():
    constant = Passage(np.full((30, 25), 1.0), "test", "g", 2)
    cfg = _fixed(width_min_min=9, width_max_min=9, t0_min_min=7.5, t0_max_min=7.5,
                 exponent_min=20, exponent_max=20)
    e = spectrum_envelope(np.random.default_rng(0), constant, cfg)[:, 0]
    # Minute centres within +-4.5 minutes of t0 = 7.5 are minutes 3 to 11: 9 minutes.
    above = 10 * np.log10(e / e.max()) >= -10
    assert above.sum() == 9
    assert 10 * np.log10(e[3] / e.max()) > -10 > 10 * np.log10(e[2] / e.max())


def test_minute_summary_stretch_changes_duration():
    ramp = Passage(np.ones((60, 25)), "test", "g", 2)  # 2 minutes long
    long = _fixed(stretch_min=3.0, stretch_max=3.0)
    lengths = []
    for seed in range(30):
        out = minute_summary(np.random.default_rng(seed), ramp, long)
        lengths.append(int((out[:, 0] > 0).sum()))
    assert max(lengths) == 6  # 2 minutes stretched 3x, when it fits inside the window
    short = _fixed(stretch_min=1.0, stretch_max=1.0)
    assert max(int((minute_summary(np.random.default_rng(s), ramp, short)[:, 0] > 0).sum())
               for s in range(30)) == 2


def test_tile_full_start_phase_varies():
    ramp = Passage(np.arange(1, 91, dtype=float)[:, None] * np.ones((1, 25)), "test", "g", 2)
    firsts = {round(float(tile_full(np.random.default_rng(s), ramp)[0, 0]), 6) for s in range(10)}
    assert len(firsts) > 1


def test_channel_tilt_range_is_asymmetric():
    cfg = ChannelConfig(part_probability=1, corner_min_hz=1e-3, corner_max_hz=1e-3,
                        ripple_sigma_min_db=0, ripple_sigma_max_db=0)
    rng = np.random.default_rng(0)
    ratios = [10 * np.log10(g[-1] / g[0]) / np.log10(7943.3 / 31.6) for g in
              (random_channel(rng, cfg) for _ in range(2000))]
    assert min(ratios) >= -8.0 - 1e-6 and max(ratios) <= 5.0 + 1e-6
    assert min(ratios) < -7.5 and max(ratios) > 4.5
