"""Hard-background simulator checks on released-data-shaped synthetic fixtures."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import golden_outputs
import numpy as np
import pandas as pd
import pytest

import vessel.simulate as simulator
from vessel.backgrounds import BackgroundSampler
from vessel.grid import db_to_energy
from vessel.masks import MaskConfig
from vessel.passages import Passage, PassageBank
from vessel.simulate import HardBackgroundConfig, TargetPrior, generate


def fixture():
    x = np.stack([np.full((15, 25), 80.0 + i) for i in range(4)])
    meta = pd.DataFrame({"site_id": [1, 1, 2, 2], "recorder": ["a", "a", "b", "b"],
                         "start": ["0", "1", "2", "3"], "n_missing_minutes": [0] * 4})
    sampler = BackgroundSampler(x, meta)
    vessel = PassageBank([Passage(np.full((90, 25), 2.0), "vtuad", "hull", 2)])
    ambient = PassageBank([Passage(np.full((90, 25), 1.0), "vtuad-background", "ambient", 2)])
    return sampler, vessel, ambient


def _run(n=24, **kwargs):
    sampler, vessel, ambient = fixture()
    options = {"prior": TargetPrior.named("P_B"), "mask_config": MaskConfig(max_missing=0),
               "seed": 19, "generator_weights": {"vtuad+tile_full": 1},
               "source_banks": {"vtuad_ambient": ambient}, "second_source_probability": 0}
    options.update(kwargs)
    return generate(n, sampler, vessel, **options)


def _original_energy(sampler, meta, i):
    row = sampler.meta.loc[sampler.meta["start"] == meta["start"][i]]
    return db_to_energy(sampler.X_db[row.index[0]])


def test_contaminant_ratio_on_observed_cells_and_different_site():
    sampler, _, _ = fixture()
    result = _run(80, prior=TargetPrior(p0=1), mask_config=MaskConfig(none_probability=0),
                  hard_background_probability=1,
                  background_channel_probability=0,
                  hard_background_config=HardBackgroundConfig(envelope_probability=0.5))
    meta = result["metadata"]
    assert np.all(meta["contaminant_site"] != meta["background_site"])
    assert set(meta["contaminant_shape"]) == {"recorded", "spectrum_envelope"}
    for i in range(len(result["y"])):
        observed = result["observed"][i]
        base = _original_energy(sampler, meta, i)
        mixture = db_to_energy(result["X_db"][i])
        contaminant = mixture[observed] - base[observed]
        actual_db = 10 * np.log10(contaminant.sum() / base[observed].sum())
        assert abs(actual_db - meta["contaminant_ratio_db"][i]) < 1e-9
        assert np.all(contaminant >= 0)
        assert result["y"][i] == 0
        assert np.all(result["s"][i] == 0)


@pytest.mark.parametrize("zero", [True, False])
def test_target_counts_only_controlled_addition_with_background_channel(monkeypatch, zero):
    original_mix = simulator.mix
    calls = []
    sampler, _, _ = fixture()

    def capture(background, added, mask, requested):
        calls.append((background.copy(), added.copy(), mask.copy(), requested))
        return original_mix(background, added, mask, requested)

    monkeypatch.setattr(simulator, "mix", capture)
    monkeypatch.setattr(simulator, "random_channel", lambda rng, config: (
        np.full(25, 2.0) if config is simulator.BACKGROUND_CHANNEL_CONFIG else np.ones(25)))
    prior = TargetPrior(p0=1 if zero else 0)
    result = _run(20, prior=prior, mask_config=MaskConfig(none_probability=0),
                  hard_background_probability=1,
                  background_channel_probability=1)
    meta = result["metadata"]
    assert np.all(meta["background_channel_applied"])
    for i, (background, added, mask, requested) in enumerate(calls):
        assert np.allclose(added, 2.0)
        observed = mask & np.isfinite(background)
        base = _original_energy(sampler, meta, i)
        background_energy = db_to_energy(background)
        contaminant = background_energy[observed] / 2 - base[observed]
        ratio = 10 * np.log10(contaminant.sum() / base[observed].sum())
        assert abs(ratio - meta["contaminant_ratio_db"][i]) < 1e-9
        mixture = db_to_energy(result["X_db"][i])
        gain = float(meta["gain"][i])
        controlled = gain * added
        expected = controlled[observed].sum() / mixture[observed].sum()
        assert abs(result["y"][i] - expected) < 1e-9
        assert abs(result["y"][i] - requested) < 1e-9
        assert np.allclose(mixture[observed],
                           db_to_energy(background)[observed] + controlled[observed])
        assert np.allclose(result["s"][i][observed], controlled[observed] / mixture[observed])


def test_background_augmentation_rates_do_not_depend_on_target():
    result = _run(1600, hard_background_probability=0.5, background_channel_probability=0.5)
    zero = result["y"] == 0
    assert 0.4 < zero.mean() < 0.6
    meta = result["metadata"]
    for applied in (meta["contaminant_site"] != -1, meta["background_channel_applied"]):
        assert abs(applied[zero].mean() - 0.5) < 0.07
        assert abs(applied[~zero].mean() - 0.5) < 0.07
        assert abs(applied[zero].mean() - applied[~zero].mean()) < 0.07


@pytest.mark.parametrize("mode,crop", [("envelope", "spectrum_envelope"), ("tile", "tile_full")])
def test_ambient_mode_independent_of_background_augmentation(mode, crop):
    result = _run(10, generator_weights={"vtuad_ambient": 1}, ambient_mode=mode,
                  hard_background_probability=1, background_channel_probability=1)
    assert set(result["metadata"]["crop_mode"]) == {crop}


def test_static_feature_ablation_keeps_time_features():
    path = Path(__file__).resolve().parents[1] / "scripts/logo_validation.py"
    spec = importlib.util.spec_from_file_location("logo_validation", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frame = pd.DataFrame({"b00_mean": [1], "b00_energy_share": [2],
                          "low_energy_share": [3], "slope_peak": [4],
                          "slope_quiet": [5], "b00_rise": [6], "trend_corr": [7]})
    assert module.select_features(frame, False).equals(frame)
    reduced = module.select_features(frame, True)
    assert list(reduced) == ["b00_rise", "trend_corr"]


def test_seed_reproduces_every_output():
    a, b = _run(20), _run(20)
    for key in ("X_db", "y", "s", "observed"):
        np.testing.assert_array_equal(a[key], b[key])
    for key in a["metadata"]:
        np.testing.assert_array_equal(a["metadata"][key], b["metadata"][key])


@pytest.mark.parametrize("name,digest", [
    ("vtuad+place", "61eeefd66493ce29414a67632e106c671dcce1234aa6c34020d9b4ec02eceaad"),
    ("vtuad+minute_summary", "c1d0b427dba4c6d9aa9b1ef3e4bbf8586725553ab8bffa2e48f60dcdfae41820"),
    ("vtuad+spectrum_envelope", "13a9cc72b3ca057cedb7d5157eb448cb2aa3913238ea769026711731e462f16c"),
    ("vtuad+tile_full", "23c9a31911ee34ec7610f4e97be8a79e93eaab360e46a4c6b8710b2a5ed04777"),
    ("vtuad_ambient", "13a9cc72b3ca057cedb7d5157eb448cb2aa3913238ea769026711731e462f16c"),
    ("parametric", "862c046d07e6a46d6937167339aa25134c28ee9ba61f34b2521c84f6a8f18286"),
    ("selfblend", "34f982db842d5575942e8b2f25a74c5da513a18b7b01d6d38810aefd6fa8842f"),
])
def test_options_off_match_v3_outputs(name, digest):
    # The digest froze the v3 outputs on macOS arm64; the stored arrays must still be those outputs,
    # and the current outputs must match them within float noise on any platform (golden_outputs.py).
    keys = ("X_db", "y", "s", "observed")
    expected = [golden_outputs.stored()[f"v4|{name}|{key}"] for key in keys]
    assert golden_outputs.digest(expected) == digest
    result = _run(8, generator_weights={name: 1}, hard_background_probability=0,
                  background_channel_probability=0, ambient_mode="envelope", jitter_mode="iid",
                  shared_draws=False)
    for key, want in zip(keys, expected, strict=True):
        golden_outputs.assert_matches(result[key], want, f"{name} {key}")


def test_defaults_match_explicit_v3():
    weights = {"vtuad+spectrum_envelope": 1, "vtuad_ambient": 1}
    defaults = _run(24, generator_weights=weights)
    explicit = _run(24, generator_weights=weights, hard_background_probability=0,
                    background_channel_probability=0, ambient_mode="envelope", jitter_mode="iid",
                    shared_draws=False)
    for key in ("X_db", "y", "s", "observed"):
        np.testing.assert_array_equal(defaults[key], explicit[key])


@pytest.mark.parametrize("kwargs", [
    {"hard_background_probability": -0.1},
    {"background_channel_probability": 1.1},
    {"hard_background_config": HardBackgroundConfig(ratio_min_db=5, ratio_max_db=-20)},
    {"hard_background_config": HardBackgroundConfig(envelope_probability=2)},
])
def test_invalid_background_options(kwargs):
    with pytest.raises(ValueError):
        _run(1, **kwargs)
