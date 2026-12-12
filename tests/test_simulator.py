import json

import numpy as np
import pandas as pd
import pytest

from vessel.backgrounds import (
    BANDS,
    BackgroundSampler,
    clean,
    split_periods,
    split_sites,
    windows,
    windows_slotted,
)
from vessel.grid import db_to_energy
from vessel.masks import MaskConfig, make_mask
from vessel.mixing import gain_for_share, mix
from vessel.passages import (
    Passage,
    PassageBank,
    PassageConfig,
    PlacementConfig,
    crop,
    parametric_passage,
    place,
    realise,
    split_groups,
)
from vessel.simulate import TargetPrior, generate
from vessel.vtuad import load_vtuad, load_vtuad_backgrounds


def background_frame(site="01_A", recorder="r", n=45):
    frame = pd.DataFrame(np.full((n, 25), 80.0), columns=BANDS)
    frame.insert(0, "site", site)
    frame.insert(1, "recorder", recorder)
    frame.insert(2, "t", pd.date_range("2026-01-01", periods=n, freq="min"))
    frame.insert(3, "dur", 60.0)
    return frame


@pytest.mark.parametrize("masked", [False, True])
def test_requested_share_and_cell_identity(masked):
    background = np.linspace(60, 110, 375).reshape(15, 25)
    added = np.linspace(1e7, 1e11, 375).reshape(15, 25)
    mask = np.ones((15, 25), bool)
    if masked:
        mask[3:8, 4:14] = False
    X, true, cell = mix(background, added, mask, 0.37)
    assert abs(true - 0.37) < 1e-9
    assert np.array_equal(np.isnan(X), ~mask)
    mixture_E = db_to_energy(X)
    weights = mixture_E[mask] / mixture_E[mask].sum()
    assert abs(np.sum(weights * cell[mask]) - true) < 1e-12


def test_zero_share_is_exact_and_gain_checks():
    X, true, cell = mix(np.full((15, 25), 80.), np.ones((15, 25)),
                        np.ones((15, 25), bool), 0)
    assert true == 0
    assert np.all(cell == 0)
    assert np.all(X == 80)
    with pytest.raises(ValueError):
        gain_for_share(np.ones((15, 25)), np.ones((15, 25)),
                       np.ones((15, 25), bool), 1)


def test_unsupported_passage_bands_add_zero_energy():
    added = np.ones((15, 25)) * 1e8
    added[:, 10:] = np.nan
    X, true, cell = mix(np.full((15, 25), 80.), added,
                        np.ones((15, 25), bool), 0.4)
    assert abs(true - 0.4) < 1e-9
    assert np.isfinite(X).all()
    assert np.all(cell[:, 10:] == 0)


def test_mixing_adds_linear_energy_not_decibels():
    X, true, cell = mix(np.full((15, 25), 80.), np.full((15, 25), 1e8),
                        np.ones((15, 25), bool), 0.5)
    np.testing.assert_allclose(X, 80 + 10 * np.log10(2), atol=1e-12)
    assert true == 0.5
    np.testing.assert_allclose(cell, 0.5)


def test_masks_and_missing_cells():
    rng = np.random.default_rng(4)
    rates = []
    for _ in range(300):
        mask = make_mask(rng, MaskConfig(none_probability=0))
        assert mask.any()
        rates.append((~mask).mean())
        X, _, _ = mix(np.full((15, 25), 80.), np.ones((15, 25)), mask, 0.2)
        assert np.array_equal(np.isnan(X), ~mask)
    assert max(rates) <= 0.5
    assert any(rate > 0.25 for rate in rates)


def test_clean_counts_sentinel_duration_and_nonfinite():
    frame = background_frame(n=5)
    frame.loc[0, BANDS[0]] = -156.5
    frame.loc[1, "dur"] = 40
    frame.loc[2, BANDS[1]] = np.nan
    frame.loc[3, "dur"] = 66
    result, counts = clean(frame)
    assert len(result) == 1
    assert counts == {"negative": 1, "nonfinite": 1, "duration": 2, "total": 4}


def test_windows_do_not_cross_gap_and_default_nonoverlap():
    frame = background_frame(n=35)
    frame.loc[17:, "t"] += pd.Timedelta(minutes=3)
    X, meta = windows(frame)
    assert X.shape == (2, 15, 25)
    assert list(meta["start"]) == [pd.Timestamp("2026-01-01"),
                                   pd.Timestamp("2026-01-01 00:20")]
    overlap, _ = windows(frame, stride=2)
    assert len(overlap) > len(X)


def test_slotted_window_gap_and_tolerance():
    frame = background_frame(n=15)
    frame = frame.drop(index=[3, 4, 9]).reset_index(drop=True)
    frame.loc[5, "t"] += pd.Timedelta(seconds=4)
    X, meta = windows_slotted(frame, max_missing_minutes=3)
    assert X.shape == (1, 15, 25)
    assert meta.n_missing_minutes.tolist() == [3]
    assert np.isnan(X[0, [3, 4, 9]]).all()
    assert np.isfinite(X[0, 5]).all()
    strict, _ = windows(frame)
    assert len(strict) == 0
    assert len(windows_slotted(frame, max_missing_minutes=2)[0]) == 0


def test_slotted_window_rejects_a_record_far_from_its_slot():
    frame = background_frame(n=15)
    frame.loc[6, "t"] += pd.Timedelta(seconds=30)
    X, meta = windows_slotted(frame, max_missing_minutes=3)
    assert meta.n_missing_minutes.tolist() == [1]
    assert np.isnan(X[0, 6]).all()


def test_slotted_duty_cycle_and_first_slot_recorded():
    frame = background_frame(n=26)
    frame.loc[13:, "t"] += pd.Timedelta(minutes=48)
    X, meta = windows_slotted(frame)
    assert len(X) == 2
    assert meta.n_missing_minutes.tolist() == [2, 2]
    assert np.isfinite(X[:, 0]).all()
    assert np.isnan(X[:, 13:]).all()


def test_site_and_period_split_disjoint():
    frames = [background_frame("01_A", n=60 * 24 * 3),
              background_frame("03_B", n=60 * 24 * 3)]
    _, meta = windows(pd.concat(frames, ignore_index=True))
    sites = split_sites(meta, [3], 5)
    assert set(meta.loc[sites == "train", "site_id"]) == {1}
    assert set(meta.loc[sites == "val", "site_id"]) == {3}
    periods = split_periods(meta, 0.33, 5)
    assert set(periods) == {"train", "val"}
    for _, group in meta.assign(split=periods).groupby(["site", "recorder"]):
        train = group.loc[group.split == "train", "start"].to_numpy()
        val = group.loc[group.split == "val", "start"].to_numpy()
        assert all(abs((a - b) / np.timedelta64(1, "m")) >= 15 for a in train for b in val)


def test_period_split_rejects_overlapping_continuous_recording():
    times = pd.date_range("2026-01-01", periods=600, freq="5min")
    meta = pd.DataFrame({"site": "01_A", "recorder": "r", "start": times})
    with pytest.raises(ValueError, match="no separable"):
        split_periods(meta, 0.5, 0)


def test_sampler_balanced_by_site():
    meta = pd.DataFrame({"site_id": [1] * 100 + [3] * 5,
                         "site": ["01_A"] * 100 + ["03_B"] * 5,
                         "recorder": ["r"] * 105, "start": [pd.Timestamp("2026-01-01")] * 105})
    X = np.zeros((105, 15, 25))
    sampler = BackgroundSampler(X, meta, 3)
    draws = np.array([sampler.draw()[1]["site_id"] for _ in range(2000)])
    assert 0.46 < np.mean(draws == 3) < 0.54


def test_parametric_cpa_and_crop():
    config = PassageConfig(cpa_m=100, cpa_time_min=7.5, speed_m_s=10,
                           spreading=18, ambient_probability=0)
    near = parametric_passage(np.random.default_rng(2), config)
    far = parametric_passage(np.random.default_rng(2),
                            PassageConfig(cpa_m=1000, cpa_time_min=7.5, speed_m_s=10,
                                          spreading=18, ambient_probability=0))
    sums = near.sum(axis=1)
    assert np.argmax(sums) in (7, 8)
    assert sums[7] > sums[0] and sums[8] > sums[-1]
    assert near.sum() > far.sum()
    short = crop(np.random.default_rng(0), near, "short")
    assert 2 <= np.count_nonzero(short.sum(axis=1)) <= 10


def test_spreading_loss_magnitude_at_low_band():
    config = {"cpa_time_min": 7.5, "speed_m_s": 0, "spreading": 18,
                  "ambient_probability": 0}
    near = parametric_passage(np.random.default_rng(10), PassageConfig(cpa_m=100, **config))
    far = parametric_passage(np.random.default_rng(10), PassageConfig(cpa_m=1000, **config))
    difference_db = 10 * np.log10(near[7, 0] / far[7, 0])
    assert abs(difference_db - 18 * 10 / 10) < 0.5


def test_parametric_ambient_addition_bound():
    config = {"cpa_m": 100, "cpa_time_min": 7.5, "speed_m_s": 10, "spreading": 18}
    bare = parametric_passage(np.random.default_rng(1), PassageConfig(**config, ambient_probability=0))
    ambient = parametric_passage(np.random.default_rng(1), PassageConfig(**config, ambient_probability=1))
    addition = ambient - bare
    assert np.all(addition >= -1e-6)
    assert np.all(addition <= 0.3 * bare.mean(axis=0)[None, :] * (1 + 1e-12))
    assert np.any(addition > 0)


def test_place_short_two_second_passage_and_metadata():
    passage = Passage(np.full((150, 25), 2.0), "fixture", "ship", resolution_s=2)
    placed, info = place(np.random.default_rng(7), passage,
                         PlacementConfig(stretch_min=1, stretch_max=1, fade_s=0),
                         return_info=True)
    assert placed.shape == (15, 25)
    assert np.all(placed >= 0)
    assert 0 < placed.sum() <= 150 * 2 * 25 * 2 / 60
    assert info["stretch_factor"] == 1
    assert info["resolution_s"] == 2
    assert info["crop_mode"] == "place"
    realised, mode = realise(np.random.default_rng(7), passage)
    assert realised.shape == (15, 25)
    assert mode["crop_mode"] == "place"


def test_place_stretch_and_fade():
    passage = Passage(np.full((150, 25), 2.0), "fixture", "ship", resolution_s=2)
    fixed = PlacementConfig(stretch_min=0.7, stretch_max=0.7, fade_s=0)
    no_fade, info = place(np.random.default_rng(3), passage, fixed, return_info=True)
    faded = place(np.random.default_rng(3), passage,
                  PlacementConfig(stretch_min=0.7, stretch_max=0.7, fade_s=30))
    assert info["stretch_factor"] == 0.7
    assert 0 < faded.sum() < no_fade.sum()


def test_short_passage_one_step_and_invalid_energy():
    passage = Passage(np.ones((1, 25)), "fixture", "short", resolution_s=2)
    assert place(np.random.default_rng(1), passage).sum() > 0
    with pytest.raises(ValueError, match="nonnegative"):
        Passage(-np.ones((1, 25)), "fixture", "bad", resolution_s=2)


def test_generate_combines_background_and_mask():
    frame = background_frame(n=15).drop(index=[3, 4]).reset_index(drop=True)
    X, meta = windows_slotted(frame)
    sampler = BackgroundSampler(X, meta)
    bank = PassageBank([Passage(np.ones((150, 25)) * 1e8, "fixture", "ship", 2)])
    generated = generate(20, sampler, bank, TargetPrior(p0=0),
                         MaskConfig(none_probability=1), seed=8)
    assert np.all(~generated["observed"][:, [3, 4]])
    assert np.all(np.isnan(generated["X_db"][:, [3, 4]]))
    assert np.all(generated["metadata"]["n_missing_minutes"] == 2)
    assert np.all(generated["metadata"]["mask_missing_cells"] == 0)
    assert np.all(generated["metadata"]["crop_mode"] == "place")
    assert np.all((generated["y"] > 0) & (generated["y"] < 1))


def test_vtuad_loader_and_mmsi_split(tmp_path):
    power = np.arange(8 * 25, dtype=np.float32).reshape(8, 25)
    np.save(tmp_path / "vtuad_segment_power.npy", power)
    # Manifest hashes deliberately differ from metadata clip_uid, as in the real strict archive.
    clips = [{"clip_uid": f"hash-{name}", "kind": kind, "offset": offset, "n_segments": count,
              "member": f"strict_interval_wav/x/{kind}/{name}.wav",
              "n_samples": count * 2 * 32000, "sample_rate": 32000}
             for name, kind, offset, count in (("0", "vessel", 0, 2),
                                               ("1", "vessel", 2, 2),
                                               ("2", "vessel", 4, 2),
                                               ("0", "background", 6, 2))]
    (tmp_path / "vtuad_segments_manifest.json").write_text(
        json.dumps({"segment_seconds": 2, "clips": clips}))
    metadata = tmp_path / "metadata.csv"
    pd.DataFrame({"clip_uid": ["a", "b", "c", "d"],
                  "path": ["./vessel/0.wav", "./vessel/1.wav", "./vessel/2.wav", "./background/0.wav"],
                  "utc_begin": ["2016-05-09T00:00:00Z"] * 4,
                  "utc_end": ["2016-05-09T00:00:04Z"] * 4,
                  "label": ["cargo", "tug", "cargo", "background"],
                  "MMSI": [111, 111, 222, np.nan]}).to_csv(metadata, index=False)
    bank = load_vtuad(tmp_path, metadata)
    ambient = load_vtuad_backgrounds(tmp_path, metadata)
    assert len(bank.passages) == 3
    assert len(ambient.passages) == 1
    assert all(p.resolution_s == 2 and p.source == "vtuad" for p in bank.passages)
    np.testing.assert_array_equal(bank.passages[0].energy, power[:2])
    train, val = split_groups(bank, {"mmsi-111"})
    assert {p.group for p in train.passages}.isdisjoint({p.group for p in val.passages})
    assert {p.group for p in val.passages} == {"mmsi-111"}
    bad = [dict(c) for c in clips]
    bad[0]["member"] = "strict_interval_wav/x/vessel/99.wav"
    (tmp_path / "vtuad_segments_manifest.json").write_text(
        json.dumps({"segment_seconds": 2, "clips": bad}))
    with pytest.raises(ValueError, match="unmatched"):
        load_vtuad(tmp_path, metadata)
    # A clip whose length disagrees with its AIS interval means the join went wrong.
    bad = [dict(c) for c in clips]
    bad[1]["n_samples"] = 60 * 32000
    (tmp_path / "vtuad_segments_manifest.json").write_text(
        json.dumps({"segment_seconds": 2, "clips": bad}))
    with pytest.raises(ValueError, match="AIS interval"):
        load_vtuad(tmp_path, metadata)


def test_generate_seed_and_metadata():
    frame = background_frame(n=45)
    X, meta = windows(frame)
    sampler = BackgroundSampler(X, meta)
    bank = PassageBank([Passage(np.ones((20, 25)) * 1e8, "fixture", "hull-1")])
    one = generate(20, sampler, bank, TargetPrior(), MaskConfig(), seed=3)
    two = generate(20, sampler, bank, TargetPrior(), MaskConfig(), seed=3)
    three = generate(20, sampler, bank, TargetPrior(), MaskConfig(), seed=4)
    for key in ("X_db", "y", "s", "observed"):
        np.testing.assert_array_equal(one[key], two[key])
    for key in one["metadata"]:
        np.testing.assert_array_equal(one["metadata"][key], two["metadata"][key])
    assert not np.array_equal(one["y"], three["y"])
    assert set(one["metadata"]["passage_group"]) == {"hull-1"}


def test_log_snr_prior():
    prior = TargetPrior(p0=0, family="log_snr", log_snr_min_db=0,
                        log_snr_max_db=0)
    assert prior.draw(np.random.default_rng(0)) == 0.5


def test_passage_groups_do_not_cross_splits():
    reference = np.ones((15, 25))
    bank = PassageBank([Passage(reference, "source-a", "hull-1"),
                        Passage(reference, "source-b", "hull-1"),
                        Passage(reference, "source-a", "hull-2")])
    train, val = split_groups(bank, {"hull-1"})
    assert {p.group for p in train.passages} == {"hull-2"}
    assert {p.group for p in val.passages} == {"hull-1"}
