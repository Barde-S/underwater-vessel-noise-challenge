"""CPU-only tests for the per-cell CNN. Tiny sizes; no data files needed."""

from __future__ import annotations

import json

import numpy as np
import torch

from vessel.cnn import (
    VesselCNN,
    cnn_features,
    cnn_loss,
    fit_cnn,
    load_model,
    predict_windows,
    save_checkpoint,
)
from vessel.grid import N_BANDS, N_MINUTES

DEVICE = torch.device("cpu")


def make_batch(rng: np.random.Generator, n: int = 8) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Random dB windows with ~10% missing cells; s is a learnable function of
    the inputs so the training test has a signal to fit."""
    x_db = rng.uniform(30.0, 120.0, size=(n, N_MINUTES, N_BANDS))
    missing = rng.random((n, N_MINUTES, N_BANDS)) < 0.1
    x_db[missing] = np.nan
    x_db[:, 0, 0] = rng.uniform(30.0, 120.0, size=n)  # every window keeps one cell
    observed = np.isfinite(x_db)
    _, w, _ = cnn_features(x_db)
    centre = np.nanmedian(x_db.reshape(n, -1), axis=1)
    rel = (x_db - centre[:, None, None]) / 10.0
    s = np.where(observed & (rel > 0), 0.4, 0.0).astype(np.float32)
    y = (w * s).sum(axis=(1, 2)).astype(np.float32)
    return x_db, s, observed, y


def tiny_model() -> VesselCNN:
    return VesselCNN(channels=8, blocks=2)


def test_output_is_weighted_sum_and_in_unit_interval():
    rng = np.random.default_rng(0)
    x_db, _, _, _ = make_batch(rng)
    x, w, _ = cnn_features(x_db)
    model = tiny_model().eval()
    with torch.no_grad():
        out = model(torch.from_numpy(x), torch.from_numpy(w))
    y_hat = out["y_hat"].numpy()
    expected = (torch.from_numpy(w) * out["s_hat"]).sum(dim=(1, 2)).numpy()
    assert np.all(y_hat >= 0) and np.all(y_hat <= 1)
    np.testing.assert_allclose(y_hat, expected, atol=1e-6)
    assert out["s_hat"].shape == (len(x_db), N_MINUTES, N_BANDS)
    assert out["presence"].shape == (len(x_db),)


def test_constant_db_offset_leaves_y_hat_unchanged():
    rng = np.random.default_rng(1)
    x_db, _, _, _ = make_batch(rng, n=4)
    model = tiny_model().eval()
    y1, _ = predict_windows(model, x_db, device=DEVICE)
    shifted = x_db + 20.0
    y2, _ = predict_windows(model, shifted, device=DEVICE)
    np.testing.assert_allclose(y1, y2, atol=1e-5)


def test_missing_cells_contribute_nothing_to_y_hat():
    rng = np.random.default_rng(2)
    x_db, _, _, _ = make_batch(rng, n=4)
    x, w, observed = cnn_features(x_db)
    wt = torch.from_numpy(w)
    assert (wt[~torch.from_numpy(observed)] == 0).all()
    model = tiny_model().eval()
    with torch.no_grad():
        out = model(torch.from_numpy(x), wt)
    all_cells = (wt * out["s_hat"]).sum(dim=(1, 2))
    observed_only = (wt * out["s_hat"] * torch.from_numpy(observed).float()).sum(dim=(1, 2))
    np.testing.assert_allclose(out["y_hat"].numpy(), all_cells.numpy(), atol=1e-6)
    np.testing.assert_allclose(all_cells.numpy(), observed_only.numpy(), atol=1e-6)


def test_two_epoch_training_lowers_loss():
    rng = np.random.default_rng(3)
    x_db, s, observed, y = make_batch(rng, n=64)
    x, w, _ = cnn_features(x_db)
    data = {"x": torch.from_numpy(x), "w": torch.from_numpy(w),
            "s": torch.from_numpy(s), "y": torch.from_numpy(y),
            "observed": torch.from_numpy(observed)}
    torch.manual_seed(0)
    model = tiny_model()
    history = fit_cnn(model, data, epochs=2, batch_size=16, lr=1e-2,
                      weight_decay=0.0, device=DEVICE, seed=0)
    assert len(history) == 2
    # A real drop, not float noise: without optimiser steps the ratio is 1 (reviewer mutation, T29).
    assert history[-1] < 0.9 * history[0]


def test_save_and_load_gives_identical_predictions(tmp_path):
    rng = np.random.default_rng(4)
    x_db, _, _, _ = make_batch(rng, n=4)
    x, w, _ = cnn_features(x_db)
    xt, wt = torch.from_numpy(x), torch.from_numpy(w)
    torch.manual_seed(0)
    model = tiny_model().eval()
    with torch.no_grad():
        before = model(xt, wt)["y_hat"].numpy()
    config = {"type": "cnn", "in_channels": 3, "channels": 8, "blocks": 2}
    save_checkpoint(model, tmp_path / "model.pt", config)
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = load_model(tmp_path, device=DEVICE)
    with torch.no_grad():
        after = loaded(xt, wt)["y_hat"].numpy()
    np.testing.assert_array_equal(before, after)
    y_hat, presence = predict_windows(loaded, x_db, device=DEVICE)
    np.testing.assert_allclose(y_hat, after, atol=1e-6)
    assert presence.shape == (len(x_db),)


def test_cnn_features_missing_cells_are_zero_and_mask_channel():
    rng = np.random.default_rng(5)
    x_db, _, observed, _ = make_batch(rng, n=2)
    x, w, obs = cnn_features(x_db)
    assert x.shape == (2, 3, N_MINUTES, N_BANDS)
    assert x.dtype == np.float32 and w.dtype == np.float32
    assert np.array_equal(obs, observed)
    missing = ~observed
    assert (x[:, 0][missing] == 0).all() and (x[:, 1][missing] == 0).all()
    assert (x[:, 2][missing] == 0).all()
    assert np.allclose(x[:, 2][observed], 1.0)
    assert np.allclose(w.sum(axis=(1, 2)), 1.0)


def test_cnn_loss_is_finite_and_parts_present():
    rng = np.random.default_rng(6)
    x_db, s, observed, y = make_batch(rng, n=8)
    x, w, _ = cnn_features(x_db)
    xt, wt = torch.from_numpy(x), torch.from_numpy(w)
    st, yt = torch.from_numpy(s), torch.from_numpy(y)
    ot = torch.from_numpy(observed)
    model = tiny_model()
    out = model(xt, wt)
    loss, parts = cnn_loss(out, yt, st, ot, wt)
    assert torch.isfinite(loss)
    assert set(parts) == {"y", "cell", "presence"}


def test_cell_loss_is_per_window_weighted_error_averaged_over_windows():
    # Two windows, one cell error each. w sums to 1 per window, so the cell term must be the mean of
    # the per-window sums of w * err^2, whatever the number of observed cells (regression: T29 review).
    shape = (2, N_MINUTES, N_BANDS)
    observed = np.ones(shape, dtype=bool)
    observed[1, :, 10:] = False
    w = np.zeros(shape, dtype=np.float32)
    w[0] = 1.0 / (N_MINUTES * N_BANDS)
    w[1, :, :10] = 1.0 / (N_MINUTES * 10)
    s = np.zeros(shape, dtype=np.float32)
    s_hat = np.zeros(shape, dtype=np.float32)
    s_hat[0] = 0.5
    s_hat[1, :, :10] = 0.2
    out = {"y_hat": torch.zeros(2), "s_hat": torch.from_numpy(s_hat), "presence_logit": torch.zeros(2)}
    _, parts = cnn_loss(out, torch.zeros(2), torch.from_numpy(s), torch.from_numpy(observed), torch.from_numpy(w))
    np.testing.assert_allclose(float(parts["cell"]), (0.25 + 0.04) / 2, rtol=1e-5)


def test_presence_loss_does_not_reach_shared_layers():
    rng = np.random.default_rng(5)
    x_db, _, _, _ = make_batch(rng, n=4)
    x, w, _ = cnn_features(x_db)
    model = tiny_model()
    out = model(torch.from_numpy(x), torch.from_numpy(w))
    out["presence_logit"].sum().backward()
    shared = [p for name, p in model.named_parameters() if not name.startswith("presence_head")]
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in shared)
    assert torch.count_nonzero(model.presence_head.weight.grad) > 0


def test_train_cnn_rejects_a_gbm_validation_archive(tmp_path):
    import pytest
    from train_cnn import check_cnn_logo

    gbm = tmp_path / "gbm.npz"
    np.savez(gbm, settings=np.asarray(json.dumps({"simulator": "v5", "drop_static_features": False})))
    with pytest.raises(ValueError, match="logo_cnn"):
        check_cnn_logo(gbm)
    cnn = tmp_path / "cnn.npz"
    np.savez(cnn, settings=np.asarray(json.dumps({"model": "cnn"})))
    check_cnn_logo(cnn)


def test_checkpoint_with_a_torch_version_in_its_config_loads(tmp_path):
    # train_cnn.py records torch.__version__, a TorchVersion object that weights_only loading rejects.
    model = tiny_model()
    config = {"type": "cnn", "in_channels": 3, "channels": 8, "blocks": 2, "torch": torch.__version__}
    save_checkpoint(model, tmp_path / "model.pt", config)
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = load_model(tmp_path, device=DEVICE)
    for a, b in zip(model.state_dict().values(), loaded.state_dict().values(), strict=True):
        assert torch.equal(a, b.cpu())


# ---- CNN v2 (D27) ----

def v2_model(channels: int = 8) -> VesselCNN:
    from vessel.cnn import build_model
    return build_model("v2", channels=channels, blocks=3)


def test_v1_features_are_unchanged_by_the_v2_option():
    # v1 must stay the T29 input: window-median centring, no clipping, three channels (submissions 11, 12).
    rng = np.random.default_rng(10)
    x_db, _, observed, _ = make_batch(rng, n=3)
    x_db[0, 3, 4] = np.nanmedian(x_db[0]) + 100.0  # 10 after scaling: v1 does not clip it
    x, _, _ = cnn_features(x_db)
    assert x.shape[1] == 3
    centre = np.nanmedian(x_db.reshape(3, -1), axis=1)
    expected = np.where(observed, (x_db - centre[:, None, None]) / 10.0, 0.0)
    np.testing.assert_allclose(x[:, 0], expected, atol=1e-5)
    assert x[0, 0, 3, 4] > 9.9


def test_v2_features_centre_each_band_clip_and_add_band_position():
    rng = np.random.default_rng(11)
    x_db, _, observed, _ = make_batch(rng, n=3)
    x_db[1, 2, 7] = np.nanmax(x_db[1, :, 7]) + 200.0
    x, w, obs = cnn_features(x_db, version=2)
    assert x.shape == (3, 4, N_MINUTES, N_BANDS) and x.dtype == np.float32
    assert np.array_equal(obs, observed)
    for i in range(3):
        for band in range(N_BANDS):
            cells = observed[i, :, band]
            if cells.sum() >= 3:
                assert abs(np.median(x[i, 0, cells, band])) < 1e-5  # centred on the band median
    assert x[:, :2].min() >= -5.0 and x[:, :2].max() <= 6.0
    assert x[1, 0, 2, 7] == 6.0 and x[1, 1, 2, 7] == 6.0  # clipped, both level channels
    missing = ~observed
    assert (x[:, 0][missing] == 0).all() and (x[:, 1][missing] == 0).all() and (x[:, 2][missing] == 0).all()
    np.testing.assert_allclose(x[:, 3], np.broadcast_to(np.linspace(-1, 1, N_BANDS), x[:, 3].shape))
    np.testing.assert_allclose(w.sum(axis=(1, 2)), 1.0, rtol=1e-5)


def test_v2_inputs_ignore_a_static_per_band_recorder_offset():
    # The point of band-median centring: a fixed spectral colour (recorder or site) leaves the inputs unchanged.
    rng = np.random.default_rng(12)
    x_db, _, _, _ = make_batch(rng, n=2)
    colour = rng.uniform(-15, 15, size=N_BANDS)
    x2, _, _ = cnn_features(x_db, version=2)
    x2c, _, _ = cnn_features(x_db + colour, version=2)
    np.testing.assert_allclose(x2, x2c, atol=1e-5)
    x1, _, _ = cnn_features(x_db)
    x1c, _, _ = cnn_features(x_db + colour)
    assert np.abs(x1[:, 0] - x1c[:, 0]).max() > 0.5  # v1 sees the colour


def test_unknown_feature_version_is_refused():
    import pytest
    with pytest.raises(ValueError, match="feature version"):
        cnn_features(np.zeros((1, N_MINUTES, N_BANDS)), version=3)


def test_masked_pool_ignores_missing_cells():
    from vessel.cnn import masked_pool
    h = torch.zeros(2, 3, N_MINUTES, N_BANDS)
    mask = torch.zeros(2, N_MINUTES, N_BANDS, dtype=torch.bool)
    mask[:, :5, :5] = True
    h[:, :, :5, :5] = 2.0
    h[0, 1, 0, 0] = 4.0
    h[:, :, 10:, 10:] = 1000.0  # missing cells: must not reach the mean or the max
    pooled = masked_pool(h, mask)
    assert pooled.shape == (2, 6)
    np.testing.assert_allclose(pooled[1].numpy(), [2, 2, 2, 2, 2, 2])
    np.testing.assert_allclose(pooled[0].numpy(), [2, 2 + 2 / 25, 2, 2, 4, 2], rtol=1e-6)


def test_v2_model_layout_and_presence_wiring():
    model = v2_model().eval()
    assert [b.conv1.dilation for b in model.blocks] == [(1, 1), (2, 2), (3, 3)]
    assert [b.conv2.dilation for b in model.blocks] == [(1, 1), (2, 2), (3, 3)]
    assert model.presence_head.in_features == 16 and model.feature_version == 2
    rng = np.random.default_rng(13)
    x_db, _, observed, _ = make_batch(rng, n=4)
    x, w, _ = cnn_features(x_db, version=2)
    xt, wt = torch.from_numpy(x), torch.from_numpy(w)
    with torch.no_grad():
        out = model(xt, wt)
        h = model.stem(xt)
        for block in model.blocks:
            h = block(h)
        from vessel.cnn import masked_pool
        expected = model.presence_head(masked_pool(h, torch.from_numpy(observed))).squeeze(1)
    np.testing.assert_allclose(out["presence_logit"].numpy(), expected.numpy(), atol=1e-6)
    y_hat = out["y_hat"].numpy()
    assert np.all(y_hat >= 0) and np.all(y_hat <= 1)
    np.testing.assert_allclose(y_hat, (wt * out["s_hat"]).sum(dim=(1, 2)).numpy(), atol=1e-6)


def test_v2_offset_invariance_and_presence_detached():
    rng = np.random.default_rng(14)
    x_db, _, _, _ = make_batch(rng, n=4)
    model = v2_model().eval()
    y1, p1 = predict_windows(model, x_db, device=DEVICE)
    y2, p2 = predict_windows(model, x_db + 20.0, device=DEVICE)
    np.testing.assert_allclose(y1, y2, atol=1e-5)
    np.testing.assert_allclose(p1, p2, atol=1e-5)
    model.train()
    x, w, _ = cnn_features(x_db, version=2)
    out = model(torch.from_numpy(x), torch.from_numpy(w))
    out["presence_logit"].sum().backward()
    shared = [p for name, p in model.named_parameters() if not name.startswith("presence_head")]
    assert all(p.grad is None or torch.count_nonzero(p.grad) == 0 for p in shared)


def test_v2_training_lowers_loss_and_round_trips(tmp_path):
    from vessel.cnn import ARCHS
    rng = np.random.default_rng(15)
    x_db, s, observed, y = make_batch(rng, n=64)
    x, w, _ = cnn_features(x_db, version=2)
    data = {"x": torch.from_numpy(x), "w": torch.from_numpy(w), "s": torch.from_numpy(s),
            "y": torch.from_numpy(y), "observed": torch.from_numpy(observed)}
    torch.manual_seed(0)
    model = v2_model()
    history = fit_cnn(model, data, epochs=2, batch_size=16, lr=1e-2, weight_decay=0.0, device=DEVICE, seed=0)
    assert history[-1] < 0.9 * history[0]
    model.eval()
    # The config train_cnn.py writes for --arch v2; load_model must rebuild the same network and features.
    config = {"type": "cnn", "arch": "v2", **ARCHS["v2"], "channels": 8, "blocks": 3}
    save_checkpoint(model, tmp_path / "model.pt", config)
    (tmp_path / "config.json").write_text(json.dumps(config))
    loaded = load_model(tmp_path, device=DEVICE)
    assert loaded.feature_version == 2 and loaded.presence_pool == "masked_mean_max"
    before = predict_windows(model, x_db[:8], device=DEVICE)
    after = predict_windows(loaded, x_db[:8], device=DEVICE)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])


def test_train_cnn_k_must_come_from_the_same_architecture(tmp_path):
    import pytest
    from train_cnn import check_cnn_logo

    old = tmp_path / "v1.npz"  # written before D27: no arch key, v1 folds
    np.savez(old, settings=np.asarray(json.dumps({"model": "cnn"})))
    check_cnn_logo(old)
    check_cnn_logo(old, "v1")
    with pytest.raises(ValueError, match="v1 folds, not v2"):
        check_cnn_logo(old, "v2")
    new = tmp_path / "v2.npz"
    np.savez(new, settings=np.asarray(json.dumps({"model": "cnn", "arch": "v2"})))
    check_cnn_logo(new, "v2")
    with pytest.raises(ValueError, match="v2 folds, not v1"):
        check_cnn_logo(new)
