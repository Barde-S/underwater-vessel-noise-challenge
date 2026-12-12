"""Validation and final-training checks with a tiny simulated fold archive."""

import importlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from vessel.simulate import V3_GENERATORS, TargetPrior


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("logo_validation"), importlib.import_module("train_v3")


def test_share_binned_auc_compares_each_positive_bin_with_zeros(scripts):
    logo, _ = scripts
    y = np.array([0, 0, 0.03, 0.05, 0.15, 0.30, 0.31, 1.0])
    predicted = np.array([0.3, 0.6, 0.1, 0.5, 0.7, 0.4, 0.6, 1.0])
    assert list(logo.auc_by_share(y, predicted).values()) == [0.25, 1, 0.5, 0.875]
    assert list(logo.auc_by_share(y[:3], predicted[:3]).values()) == [0, None, None, None]
    assert list(logo.auc_by_share(y[2:], predicted[2:]).values()) == [None] * 4


def test_training_and_validation_presets(scripts):
    logo, _ = scripts
    for version, names, modes in (
        ("v3", V3_GENERATORS, ("envelope", "iid")),
        ("v5", (*V3_GENERATORS, "vtuad+two_spectrum"), ("mean_flat", "correlated")),
        ("v5_1", (*V3_GENERATORS, "vtuad+two_spectrum"), ("mean_flat_drift", "correlated_v5_1")),
    ):
        assert logo.training_generators(version) == names
        assert logo.validation_generators(version) == (*names, "selfblend_recorded")
        options = logo.simulator_options(version)
        assert (options["ambient_mode"], options["jitter_mode"]) == modes
        assert options["hard_background_probability"] == options["background_channel_probability"] == 0
        if version == "v5_1":
            assert options["two_spectrum_ambient"] is True
        else:
            assert "two_spectrum_ambient" not in options  # Existing LOGO archives omit this key.


@pytest.mark.parametrize("version", ["v3", "v5", "v5_1"])
def test_load_logo_requires_matching_complete_folds_and_excludes_all(scripts, tmp_path, version):
    logo, train = scripts
    options = logo.simulator_options(version)
    path = tmp_path / "folds.npz"
    names = logo.validation_generators(version)
    settings = {"prior": "P_B", "simulator": version, "prior_config": asdict(TargetPrior.named("P_B")),
                "simulator_options": logo.recorded_settings(options),
                "training_generators": logo.training_generators(version), "validation_generators": names,
                "drop_static_features": True}
    arrays = {f"{name}__{field}": np.array(values)
              for name in (*names, "all")
              for field, values in (("y", [0, 0.3]), ("pred", [0.1, 0.2]), ("centre", [0.15, 0.15]))}
    np.savez(path, settings=json.dumps(settings), **arrays)
    folds, drop_static = train.load_logo(path, version, "P_B", options)
    assert set(folds) == set(names) and drop_static
    np.testing.assert_array_equal(folds["selfblend_recorded"][1], [0.1, 0.2])
    with pytest.raises(ValueError, match="prior"):
        train.load_logo(path, version, "P_D", options)
    other_version = "v5" if version == "v5_1" else "v5_1"
    with pytest.raises(ValueError, match="simulator"):
        train.load_logo(path, other_version, "P_B", logo.simulator_options(other_version))
    del arrays["selfblend_recorded__centre"]
    np.savez(path, settings=json.dumps(settings), **arrays)
    with pytest.raises(ValueError, match="missing held-out fold"):
        train.load_logo(path, version, "P_B", options)


def test_choose_logo_k_default_rule_is_regret_over_all_folds(scripts, monkeypatch):
    # The earlier version of this test covered a fallback for the time before T24 (no
    # criterion argument). T24 is merged, so the fallback is gone; the default rule is tested.
    _, train = scripts
    folds = {"fold": (np.array([0, 0.3]), np.array([0.1, 0.2]), 0.15)}

    def with_regret(actual, grid=None, criterion="worst_rmse"):
        assert actual is folds and grid is None and criterion == "regret"
        return 0.24, {"worst_fold": "fold"}

    monkeypatch.setattr(train, "choose_k", with_regret)
    assert train.choose_logo_k(folds) == (0.24, "regret_all", {"worst_fold": "fold"})


def test_model_seed_changes_only_the_lightgbm_seed(scripts):
    logo, _ = scripts
    assert logo.lgb_params() == logo.PARAMS
    params = logo.lgb_params(3)
    assert params["seed"] == 3
    assert {k: v for k, v in params.items() if k != "seed"} == {k: v for k, v in logo.PARAMS.items() if k != "seed"}
    assert logo.PARAMS["seed"] == 0  # earlier models stay reproducible


# LightGBM runs in a subprocess, never next to torch in this pytest process (T31).
SEED_SCRIPT = """
import sys, numpy as np, lightgbm as lgb
from logo_validation import lgb_params
rng = np.random.default_rng(0)
x = rng.normal(size=(2000, 20)); y = x[:, 0] + 0.5 * x[:, 1] ** 2 + rng.normal(scale=0.5, size=2000)
preds = [lgb.train(lgb_params(s), lgb.Dataset(x, label=y), 50).predict(x[:200]) for s in (0, 0, 1)]
print(float(np.abs(preds[0] - preds[1]).max()), float(np.abs(preds[0] - preds[2]).max()))
"""


def test_model_seed_gives_a_different_lightgbm_model():
    import os
    import subprocess
    import sys
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": f"{root / 'src'}{os.pathsep}{root / 'scripts'}", "PYTHONDONTWRITEBYTECODE": "1"}
    out = subprocess.run([sys.executable, "-c", SEED_SCRIPT], cwd=root, env=env, capture_output=True, text=True,
                         check=True)
    same, different = map(float, out.stdout.split())
    assert same == 0.0
    assert different > 1e-3
