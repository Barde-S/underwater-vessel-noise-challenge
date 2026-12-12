"""D28: the data seed changes the simulated training draws and nothing else.

LightGBM runs only in subprocesses, never next to torch in this pytest process (T31).
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from test_hearmyship import ENV, ROOT, build_root


def test_training_seed_keeps_the_earlier_seeds_at_data_seed_zero():
    from logo_validation import DATA_SEED_STRIDE, training_seed
    for base in (0, 7, 1007):
        for i in range(10):
            assert training_seed(base, i) == base + i * 101
            assert training_seed(base, i, 0) == base + i * 101
            assert training_seed(base, i, 3) == base + i * 101 + 3 * DATA_SEED_STRIDE
    with pytest.raises(ValueError):
        training_seed(0, 0, -1)


def test_training_seeds_never_meet_the_validation_seed_or_each_other():
    from logo_validation import training_seed
    for base in (0, 7):
        seeds = [training_seed(base, i, d) for d in range(5) for i in range(10)]
        assert len(set(seeds)) == len(seeds)
        assert base + 10000 not in seeds


COMMON = ["--n-train", "40", "--n-val", "60", "--simulator", "v5", "--prior", "P_E"]


def run(root, script, *args, check=True):
    return subprocess.run([sys.executable, str(ROOT / script), *args], check=check, cwd=root,
                          env={**ENV, "VESSEL_DATA_ROOT": str(root)}, capture_output=True, text=True)


@pytest.fixture(scope="module")
def seeded(tmp_path_factory):
    root = build_root(tmp_path_factory.mktemp("ds"))
    run(root, "scripts/logo_validation.py", "--out", str(root / "out/ds0.json"), *COMMON)
    run(root, "scripts/logo_validation.py", "--out", str(root / "out/ds0x.json"), "--data-seed", "0", *COMMON)
    run(root, "scripts/logo_validation.py", "--out", str(root / "out/ds1.json"), "--data-seed", "1", *COMMON)
    return root


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def test_data_seed_changes_training_but_not_validation(seeded):
    ds0, ds1 = arrays(seeded / "out/ds0.npz"), arrays(seeded / "out/ds1.npz")
    folds = [key[:-3] for key in ds0 if key.endswith("__y")]
    assert "all" in folds and len(folds) > 3
    for fold in folds:
        np.testing.assert_array_equal(ds0[f"{fold}__y"], ds1[f"{fold}__y"])  # same validation windows
    assert any(ds0[f"{f}__centre"][0] != ds1[f"{f}__centre"][0] for f in folds)  # other training draws
    assert np.abs(ds0["all__pred"] - ds1["all__pred"]).max() > 1e-6
    assert json.loads(ds1["settings"].item())["data_seed"] == 1
    assert json.loads(ds0["settings"].item())["data_seed"] == 0
    report = json.loads((seeded / "out/ds1.json").read_text())
    assert report["validation_seed"] == json.loads((seeded / "out/ds0.json").read_text())["validation_seed"]


def test_data_seed_zero_is_the_default_run(seeded):
    ds0, explicit = arrays(seeded / "out/ds0.npz"), arrays(seeded / "out/ds0x.npz")
    assert ds0.keys() == explicit.keys()
    for key in ds0:
        np.testing.assert_array_equal(ds0[key], explicit[key])


def test_logo_validation_refuses_a_negative_data_seed(seeded):
    out = run(seeded, "scripts/logo_validation.py", "--out", str(seeded / "out/neg.json"), "--data-seed", "-1",
              *COMMON, check=False)
    assert out.returncode != 0 and "data seed" in out.stderr


def train(root, logo, out, *extra, check=True):
    return run(root, "scripts/train_v3.py", "--simulator", "v5", "--prior", "P_E", "--logo", str(logo),
               "--k-rule", "regret_vtuad", "--n-per-generator", "30", "--out", str(out), *extra, check=check)


def test_train_v3_uses_the_data_seed_and_checks_the_archive(seeded):
    train(seeded, seeded / "out/ds0.npz", seeded / "m0")
    train(seeded, seeded / "out/ds1.npz", seeded / "m1", "--data-seed", "1")
    r0 = json.loads((seeded / "m0/report.json").read_text())
    r1 = json.loads((seeded / "m1/report.json").read_text())
    assert (r0["data_seed"], r1["data_seed"]) == (0, 1)
    assert r0["train_mean"] != r1["train_mean"]
    assert (seeded / "m0/share.txt").read_text() != (seeded / "m1/share.txt").read_text()
    wrong = train(seeded, seeded / "out/ds0.npz", seeded / "bad", "--data-seed", "1", check=False)
    assert wrong.returncode != 0 and "data_seed" in wrong.stderr
    wrong = train(seeded, seeded / "out/ds1.npz", seeded / "bad", check=False)
    assert wrong.returncode != 0 and "data_seed" in wrong.stderr


def test_load_logo_reads_older_archives_as_data_seed_zero(tmp_path):
    from logo_validation import simulator_options
    from train_v3 import load_logo
    old = tmp_path / "old.npz"  # written before D28: no data_seed key
    settings = expected_settings()
    names = settings["validation_generators"]
    fields = {f"{n}__{f}": np.zeros(2) for n in names for f in ("y", "pred", "centre")}
    np.savez(old, settings=np.asarray(json.dumps(settings)), **fields)
    load_logo(old, "v5", "P_E", simulator_options("v5"))
    with pytest.raises(ValueError, match="data_seed"):
        load_logo(old, "v5", "P_E", simulator_options("v5"), data_seed=2)
    new = tmp_path / "new.npz"
    np.savez(new, settings=np.asarray(json.dumps({**settings, "data_seed": 2})), **fields)
    load_logo(new, "v5", "P_E", simulator_options("v5"), data_seed=2)


def expected_settings():
    from dataclasses import asdict

    from logo_validation import (
        recorded_settings,
        simulator_options,
        training_generators,
        validation_generators,
    )

    from vessel.simulate import TargetPrior
    return {"simulator": "v5", "prior": "P_E", "prior_config": asdict(TargetPrior.named("P_E")),
            "simulator_options": recorded_settings(simulator_options("v5")),
            "training_generators": list(training_generators("v5")),
            "validation_generators": list(validation_generators("v5")), "drop_static_features": False}
