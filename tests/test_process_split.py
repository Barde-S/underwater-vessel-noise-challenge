"""LightGBM and PyTorch must not load in one process: on macOS a CPU convolution then segfaults and
LightGBM training hangs (found 2026-12-01, T31). The CNN entry points must load torch only."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def loaded_modules(code: str) -> set[str]:
    env = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'scripts'}"}
    out = subprocess.run([sys.executable, "-c", code + "\nimport sys; print(' '.join(sys.modules))"],
                         capture_output=True, text=True, check=True, env=env, cwd=ROOT)
    return set(out.stdout.split())


@pytest.mark.parametrize("module", ["logo_cnn", "train_cnn", "predict", "blend"])
def test_cnn_entry_points_do_not_load_lightgbm(module):
    assert "lightgbm" not in loaded_modules(f"import {module}")


def test_gbm_entry_points_do_not_load_torch():
    assert "torch" not in loaded_modules("import logo_validation, train_v3")


def test_blend_loads_neither_library():
    loaded = loaded_modules("import blend")
    assert "torch" not in loaded and "lightgbm" not in loaded
