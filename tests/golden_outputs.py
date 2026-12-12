"""Stored simulator outputs for the golden-output tests (T37).

The arrays in data/golden_simulator.npz are the outputs that tests/test_simulator_v4.py and
tests/test_simulator_v5_1.py froze as SHA-256 digests on macOS arm64 (before the v4 and T26 changes).
Each golden test first checks that the stored arrays still hash to its recorded digest, so the file
is the frozen output, then compares the current output with the stored arrays.

Floats are compared with a tolerance because math libraries and SIMD paths differ across platforms.
On Kaggle Linux x86-64 the same code gave identical shapes, NaN positions, integers and strings, and
floats within a relative 7.3e-14 of the macOS values (T37), so the raw-byte digests failed there.
RTOL is about 10,000 times that noise and still far below any real change in the simulator.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

PATH = Path(__file__).with_name("data") / "golden_simulator.npz"
RTOL, ATOL = 1e-9, 1e-12
_STORED: dict[str, np.ndarray] = {}


def stored() -> dict[str, np.ndarray]:
    if not _STORED:
        with np.load(PATH, allow_pickle=False) as archive:
            _STORED.update({key: archive[key] for key in archive.files})
    return _STORED


def digest(arrays) -> str:
    checksum = hashlib.sha256()
    for array in arrays:
        checksum.update(array.tobytes())
    return checksum.hexdigest()


def assert_matches(actual, expected: np.ndarray, label: str) -> None:
    actual = np.asarray(actual)
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, (
        f"{label}: {actual.dtype}{actual.shape} != {expected.dtype}{expected.shape}")
    if expected.dtype.kind == "f":
        np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=True, err_msg=label)
    else:
        np.testing.assert_array_equal(actual, expected, err_msg=label)
