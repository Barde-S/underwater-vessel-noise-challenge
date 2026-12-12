"""Kaggle job: VTUAD v1.3.2 strict-interval WAVs -> 2-second band powers on the 25 Test bands.

Runs on Kaggle because the archives (4.6 GB) do not fit on the dev Mac. Only public data
(VTUAD, CC BY 4.0) is processed here. No challenge data is uploaded (decision D12).
`build.py` prepends `src/vessel/audio_bands.py` to this file, so the converter is the tested one.
"""

import hashlib
import io
import json
import os
import shutil
import time
import urllib.request
import zipfile

import numpy as np
from scipy.io import wavfile

RECORD = "https://zenodo.org/api/records/23037895/files/{}/content"
OUT = "/kaggle/working"
TMP = "/kaggle/tmp" if os.path.isdir("/kaggle") else "/tmp/vtuad"
VESSEL_PARTS = [f"vtuad_strict_wav_vessel.zip.part0{i}" for i in (1, 2, 3)]
VESSEL_SHA256 = "96564721a917d8b4dd161fdb90c66db917136786e6f4680028be6c6e03cf8ac6"
ARCHIVES = {"vessel": VESSEL_PARTS, "background": ["vtuad_strict_wav_background.zip"]}
LIMIT = int(os.environ.get("VTUAD_LIMIT", "0"))  # >0 processes only the first N clips (pilot)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fetch(names, target):
    """Download the named files and concatenate them into target, deleting each part as we go."""
    with open(target, "wb") as out:
        for name in names:
            part = os.path.join(TMP, name)
            log(f"download {name}")
            urllib.request.urlretrieve(RECORD.format(name), part)
            with open(part, "rb") as src:
                shutil.copyfileobj(src, out, length=16 << 20)
            os.remove(part)
    sha = hashlib.sha256()
    with open(target, "rb") as f:
        for block in iter(lambda: f.read(16 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def to_float(data):
    """Integer PCM -> float in [-1, 1). Absolute gain does not matter; the organisers discarded it."""
    if data.dtype.kind == "f":
        return data.astype(np.float64)
    return data.astype(np.float64) / float(np.iinfo(data.dtype).max)


def main():
    os.makedirs(TMP, exist_ok=True)
    log(f"disk free on {TMP}: {shutil.disk_usage(TMP).free / 1e9:.1f} GB")
    rows, powers = [], []
    for kind, names in ARCHIVES.items():
        archive = os.path.join(TMP, f"{kind}.zip")
        digest = fetch(names, archive)
        if kind == "vessel" and digest != VESSEL_SHA256:
            raise RuntimeError(f"vessel archive SHA-256 mismatch: {digest}")
        log(f"{kind} archive sha256 {digest}")
        with zipfile.ZipFile(archive) as zf:
            members = [m for m in zf.namelist() if m.lower().endswith(".wav")]
            if LIMIT:
                members = members[:LIMIT]
            for i, name in enumerate(members):
                raw = zf.read(name)
                rate, data = wavfile.read(io.BytesIO(raw))
                if data.ndim > 1:
                    data = data[:, 0]
                seg = segment_band_power(to_float(data), int(rate))  # noqa: F821 (inlined by build.py)
                rows.append({
                    "member": name,
                    "kind": kind,
                    "clip_uid": hashlib.sha256(raw).hexdigest()[:16],
                    "sample_rate": int(rate),
                    "dtype": str(data.dtype),
                    "n_samples": int(data.shape[0]),
                    "n_segments": int(seg.shape[0]),
                    "offset": int(sum(p.shape[0] for p in powers)),
                })
                powers.append(seg.astype(np.float32))
                if i % 50 == 0:
                    log(f"{kind} {i + 1}/{len(members)}")
        os.remove(archive)
    np.save(os.path.join(OUT, "vtuad_segment_power.npy"), np.concatenate(powers))
    with open(os.path.join(OUT, "vtuad_segments_manifest.json"), "w") as f:
        json.dump({"segment_seconds": SEGMENT_SECONDS, "clips": rows}, f)  # noqa: F821
    log(f"done: {len(rows)} clips, {sum(r['n_segments'] for r in rows)} segments")


main()
