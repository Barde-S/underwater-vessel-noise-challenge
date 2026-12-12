"""Kaggle check for scripts/prepare_data.py on the real files (T34).

The Zindi zip is not on Kaggle (Kaggle unpacked it), so this job zips the mounted folder with the
same layout, runs `prepare_data.py sa` on it and compares every extracted file with the mount. It
then downloads VTUAD metadata.csv with `prepare_data.py vtuad-metadata` and compares it with the
mounted copy. Usage: python kaggle/runner/build.py --name uvn-prepare-check --job kaggle/runner/check_prepare.py
"""

import filecmp
import glob
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]


def one(pattern):
    hits = sorted(glob.glob(pattern, recursive=True))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {pattern}, found {hits}")
    return Path(hits[0])


mount = one("/kaggle/input/**/South_African_Real_Acoustics/SHA256SUMS.txt").parent
root = Path(tempfile.mkdtemp())
archive = root / "raw/South_African_Real_Acoustics.zip"
archive.parent.mkdir(parents=True)
files = sorted(p for p in mount.rglob("*") if p.is_file())
with zipfile.ZipFile(archive, "w") as zf:
    for path in files:
        zf.write(path, f"{mount.name}/{path.relative_to(mount).as_posix()}")
env = {**os.environ, "VESSEL_DATA_ROOT": str(root)}
for step in ("sa", "vtuad-metadata"):
    subprocess.run([sys.executable, str(CODE / "scripts/prepare_data.py"), step], env=env, check=True)
out = root / "processed/sa_acoustics"
same = [filecmp.cmp(p, out / p.relative_to(mount), shallow=False) for p in files]
print(f"sa: {sum(same)} of {len(files)} extracted files equal the mount")
meta = filecmp.cmp(root / "processed/vtuad/metadata.csv", one("/kaggle/input/**/metadata.csv"), shallow=False)
print(f"vtuad metadata.csv equals the mount: {meta}")
if not all(same) or not meta:
    raise SystemExit("prepare_data output differs from the data used for the models")
