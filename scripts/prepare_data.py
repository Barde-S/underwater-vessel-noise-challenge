"""Prepare the raw inputs that the pipeline reads under $VESSEL_DATA_ROOT (rule 3.5).

sa:             extract the Zindi download raw/South_African_Real_Acoustics.zip into
                processed/sa_acoustics and check every file against the organisers' SHA256SUMS.txt.
vtuad-metadata: download VTUAD v1.3.2 metadata.csv from Zenodo into processed/vtuad and check
                its SHA-256. The VTUAD band powers come from the Kaggle job in kaggle/vtuad_bands.

Usage: VESSEL_DATA_ROOT=... python scripts/prepare_data.py sa
       VESSEL_DATA_ROOT=... python scripts/prepare_data.py vtuad-metadata
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

SUMS = "SHA256SUMS.txt"
SA_ZIP = "raw/South_African_Real_Acoustics.zip"
SA_DIR = "processed/sa_acoustics"
VTUAD_URL = "https://zenodo.org/api/records/23037895/files/metadata.csv/content"
# SHA-256 of the metadata.csv used for every model (checked against the stored copy on 2026-12-01).
VTUAD_METADATA_SHA256 = "7fcc57ddf4fd2e41c99d8694088fdeea9add9606a6cf2519b50f43aa9dedb34a"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_sums(path: Path) -> dict[str, str]:
    """Parse `<sha256>  <relative path>` lines (sha256sum format; a leading * marks binary mode)."""
    sums = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        name = name.removeprefix("*").removeprefix("./")
        if len(digest) != 64 or name in sums:
            raise ValueError(f"bad line in {path.name}: {line!r}")
        sums[name] = digest.lower()
    if not sums:
        raise ValueError(f"{path.name} lists no files")
    return sums


def verify_tree(folder: Path) -> int:
    """Every file must match SHA256SUMS.txt, and every file present must be listed in it."""
    sums = read_sums(folder / SUMS)
    present = {p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()} - {SUMS}
    if missing := sorted(set(sums) - present):
        raise ValueError(f"files listed in {SUMS} are missing: {missing}")
    if unlisted := sorted(present - set(sums)):
        raise ValueError(f"files not listed in {SUMS}: {unlisted}")
    if bad := sorted(name for name, digest in sums.items() if sha256(folder / name) != digest):
        raise ValueError(f"SHA-256 mismatch: {bad}")
    return len(sums)


def extract_sa(archive: Path, target: Path) -> int:
    """Extract the zip so that SHA256SUMS.txt lands at target/SHA256SUMS.txt, then verify."""
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"{target} is not empty; remove it first")
    with zipfile.ZipFile(archive) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        roots = [n for n in names if PurePosixPath(n).name == SUMS]
        if len(roots) != 1:
            raise ValueError(f"expected one {SUMS} in {archive.name}, found {roots}")
        prefix = PurePosixPath(roots[0]).parent
        tmp = target.with_name(target.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        for name in names:
            path = PurePosixPath(name)
            if prefix.parts and not path.is_relative_to(prefix):
                continue  # for example __MACOSX/ entries that a Mac adds next to the data folder
            rel = path.relative_to(prefix) if prefix.parts else path
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"unsafe path in zip: {name}")
            out = tmp / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(out, "wb") as dst:
                shutil.copyfileobj(src, dst)
    count = verify_tree(tmp)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.rmdir()
    tmp.rename(target)
    return count


def fetch_checked(url: str, target: Path, expected: str) -> None:
    """Download to a temporary name and keep the file only if its SHA-256 matches."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".partial")
    urllib.request.urlretrieve(url, tmp)
    if (digest := sha256(tmp)) != expected:
        tmp.unlink()
        raise ValueError(f"{target.name}: SHA-256 {digest} does not match {expected}")
    tmp.replace(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("sa", "vtuad-metadata"))
    args = parser.parse_args()
    root = Path(os.environ["VESSEL_DATA_ROOT"])
    if args.step == "sa":
        print(f"verified {extract_sa(root / SA_ZIP, root / SA_DIR)} files against {SUMS}")
    else:
        fetch_checked(VTUAD_URL, root / "processed/vtuad/metadata.csv", VTUAD_METADATA_SHA256)
        print("metadata.csv downloaded and verified")


if __name__ == "__main__":
    main()
