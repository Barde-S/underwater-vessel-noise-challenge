"""Load VTUAD two-second band powers and clip metadata."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from vessel.grid import N_BANDS
from vessel.passages import Passage, PassageBank

LOGGER = logging.getLogger(__name__)


def _load(directory: str | Path, metadata_csv: str | Path) -> tuple[PassageBank, PassageBank]:
    directory = Path(directory)
    manifest = json.loads((directory / "vtuad_segments_manifest.json").read_text())
    if manifest.get("segment_seconds") != 2:
        raise ValueError("VTUAD manifest must contain two-second segments")
    power = np.load(directory / "vtuad_segment_power.npy", mmap_mode="r", allow_pickle=False)
    if power.ndim != 2 or power.shape[1] != N_BANDS:
        raise ValueError("VTUAD power array must have 25 bands")
    metadata = pd.read_csv(metadata_csv, dtype={"clip_uid": str})
    required = {"clip_uid", "label", "MMSI", "path"}
    if not required <= set(metadata):
        raise ValueError(f"VTUAD metadata missing {sorted(required - set(metadata))}")
    # The strict-interval WAVs are re-cut, so their byte hashes differ from metadata clip_uid
    # (0 of 525 match). Join on "<folder>/<file name>" instead, which matched all 525 clips.
    metadata["key"] = metadata["path"].str.replace("./", "", regex=False)
    if metadata.key.duplicated().any():
        raise ValueError("duplicate path in VTUAD metadata")
    by_key = metadata.set_index("key")
    vessels, backgrounds = [], []
    seen = set()
    for clip in manifest["clips"]:
        key = f"{clip['kind']}/{str(clip['member']).rsplit('/', 1)[-1]}"
        if key in seen:
            raise ValueError(f"duplicate clip in manifest: {key}")
        seen.add(key)
        if key not in by_key.index:
            raise ValueError(f"unmatched VTUAD clip: {key}")
        offset, count = int(clip["offset"]), int(clip["n_segments"])
        if offset < 0 or count < 1 or offset + count > len(power):
            raise ValueError(f"invalid segment range for {key}")
        row = by_key.loc[key]
        uid = str(row["clip_uid"])
        # Guard the join: a strict clip lasts exactly its AIS interval (verified for all 525).
        if {"utc_begin", "utc_end"} <= set(metadata) and "n_samples" in clip:
            span = (pd.Timestamp(row["utc_end"]) - pd.Timestamp(row["utc_begin"])).total_seconds()
            audio = clip["n_samples"] / clip["sample_rate"]
            if abs(audio - span) > 2:
                raise ValueError(f"{key}: audio lasts {audio:.0f} s but its AIS interval is {span:.0f} s")
        kind = clip["kind"]
        label = str(row["label"]).strip().lower()
        energy = np.asarray(power[offset:offset + count], dtype=float)
        if kind == "vessel" and label != "background":
            try:
                mmsi = int(row["MMSI"])
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"missing or invalid MMSI for {uid}") from exc
            vessels.append(Passage(energy, "vtuad", f"mmsi-{mmsi}", resolution_s=2))
        elif kind == "background" or label == "background":
            backgrounds.append(Passage(energy, "vtuad-background", f"clip-{uid}",
                                       resolution_s=2))
        else:
            raise ValueError(f"unknown VTUAD clip kind {kind!r} for {uid}")
    LOGGER.info("VTUAD loaded %d vessel clips and %d background clips",
                len(vessels), len(backgrounds))
    return PassageBank(vessels), PassageBank(backgrounds)


def load_vtuad(directory: str | Path, metadata_csv: str | Path) -> PassageBank:
    """Return vessel clips only; the bank length reports the vessel count."""
    return _load(directory, metadata_csv)[0]


def load_vtuad_backgrounds(directory: str | Path, metadata_csv: str | Path) -> PassageBank:
    """Return ONC ambient clips separately from vessel passages."""
    return _load(directory, metadata_csv)[1]
