"""Generate labelled 15 by 25 vessel mixtures from released backgrounds."""

from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from vessel.backgrounds import (
    BackgroundSampler,
    clean,
    load_site,
    split_sites,
    windows,
    windows_slotted,
)
from vessel.channel import ChannelConfig, random_channel
from vessel.grid import N_BANDS, N_MINUTES, db_to_energy, energy_to_db
from vessel.masks import MaskConfig, make_mask
from vessel.mixing import gain_for_share, mix
from vessel.passages import Passage, PassageBank, realise
from vessel.time_shapes import JITTER_MODES, shape


@dataclass(frozen=True)
class HardBackgroundConfig:
    ratio_min_db: float = -20.0
    ratio_max_db: float = 5.0
    envelope_probability: float = 0.5


BACKGROUND_CHANNEL_CONFIG = ChannelConfig(
    tilt_min_db_decade=-4.0, tilt_max_db_decade=3.0,
    corner_min_hz=20.0, corner_max_hz=100.0,
    low_cut_max_db_octave=8.0, low_cut_cap_db=12.0,
    ripple_sigma_min_db=0.5, ripple_sigma_max_db=2.0,
    ripple_cap_db=5.0,
)


@dataclass(frozen=True)
class GeneratorSpec:
    source: str
    time_mode: str
    channel: bool = True


GENERATORS = {
    "vtuad+place": GeneratorSpec("vtuad", "place"),
    "vtuad+minute_summary": GeneratorSpec("vtuad", "minute_summary"),
    "vtuad+spectrum_envelope": GeneratorSpec("vtuad", "spectrum_envelope"),
    "vtuad+tile_full": GeneratorSpec("vtuad", "tile_full"),
    "vtuad_ambient": GeneratorSpec("vtuad_ambient", "spectrum_envelope"),
    "parametric": GeneratorSpec("parametric", "spectrum_envelope"),
    "selfblend": GeneratorSpec("selfblend", "selfblend", False),
}
V3_GENERATORS = tuple(GENERATORS)
GENERATORS.update({
    "vtuad+two_spectrum": GeneratorSpec("vtuad", "two_spectrum"),
    "selfblend_recorded": GeneratorSpec("selfblend", "recorded", False),
    # Evaluation only (T25, D27 item 5): HearMyShip spectra from a recorder no model has seen.
    # No training generator list includes it; scripts/hearmyship_eval.py checks that.
    "hearmyship+spectrum_envelope": GeneratorSpec("hearmyship", "spectrum_envelope"),
})
EVALUATION_ONLY_SOURCES = frozenset({"hearmyship"})
AMBIENT_MODES = {
    "envelope": "spectrum_envelope",
    "tile": "tile_full",
    "mean_flat": "mean_flat",
    "mean_flat_drift": "mean_flat_drift",
}


def _draw_reference(rng: np.random.Generator, spec: GeneratorSpec,
                    banks: dict[str, PassageBank], sampler: BackgroundSampler,
                    background_site: int) -> tuple[Passage, int]:
    if spec.source == "selfblend":
        sites = sampler.sites[sampler.sites != background_site]
        if not len(sites):
            raise ValueError("selfblend needs a second SA site")
        site = int(rng.choice(sites))
        index = int(rng.choice(sampler.by_site[site]))
        energy = db_to_energy(sampler.X_db[index])
        return Passage(energy, "selfblend", f"sa-{site}-{index}"), site
    bank = banks.get(spec.source)
    if bank is None:
        if spec.source != "parametric":
            raise ValueError(f"missing bank for {spec.source}")
        bank = PassageBank()
    if not bank.passages and spec.source != "parametric":
        raise ValueError(f"empty bank for {spec.source}")
    return bank.draw(rng), -1


def _draw_generator(rng: np.random.Generator, weights: dict[str, float]) -> str:
    names = list(weights)
    values = np.asarray(list(weights.values()), dtype=float)
    if not names or not np.all(np.isfinite(values)) or np.any(values < 0) or values.sum() <= 0:
        raise ValueError("generator weights must be finite, nonnegative and nonzero")
    unknown = set(names) - GENERATORS.keys()
    if unknown:
        raise ValueError(f"unknown generators: {sorted(unknown)}")
    return str(rng.choice(names, p=values / values.sum()))


def _generate_v3(n: int, sampler: BackgroundSampler, banks: dict[str, PassageBank],
                 weights: dict[str, float], prior: TargetPrior, mask_config: MaskConfig | None,
                 seed: int, second_source_probability: float,
                 channel_config: ChannelConfig | None, hard_background_probability: float,
                 hard_background_config: HardBackgroundConfig,
                 background_channel_probability: float,
                 background_channel_config: ChannelConfig, ambient_mode: str,
                 jitter_mode: str, shared_draws: bool, two_spectrum_ambient: bool) -> dict:
    if not 0 <= second_source_probability <= 1:
        raise ValueError("second source probability must be in [0, 1]")
    if not 0 <= hard_background_probability <= 1 or not 0 <= background_channel_probability <= 1:
        raise ValueError("background probabilities must be in [0, 1]")
    if (not np.isfinite(hard_background_config.ratio_min_db)
            or not np.isfinite(hard_background_config.ratio_max_db)
            or hard_background_config.ratio_min_db > hard_background_config.ratio_max_db
            or not 0 <= hard_background_config.envelope_probability <= 1):
        raise ValueError("invalid hard background config")
    if ambient_mode not in AMBIENT_MODES:
        raise ValueError(f"unknown ambient mode {ambient_mode!r}")
    if jitter_mode not in JITTER_MODES:
        raise ValueError(f"unknown jitter mode {jitter_mode!r}")
    if shared_draws:
        streams = np.random.SeedSequence(seed).spawn(5)
        bg_rng, mask_rng, target_rng, ref_rng, aug_rng = map(np.random.default_rng, streams)
    else:
        # Preserve the v3 draw order for callers using a single seed.
        bg_rng = mask_rng = target_rng = ref_rng = aug_rng = np.random.default_rng(seed)
    X = np.empty((n, N_MINUTES, N_BANDS), dtype=float)
    y = np.empty(n)
    s = np.empty_like(X)
    observed = np.empty(X.shape, dtype=bool)
    keys = ("background_site", "recorder", "start", "n_missing_minutes",
            "mask_missing_cells", "passage_source", "passage_group", "crop_mode",
            "stretch_factor", "offset_s", "resolution_s", "gain", "generator",
            "reference_site", "second_generator", "second_reference_site",
            "contaminant_site", "contaminant_ratio_db", "contaminant_shape",
            "background_channel_applied")
    metadata = {key: [] for key in keys}
    for i in range(n):
        background, info = sampler.draw(bg_rng)
        finite = np.isfinite(background)
        site = int(info["site_id"])
        contaminant = None
        contaminant_site = -1
        contaminant_shape = ""
        ratio_db = float("nan")
        if hard_background_probability and aug_rng.random() < hard_background_probability:
            passage_c, contaminant_site = _draw_reference(
                aug_rng, GENERATORS["selfblend"], banks, sampler, site)
            use_envelope = aug_rng.random() < hard_background_config.envelope_probability
            contaminant_shape = "spectrum_envelope" if use_envelope else "recorded"
            contaminant, _ = shape(aug_rng, passage_c, contaminant_shape, jitter_mode=jitter_mode)
            ratio_db = float(aug_rng.uniform(hard_background_config.ratio_min_db,
                                             hard_background_config.ratio_max_db))
        apply_background_channel = bool(background_channel_probability and
                                        aug_rng.random() < background_channel_probability)
        if shared_draws:
            # Mask retries depend only on the background. If the resulting mask
            # hides a reference, retry the reference without changing the mask.
            for _ in range(100):
                mask = make_mask(mask_rng, mask_config)
                combined = mask & finite
                if combined.any():
                    break
            else:
                raise ValueError("background has no observed cells after 100 mask draws")
        name = _draw_generator(ref_rng, weights)
        second_name = _draw_generator(ref_rng, weights) if ref_rng.random() < second_source_probability else ""
        names = [name] + ([second_name] if second_name else [])
        for _ in range(100):
            added = np.zeros((N_MINUTES, N_BANDS))
            references = []
            for chosen in names:
                spec = GENERATORS[chosen]
                passage, reference_site = _draw_reference(ref_rng, spec, banks, sampler, site)
                mode = spec.time_mode
                if mode == "selfblend":
                    mode = str(ref_rng.choice(("spectrum_envelope", "recorded")))
                elif spec.source == "vtuad_ambient":
                    mode = AMBIENT_MODES[ambient_mode]
                ambient_passage = None
                if mode == "two_spectrum" and two_spectrum_ambient:
                    ambient_passage, _ = _draw_reference(
                        ref_rng, GENERATORS["vtuad_ambient"], banks, sampler, site)
                energy, placement = shape(ref_rng, passage, mode, jitter_mode=jitter_mode,
                                          ambient_passage=ambient_passage)
                if spec.channel:
                    energy = energy * random_channel(ref_rng, channel_config)[None, :]
                # Give independent references comparable starting energy. The shared
                # gain below still fixes the requested total share exactly.
                if len(names) > 1:
                    energy = energy / max(float(energy.sum()), np.finfo(float).tiny)
                added += energy
                references.append((passage, reference_site, placement))
            if not shared_draws:
                mask = make_mask(mask_rng, mask_config)
                combined = mask & finite
            if np.any(added[combined] > 0):
                break
        else:
            raise ValueError("reference has no observed positive energy after 100 draws")
        background_E = db_to_energy(background)
        if contaminant is not None:
            c_sum = float(np.sum(contaminant[combined]))
            if c_sum <= 0 or not np.isfinite(c_sum):
                raise ValueError("contaminant has no observed positive energy")
            b_sum = float(np.sum(background_E[combined]))
            contaminant = contaminant * (b_sum * 10**(ratio_db / 10) / c_sum)
            background_E = background_E + contaminant
        if apply_background_channel:
            background_E = background_E * random_channel(aug_rng, background_channel_config)[None, :]
        if contaminant is not None or apply_background_channel:
            background = energy_to_db(background_E)
        requested = prior.draw(target_rng)
        gain = gain_for_share(background_E, added, combined, requested)
        X[i], y[i], s[i] = mix(background, added, mask, requested)
        observed[i] = combined
        s[i, ~combined] = 0.0
        first, first_site, placement = references[0]
        row = {"background_site": site, "recorder": str(info["recorder"]),
               "start": str(info["start"]), "n_missing_minutes": int(info.get("n_missing_minutes", 0)),
               "mask_missing_cells": int(np.sum(~mask & np.isfinite(background))),
               "passage_source": first.source, "passage_group": first.group,
               **placement, "gain": gain, "generator": name,
               "reference_site": first_site, "second_generator": second_name,
               "second_reference_site": references[1][1] if second_name else -1,
               "contaminant_site": contaminant_site, "contaminant_ratio_db": ratio_db,
               "contaminant_shape": contaminant_shape,
               "background_channel_applied": apply_background_channel}
        for key in keys:
            metadata[key].append(row[key])
    return {"X_db": X, "y": y, "s": s, "observed": observed,
            "metadata": {key: np.asarray(value) for key, value in metadata.items()}}


@dataclass(frozen=True)
class TargetPrior:
    p0: float = 0.2
    family: str = "beta"
    a: float = 1.0
    b: float = 3.0
    log_snr_min_db: float = -25.0
    log_snr_max_db: float = 15.0

    @classmethod
    def named(cls, name: str) -> TargetPrior:
        if name not in TARGET_PRIORS:
            raise ValueError(f"unknown target prior {name!r}")
        return cls(**TARGET_PRIORS[name])

    def draw(self, rng: np.random.Generator) -> float:
        if not 0 <= self.p0 <= 1:
            raise ValueError("p0 must be in [0, 1]")
        if rng.random() < self.p0:
            return 0.0
        if self.family == "beta":
            return float(rng.beta(self.a, self.b))
        if self.family == "log_snr":
            ratio = 10**(rng.uniform(self.log_snr_min_db, self.log_snr_max_db) / 10)
            return float(ratio / (1 + ratio))
        raise ValueError(f"unknown target prior {self.family!r}")


TARGET_PRIORS = {
    "P_A": {"p0": 0.2},
    "P_B": {"p0": 0.5},
    "P_C": {"p0": 0.3, "family": "log_snr", "log_snr_min_db": -25, "log_snr_max_db": 18},
    "P_D": {"p0": 0.6, "family": "beta", "a": 1, "b": 3},
    "P_E": {"p0": 0.7, "family": "beta", "a": 1, "b": 3},
}


def generate(n: int, sampler: BackgroundSampler, bank: PassageBank,
             prior: TargetPrior | None = None, mask_config: MaskConfig | None = None,
             seed: int = 0, generator_weights: dict[str, float] | None = None,
             source_banks: dict[str, PassageBank] | None = None,
             second_source_probability: float = 0.15,
             channel_config: ChannelConfig | None = None,
             hard_background_probability: float = 0.0,
             hard_background_config: HardBackgroundConfig | None = None,
             background_channel_probability: float = 0.0,
             background_channel_config: ChannelConfig | None = None,
             *, ambient_mode: str = "envelope", jitter_mode: str = "iid",
             shared_draws: bool = False, two_spectrum_ambient: bool = False) -> dict:
    """Generate mixtures. Shared draws pair registry runs at the same seed.

    With two_spectrum_ambient enabled, each two-spectrum reference draws its
    quiet spectrum from source_banks["vtuad_ambient"] for the current split.
    """
    if n < 0:
        raise ValueError("n must be nonnegative")
    prior = TargetPrior() if prior is None else prior
    if generator_weights is not None:
        banks = {"vtuad": bank, **(source_banks or {})}
        return _generate_v3(n, sampler, banks, generator_weights, prior, mask_config,
                            seed, second_source_probability, channel_config,
                            hard_background_probability,
                            HardBackgroundConfig() if hard_background_config is None else hard_background_config,
                            background_channel_probability,
                            BACKGROUND_CHANNEL_CONFIG if background_channel_config is None
                            else background_channel_config,
                            ambient_mode, jitter_mode, shared_draws, two_spectrum_ambient)
    if shared_draws:
        raise ValueError("shared draws require generator weights")
    if two_spectrum_ambient:
        raise ValueError("two-spectrum ambient requires generator weights")
    rng = np.random.default_rng(seed)
    X = np.empty((n, N_MINUTES, N_BANDS), dtype=np.float64)
    y = np.empty(n)
    s = np.empty_like(X)
    observed = np.empty(X.shape, dtype=bool)
    metadata = {key: [] for key in ("background_site", "recorder", "start",
                                     "n_missing_minutes", "mask_missing_cells",
                                     "passage_source", "passage_group", "crop_mode",
                                     "stretch_factor", "offset_s", "resolution_s", "gain")}
    for i in range(n):
        background, info = sampler.draw(rng)
        passage = bank.draw(rng)
        for _ in range(100):
            added, placement = realise(rng, passage)
            mask = make_mask(rng, mask_config)
            combined = mask & np.isfinite(background)
            if np.any(np.nan_to_num(added, nan=0.0)[combined] > 0):
                break
        else:
            raise ValueError("passage has no observed positive energy after 100 draws")
        requested = prior.draw(rng)
        background_E = db_to_energy(background)
        gain = gain_for_share(background_E, added, combined, requested)
        X[i], y[i], s[i] = mix(background, added, mask, requested)
        observed[i] = combined
        for key, value in (("background_site", int(info["site_id"])),
                           ("recorder", str(info["recorder"])),
                           ("start", str(info["start"])),
                           ("n_missing_minutes", int(info.get("n_missing_minutes", 0))),
                           ("mask_missing_cells", int(np.sum(~mask & np.isfinite(background)))),
                           ("passage_source", passage.source),
                           ("passage_group", passage.group),
                           *placement.items(), ("gain", gain)):
            metadata[key].append(value)
    return {"X_db": X, "y": y, "s": s, "observed": observed,
            "metadata": {key: np.asarray(values) for key, values in metadata.items()}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout-sites", type=str, default="")
    parser.add_argument("--window-mode", choices=("strict", "slotted"), default="slotted")
    args = parser.parse_args()
    root = os.environ.get("VESSEL_DATA_ROOT")
    if not root:
        parser.error("VESSEL_DATA_ROOT is required")
    output = args.out.resolve()
    allowed = (Path(root).resolve() / "processed" / "sim", Path.cwd().resolve() / "outputs")
    if not any(output.is_relative_to(directory) for directory in allowed):
        parser.error("output must be under VESSEL_DATA_ROOT/processed/sim or ./outputs")
    started = time.perf_counter()
    all_X = []
    all_meta = []
    dropped = {}
    for path in sorted((Path(root) / "processed" / "sa_acoustics" / "acoustics").glob("*.parquet")):
        frame, counts = clean(load_site(path))
        strict_X, strict_meta = windows(frame)
        slotted_X, slotted_meta = windows_slotted(frame)
        if args.window_mode == "strict":
            X, meta = strict_X, strict_meta
        else:
            X, meta = slotted_X, slotted_meta
        all_X.append(X)
        all_meta.append(meta)
        dropped[path.stem] = {**counts, "strict_windows": len(strict_X),
                              "slotted_windows": len(slotted_X), "windows": len(X)}
    if not all_X:
        parser.error("no SA parquet files found")
    import pandas as pd
    X = np.concatenate(all_X)
    meta = pd.concat(all_meta, ignore_index=True)
    holdout = [int(x) for x in args.holdout_sites.split(",") if x]
    train = split_sites(meta, holdout, args.seed) == "train"
    sampler = BackgroundSampler(X[train], meta.loc[train].reset_index(drop=True), args.seed)
    prior = TargetPrior()
    mask_config = MaskConfig()
    result = generate(args.n, sampler, PassageBank(), prior, mask_config, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, **{key: value for key, value in result.items() if key != "metadata"},
                        **result["metadata"])
    summary = {"seed": args.seed, "n": args.n, "window_mode": args.window_mode,
               "holdout_sites": holdout,
               "prior": asdict(prior), "mask": asdict(mask_config),
               "site_counts": dropped, "generation_seconds": time.perf_counter() - started,
               "train_windows": int(train.sum()), "val_windows": int((~train).sum()),
               "y": {"mean": float(result["y"].mean()), "median": float(np.median(result["y"])),
                     "zero_rate": float(np.mean(result["y"] == 0))},
               "missing_rate": {"background": float(np.mean(result["metadata"]["n_missing_minutes"]) / N_MINUTES),
                                "mask": float(np.mean(result["metadata"]["mask_missing_cells"]) / (N_MINUTES * N_BANDS)),
                                "mean": float((~result["observed"]).mean()),
                                "max": float((~result["observed"]).mean(axis=(1, 2)).max())}}
    modes, counts = np.unique(result["metadata"]["crop_mode"], return_counts=True)
    summary["passage_modes"] = dict(zip(modes.tolist(), counts.tolist()))
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
