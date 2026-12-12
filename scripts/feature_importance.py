"""Which feature families drive a stored LightGBM model (write-up interpretability, T35). Reads no data.

Usage: python scripts/feature_importance.py --model models/v5_E_vtuadk --out out/importance_v5_E.json
Gain is LightGBM's total split gain; it shows what the model uses, not what causes the target.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

N_LOW_BANDS = 16  # bands 0 to 15: 31.6 Hz to 1 kHz

FAMILIES = (
    ("floor excess (energy above each band's floor)", r"^floor_excess_"),
    ("per-band time variation (rise, range, std)", r"^b\d\d_(rise|range|std)$"),
    ("per-band level relative to the window median", r"^b\d\d_mean$"),
    ("per-band share of window energy", r"^b\d\d_energy_share$"),
    ("minute energy concentration and timing", r"^(minute_share_rank\d\d|top\d_share|peak_minute|peak_edge_distance|trend_corr)$"),
    ("band-group rise, share and correlation", r"^(low|mid|high)_(rise|energy_share)$|^corr_"),
    ("spectral slope", r"^slope_"),
    ("missing data", r"^missing_"),
)


def family(name: str) -> str:
    for label, pattern in FAMILIES:
        if re.match(pattern, name):
            return label
    raise ValueError(f"feature {name!r} has no family")


def summarise(names: list[str], gains: list[float]) -> dict:
    total = sum(gains) or 1.0
    by_family: dict[str, float] = {}
    by_region = {"bands <= 1 kHz": 0.0, "bands > 1 kHz": 0.0}
    for name, gain in zip(names, gains, strict=True):
        by_family[family(name)] = by_family.get(family(name), 0.0) + gain / total
        if match := re.match(r"^b(\d\d)_", name):
            by_region["bands <= 1 kHz" if int(match.group(1)) < N_LOW_BANDS else "bands > 1 kHz"] += gain / total
    top = sorted(zip(names, gains, strict=True), key=lambda pair: -pair[1])[:10]
    return {"family_gain_share": dict(sorted(by_family.items(), key=lambda kv: -kv[1])),
            "per_band_gain_share_by_region": by_region,
            "top10": [{"feature": n, "gain_share": g / total} for n, g in top]}


def main() -> None:
    import lightgbm as lgb

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = {"model": args.model.name}
    for head in ("share", "detector"):
        booster = lgb.Booster(model_file=str(args.model / f"{head}.txt"))
        result[head] = summarise(booster.feature_name(), booster.feature_importance("gain").tolist())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps({h: result[h]["family_gain_share"] for h in ("share", "detector")}, indent=2))


if __name__ == "__main__":
    main()
