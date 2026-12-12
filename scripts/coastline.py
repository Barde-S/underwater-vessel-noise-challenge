"""Cut the South African coastline out of Natural Earth for the station map (write-up figure, T35).

Natural Earth 1:10m coastline, public domain (https://www.naturalearthdata.com). Needs network access
and geopandas; it runs once, in its own notebook, and writes a small file of line coordinates.

Usage: python scripts/coastline.py --out out/coast_sa.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

import numpy as np

URL = "https://naciscdn.org/naturalearth/10m/physical/ne_10m_coastline.zip"
BBOX = (15.0, -37.0, 35.0, -25.0)  # lon min, lat min, lon max, lat max


def main() -> None:
    import geopandas as gpd
    from shapely.geometry import box

    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "ne_10m_coastline.zip"
        urllib.request.urlretrieve(URL, archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        lines = gpd.read_file(f"zip://{archive}").clip(box(*BBOX))
    parts = []
    for geom in lines.geometry:
        for line in getattr(geom, "geoms", [geom]):
            parts.append(np.asarray(line.coords))
            parts.append(np.full((1, 2), np.nan))  # NaN row separates the lines for plotting
    coords = np.concatenate(parts) if parts else np.empty((0, 2))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, lonlat=coords)
    args.out.with_suffix(".json").write_text(json.dumps({"url": URL, "sha256": digest, "bbox": BBOX,
                                                         "points": len(coords)}, indent=2))
    print(f"{len(coords)} points; source sha256 {digest}")


if __name__ == "__main__":
    main()
