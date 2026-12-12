"""Convert the 15 HearMyShip third-octave spreadsheets into one 25-band table (T25, evaluation only).

Source: Science Data Bank, doi:10.57760/sciencedb.13099 (CC0 1.0), folder "3rd octave measurments",
downloaded 2026-12-11. The script stops unless every file matches the MD5 that the dataset page
publishes, so the table always comes from the published files.

Usage (openpyxl is a dev dependency; run with -I because the spreadsheets are downloaded data):
    uv run python -I scripts/hearmyship_table.py --src data/external/hearmyship \
        --out data/processed/hearmyship/hearmyship_bands.csv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

# -I drops the script folder and PYTHONPATH from sys.path; add the repo's own code folders back.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src")]

import pandas as pd

from vessel.hearmyship import TABLE_COLUMNS, check_table, nfc, sheet_records

PUBLISHED_MD5 = {
    "1_3rd octave ferry_Lošinjanka.xlsx": "37d690444fe8ceaa6e9047c9d2b28558",
    "1_3rd octave ferry_Postira.xlsx": "4bfda9a3066a3909e981b641b2ffa344",
    "1_3rd octave ferry_lara.xlsx": "4774122d3ec6a9eaf1e7c1064268255c",
    "3rd octave Yachts.xlsx": "ae731ad4fa154f0730d939a00e21abb0",
    "3rd octave motorboats.xlsx": "f006a14ce72cb07b9813f98d641c766b",
    "3rd octave sailboats.xlsx": "eca8dbed284125ab75d7c45aa27683dc",
    "3rd octave tour boat A.xlsx": "c70c730faf4f7afd1d40b5e29ec281b9",
    "3rd octave tour boat B.xlsx": "263a23997419afa59a0695acee974d23",
    "3rd octave tour boat C.xlsx": "f38c82127b9f64e99e4cbc5a3d71b803",
    "3rd octave tour boat D.xlsx": "1b8b22e6ce0608efb7f208086e05b059",
    "3rd octave tour boat E.xlsx": "64c9fec5cecbc9782655640c28341066",
    "3rd octave tour boat F.xlsx": "7acb32e73c561abd2a93a6a2b4504286",
    "3rd octave tour boat H.xlsx": "ac9a554b3bdec49f647fb288f8897cfb",
    "3rd octave tour boat I.xlsx": "4b97423dd4f2e96342d69f0de160e49d",
    "3rd octave tour boat J.xlsx": "4d497498dba5b41c3d228de3960dae7d",
}


def checked_files(src: Path) -> list[Path]:
    """The 15 published files, each verified by MD5; anything missing, extra or changed stops the run."""
    found = {nfc(p.name): p for p in src.glob("*.xlsx")}
    missing = sorted(set(PUBLISHED_MD5) - set(found))
    extra = sorted(set(found) - set(PUBLISHED_MD5))
    if missing or extra:
        raise SystemExit(f"expected the 15 published files; missing {missing}, unexpected {extra}")
    for name, path in found.items():
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest != PUBLISHED_MD5[name]:
            raise SystemExit(f"{name}: MD5 {digest} is not the published {PUBLISHED_MD5[name]}")
    return [found[name] for name in sorted(found)]


def read_rows(path: Path) -> list[tuple]:
    import openpyxl  # dev dependency, only needed here

    workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        if len(workbook.worksheets) != 1:
            raise SystemExit(f"{path.name}: expected one sheet, found {workbook.sheetnames}")
        return list(workbook.worksheets[0].iter_rows(values_only=True))
    finally:
        workbook.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    records = []
    for path in checked_files(args.src):
        records.extend(sheet_records(read_rows(path), path.name))
    table = check_table(pd.DataFrame(records, columns=list(TABLE_COLUMNS)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # The spreadsheets give at most 4 decimals, so 4 decimals keep every value.
    table.to_csv(args.out, index=False, float_format="%.4f")
    summary = {
        "source": "doi:10.57760/sciencedb.13099 (CC0 1.0), folder '3rd octave measurments'",
        "files_md5_checked": len(PUBLISHED_MD5), "passages": len(table),
        "groups": int(table["group"].nunique()),
        "by_category": {k: int(v) for k, v in table["category"].value_counts().sort_index().items()},
        "by_file": {k: int(v) for k, v in table["file"].value_counts().sort_index().items()},
        "table_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
