"""HearMyShip (T25, evaluation only): spreadsheet parsing, the passage bank, the generator, and the eval script.

LightGBM runs only in subprocesses, so this module never loads it next to torch (T31).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vessel.backgrounds import BAND_CENTRES, BANDS
from vessel.hearmyship import (
    LEVEL_COLUMNS,
    NOMINAL_HZ,
    TABLE_COLUMNS,
    category_for,
    category_of,
    check_table,
    load_bank,
    sheet_records,
)
from vessel.simulate import EVALUATION_ONLY_SOURCES, GENERATORS

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "PYTHONPATH": f"{ROOT / 'src'}{os.pathsep}{ROOT / 'scripts'}", "PYTHONDONTWRITEBYTECODE": "1"}
EXTRA = (10000, 12500, 16000, 20000)  # bands above the model's 25, present in every spreadsheet


def transposed_rows(columns: dict[str, float]) -> list[tuple]:
    """Ferry layout: one row per band, one column per passage; level = base + band index."""
    rows = [("Band", *columns)]
    for i, band in enumerate((*NOMINAL_HZ, *EXTRA)):
        rows.append((band, *[base + i for base in columns.values()]))
    return rows


def passage_rows(entries: list[tuple[str, float]], main_type: bool = True) -> list[tuple]:
    """Row layout: metadata columns, then one level per band; level = base + band index."""
    meta = ["Main Type", "Sub-type", "Hull Name", "IMO no.", "Length (m)", "Speed (m/sec)", "Date", "Time", "SL-SPL"]
    meta = meta if main_type else meta[1:]
    header = (*meta, *NOMINAL_HZ, *EXTRA)
    rows = [header]
    for hull, base in entries:
        fields = ["Tour boat", "Tour boat", hull, 0, 20.0, 3.0, None, None, 170.0]
        fields = fields if main_type else fields[1:]
        rows.append((*fields, *[base + i for i in range(len(NOMINAL_HZ) + len(EXTRA))]))
    return rows


def test_nominal_bands_are_the_model_bands():
    assert len(NOMINAL_HZ) == len(BAND_CENTRES) == 25
    ratios = np.asarray(NOMINAL_HZ) / np.asarray(BAND_CENTRES)
    assert np.all(np.abs(np.log10(ratios)) < 0.01)


def test_transposed_ferry_sheet_gives_one_passage_per_column_and_drops_bands_above_8_khz():
    name = unicodedata.normalize("NFD", "1_3rd octave ferry_Lošinjanka.xlsx")  # as macOS may list it
    records = sheet_records(transposed_rows({"1.9.23_100856": 140.0, "3.8.23_113715": 150.0}), name)
    assert [r["entry"] for r in records] == ["1.9.23_100856", "3.8.23_113715"]
    assert {r["group"] for r in records} == {"ferry:Lošinjanka"}  # composed (NFC), one vessel
    assert records[0]["file"] == "1_3rd octave ferry_Lošinjanka"
    np.testing.assert_array_equal([records[1][c] for c in LEVEL_COLUMNS], 150.0 + np.arange(25))


def test_row_sheet_groups_by_hull_and_falls_back_to_one_group_per_unnamed_row():
    rows = passage_rows([("#A", 140.0), ("#A", 141.0), ("", 130.0), (None, 131.0)])
    records = sheet_records(rows, "3rd octave tour boat A.xlsx")
    assert [r["group"] for r in records] == ["tour_boat:#A", "tour_boat:#A",
                                             "tour_boat:3rd octave tour boat A:row3",
                                             "tour_boat:3rd octave tour boat A:row4"]
    np.testing.assert_array_equal([records[2][c] for c in LEVEL_COLUMNS], 130.0 + np.arange(25))
    # The yacht file has no "Main Type" column: bands are found by their numeric headers.
    yachts = sheet_records(passage_rows([("", 120.0)], main_type=False), "3rd octave Yachts.xlsx")
    assert yachts[0]["category"] == "yacht"
    np.testing.assert_array_equal([yachts[0][c] for c in LEVEL_COLUMNS], 120.0 + np.arange(25))


def test_empty_trailing_rows_are_ignored():
    rows = [*passage_rows([("#B", 140.0)]), (None,) * 38, ("",) * 38]
    assert len(sheet_records(rows, "3rd octave tour boat B.xlsx")) == 1


@pytest.mark.parametrize("case", ["missing_band", "text_level", "out_of_range", "no_rows"])
def test_sheet_records_refuses_bad_sheets(case):
    rows = passage_rows([("#A", 140.0)])
    if case == "missing_band":
        rows = [tuple(v for i, v in enumerate(r) if i != 9 + 12) for r in rows]  # drop the 500 Hz column
    elif case == "text_level":
        rows[1] = (*rows[1][:15], "n/a", *rows[1][16:])
    elif case == "out_of_range":
        rows[1] = (*rows[1][:15], 20.0, *rows[1][16:])
    else:
        rows = rows[:1]
    with pytest.raises(ValueError):
        sheet_records(rows, "3rd octave tour boat A.xlsx")


def test_category_names():
    assert category_for("3rd octave motorboats.xlsx") == "motorboat"
    assert category_for("3rd octave sailboats.xlsx") == "sailboat"
    assert category_for("3rd octave tour boat J.xlsx") == "tour_boat"
    with pytest.raises(ValueError):
        category_for("3rd octave submarines.xlsx")
    assert category_of("motorboat:3rd octave motorboats:row5") == "motorboat"
    assert category_of("mmsi-316001234") == ""


def table(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(TABLE_COLUMNS))


def test_load_bank_gives_one_step_linear_energy_passages(tmp_path):
    records = sheet_records(transposed_rows({"a": 140.0}), "1_3rd octave ferry_Postira.xlsx")
    records += sheet_records(passage_rows([("#C", 150.0)]), "3rd octave tour boat C.xlsx")
    path = tmp_path / "t.csv"
    table(records).to_csv(path, index=False, float_format="%.4f")
    bank = load_bank(path)
    assert [p.group for p in bank.passages] == ["ferry:Postira", "tour_boat:#C"]
    assert all(p.source == "hearmyship" and p.energy.shape == (1, 25) for p in bank.passages)
    np.testing.assert_allclose(bank.passages[1].energy[0], 10 ** ((150.0 + np.arange(25)) / 10))


@pytest.mark.parametrize("case", ["columns", "duplicate", "nan", "range", "category", "empty"])
def test_check_table_refuses_bad_tables(case):
    good = table(sheet_records(passage_rows([("#A", 140.0), ("#A", 141.0)]), "3rd octave tour boat A.xlsx"))
    bad = good.copy()
    if case == "columns":
        bad = bad.drop(columns="b24")
    elif case == "duplicate":
        bad.loc[1, "entry"] = bad.loc[0, "entry"]
    elif case == "nan":
        bad.loc[0, "b03"] = np.nan
    elif case == "range":
        bad.loc[0, "b03"] = 400.0
    elif case == "category":
        bad.loc[0, "category"] = "submarine"
    else:
        bad = bad.iloc[:0]
    check_table(good)
    with pytest.raises(ValueError):
        check_table(bad)


def test_hearmyship_generator_is_evaluation_only():
    assert GENERATORS["hearmyship+spectrum_envelope"].source == "hearmyship"
    assert "hearmyship" in EVALUATION_ONLY_SOURCES
    sys.path.insert(0, str(ROOT / "scripts"))
    import logo_validation

    for simulator in logo_validation.SIMULATOR_MODES:
        for name in logo_validation.training_generators(simulator):
            assert GENERATORS[name].source not in EVALUATION_ONLY_SOURCES
        assert "hearmyship+spectrum_envelope" not in logo_validation.validation_generators(simulator)


def test_eval_refuses_an_evaluation_only_training_generator():
    sys.path.insert(0, str(ROOT / "scripts"))
    import hearmyship_eval

    hearmyship_eval.check_training_generators(["vtuad+place", "parametric"])
    with pytest.raises(SystemExit):
        hearmyship_eval.check_training_generators(["vtuad+place", "hearmyship+spectrum_envelope"])


# ---------------------------------------------------------------- end to end on a small fake data root


def build_root(root: Path) -> Path:
    """Four SA sites (1, 2, 3, 7; one recorder each), 12 VTUAD hulls, 10 ambient clips, a HearMyShip table."""
    rng = np.random.default_rng(0)
    acoustics = root / "processed/sa_acoustics/acoustics"
    acoustics.mkdir(parents=True)
    minutes = 240
    for site in (1, 2, 3, 7):
        levels = 80 + site + rng.normal(0, 3, (minutes, 25))
        frame = pd.DataFrame(levels, columns=BANDS)
        frame.insert(0, "dur", 60.0)
        frame.insert(0, "t", pd.date_range("2024-01-01", periods=minutes, freq="60s"))
        frame.insert(0, "recorder", f"rec{site}")
        frame.insert(0, "site", f"{site:02d}_Site")
        frame.to_parquet(acoustics / f"{site:02d}_Site.parquet")
    vt = root / "processed/vtuad"
    vt.mkdir(parents=True)
    shape_db = np.linspace(10, -10, 25)  # low-frequency heavy, like a large ship
    power, clips, meta = [], [], []
    for i in range(22):
        vessel = i < 12
        kind = "vessel" if vessel else "background"
        level = (95 if vessel else 85) + (shape_db if vessel else 0) + rng.normal(0, 2, (30, 25))
        clips.append({"kind": kind, "member": f"x/{kind}/c{i}.wav", "offset": 30 * i, "n_segments": 30})
        power.append(10 ** (level / 10))
        meta.append({"clip_uid": f"u{i}", "label": "cargo" if vessel else "background",
                     "MMSI": 316000000 + i if vessel else "", "path": f"./{kind}/c{i}.wav"})
    np.save(vt / "vtuad_segment_power.npy", np.concatenate(power))
    (vt / "vtuad_segments_manifest.json").write_text(json.dumps({"segment_seconds": 2, "clips": clips}))
    pd.DataFrame(meta).to_csv(vt / "metadata.csv", index=False)
    records = sheet_records(transposed_rows({"a": 150.0, "b": 152.0}), "1_3rd octave ferry_lara.xlsx")
    records += sheet_records(passage_rows([("#A", 140.0), ("", 145.0), ("", 138.0)]), "3rd octave tour boat A.xlsx")
    table(records).to_csv(root / "hms.csv", index=False, float_format="%.4f")
    (root / "models/m").mkdir(parents=True)
    (root / "models/m/shrink.json").write_text(json.dumps({"k": 0.4}))
    return root


@pytest.fixture(scope="module")
def evaluated(tmp_path_factory):
    root = build_root(tmp_path_factory.mktemp("hms"))
    env = {**ENV, "VESSEL_DATA_ROOT": str(root)}
    common = ["--n-train", "40", "--n-val", "60", "--simulator", "v5", "--prior", "P_E"]
    subprocess.run([sys.executable, str(ROOT / "scripts/hearmyship_eval.py"), "--table", str(root / "hms.csv"),
                    "--shrink-from", str(root / "models/m"), "--out", str(root / "out/eval.json"),
                    "--bootstrap", "20", *common], check=True, env=env, cwd=root, capture_output=True)
    subprocess.run([sys.executable, str(ROOT / "scripts/logo_validation.py"), "--out", str(root / "out/logo.json"),
                    *common], check=True, env=env, cwd=root, capture_output=True)
    return root


def test_eval_report_and_paired_arms(evaluated):
    report = json.loads((evaluated / "out/eval.json").read_text())
    arrays = np.load(evaluated / "out/eval.npz")
    assert report["k"] == 0.4 and report["hearmyship_passages"] == 5
    assert report["table_sha256"] == hashlib.sha256((evaluated / "hms.csv").read_bytes()).hexdigest()
    assert set(report["arms"]) == {"vtuad", "hearmyship"}
    assert all("hearmyship" not in name for name in report["training_generators"])
    y = arrays["y"]
    zero = y == 0
    assert zero.any() and (~zero).any()
    # Zero-target windows are the same backgrounds in both arms, so the model sees the same inputs.
    np.testing.assert_array_equal(arrays["vtuad__raw"][zero], arrays["hearmyship__raw"][zero])
    assert not np.array_equal(arrays["vtuad__raw"][~zero], arrays["hearmyship__raw"][~zero])
    centre, k = float(arrays["centre"]), float(arrays["k"])
    for arm in ("vtuad", "hearmyship"):
        np.testing.assert_allclose(arrays[f"{arm}__shrunk"], np.clip(centre + k * (arrays[f"{arm}__raw"] - centre), 0, 1))
        score = 1 - np.sqrt(np.mean((y - arrays[f"{arm}__shrunk"]) ** 2))
        assert report["arms"][arm]["score_shrunk"] == pytest.approx(score)
    diff = report["paired_hearmyship_minus_vtuad"]["score_shrunk"]
    assert diff == pytest.approx(report["arms"]["hearmyship"]["score_shrunk"] - report["arms"]["vtuad"]["score_shrunk"])
    assert set(report["hearmyship_by_category"]) <= {"ferry", "tour_boat"}
    assert set(arrays["hearmyship__category"][~zero]) <= {"ferry", "tour_boat"}
    assert (evaluated / "out/eval.md").read_text().startswith("# HearMyShip test (T25)")


def test_vtuad_arm_is_the_logo_all_fold_model_on_its_spectrum_envelope_rows(evaluated):
    """The eval's model and VTUAD arm are the validation v2 "all" fold and its vtuad+spectrum_envelope rows."""
    logo = np.load(evaluated / "out/logo.npz")
    settings = json.loads(str(logo["settings"]))
    n = 60
    start = settings["validation_generators"].index("vtuad+spectrum_envelope") * n
    rows = slice(start, start + n)
    arrays = np.load(evaluated / "out/eval.npz")
    np.testing.assert_array_equal(arrays["y"], logo["all__y"][rows])
    np.testing.assert_array_equal(arrays["vtuad__raw"], logo["all__pred"][rows])
    np.testing.assert_array_equal(arrays["vtuad__detector"], logo["all__detector"][rows])
    assert float(arrays["centre"]) == pytest.approx(float(logo["all__centre"][0]), abs=0)


# ---------------------------------------------------------------- the converter (openpyxl, a dev dependency)


@pytest.fixture
def converter(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import hearmyship_table

    return hearmyship_table


def write_xlsx(path: Path, rows: list[tuple]) -> None:
    import openpyxl

    workbook = openpyxl.Workbook()
    for row in rows:
        workbook.active.append(list(row))
    workbook.save(path)


def published(converter, monkeypatch, src: Path) -> None:
    """Make the files in src the 'published' set, keyed by their composed (NFC) names."""
    import hashlib

    md5 = {unicodedata.normalize("NFC", p.name): hashlib.md5(p.read_bytes()).hexdigest() for p in src.glob("*.xlsx")}
    monkeypatch.setattr(converter, "PUBLISHED_MD5", md5)


def test_converter_reads_both_layouts_from_real_xlsx_files(converter, monkeypatch, tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    write_xlsx(src / unicodedata.normalize("NFD", "1_3rd octave ferry_Lošinjanka.xlsx"),
               transposed_rows({"1.9.23_100856": 140.25, "3.8.23_113715": 150.5}))
    write_xlsx(src / "3rd octave tour boat A.xlsx", passage_rows([("#A", 141.125), ("#A", 142.0)]))
    published(converter, monkeypatch, src)
    out = tmp_path / "out/t.csv"
    monkeypatch.setattr(sys, "argv", ["hearmyship_table.py", "--src", str(src), "--out", str(out)])
    converter.main()
    bank = load_bank(out)
    assert [p.group for p in bank.passages] == ["ferry:Lošinjanka"] * 2 + ["tour_boat:#A"] * 2
    np.testing.assert_allclose(10 * np.log10(bank.passages[1].energy[0]), 150.5 + np.arange(25), atol=1e-9)
    np.testing.assert_allclose(10 * np.log10(bank.passages[2].energy[0]), 141.125 + np.arange(25), atol=1e-9)
    summary = json.loads(out.with_suffix(".json").read_text())
    assert summary["passages"] == 4 and summary["by_category"] == {"ferry": 2, "tour_boat": 2}


@pytest.mark.parametrize("case", ["changed", "missing", "extra"])
def test_converter_refuses_files_that_are_not_the_published_ones(converter, monkeypatch, tmp_path, case):
    write_xlsx(tmp_path / "3rd octave tour boat A.xlsx", passage_rows([("#A", 141.0)]))
    write_xlsx(tmp_path / "3rd octave tour boat B.xlsx", passage_rows([("#B", 142.0)]))
    published(converter, monkeypatch, tmp_path)
    converter.checked_files(tmp_path)
    if case == "changed":
        write_xlsx(tmp_path / "3rd octave tour boat B.xlsx", passage_rows([("#B", 143.0)]))
    elif case == "missing":
        (tmp_path / "3rd octave tour boat B.xlsx").unlink()
    else:
        write_xlsx(tmp_path / "3rd octave tour boat C.xlsx", passage_rows([("#C", 142.0)]))
    with pytest.raises(SystemExit):
        converter.checked_files(tmp_path)
