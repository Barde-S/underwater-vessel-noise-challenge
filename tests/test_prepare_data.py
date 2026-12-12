import hashlib
import zipfile

import pytest
from prepare_data import extract_sa, fetch_checked, read_sums, verify_tree


def make_zip(path, files, prefix="South_African_Real_Acoustics/", sums=None):
    lines = sums if sums is not None else [f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in files.items()]
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(prefix + name, data)
        zf.writestr(prefix + "SHA256SUMS.txt", "\n".join(lines) + "\n")
    return path


FILES = {"README.md": b"readme", "acoustics/01_Richards_Bay.parquet": b"\x00parquet", "stations.csv": b"a,b\n"}


@pytest.mark.parametrize("prefix", ["South_African_Real_Acoustics/", ""])
def test_extract_places_files_under_target_and_verifies(tmp_path, prefix):
    target = tmp_path / "processed/sa_acoustics"
    assert extract_sa(make_zip(tmp_path / "sa.zip", FILES, prefix), target) == 3
    assert (target / "acoustics/01_Richards_Bay.parquet").read_bytes() == b"\x00parquet"
    assert (target / "SHA256SUMS.txt").exists()
    assert not (tmp_path / "processed/sa_acoustics.partial").exists()


def test_extract_refuses_corrupt_member_and_leaves_no_target(tmp_path):
    sums = [f"{hashlib.sha256(d).hexdigest()}  {n}" for n, d in FILES.items()]
    sums[1] = "0" * 64 + "  acoustics/01_Richards_Bay.parquet"
    target = tmp_path / "sa"
    with pytest.raises(ValueError, match="mismatch"):
        extract_sa(make_zip(tmp_path / "sa.zip", FILES, sums=sums), target)
    assert not target.exists()


def test_verify_fails_on_missing_and_unlisted_files(tmp_path):
    target = tmp_path / "sa"
    extract_sa(make_zip(tmp_path / "sa.zip", FILES), target)
    (target / "extra.csv").write_text("x")
    with pytest.raises(ValueError, match="not listed"):
        verify_tree(target)
    (target / "extra.csv").unlink()
    (target / "stations.csv").unlink()
    with pytest.raises(ValueError, match="missing"):
        verify_tree(target)


def test_extract_refuses_unsafe_paths_and_non_empty_target(tmp_path):
    with pytest.raises(ValueError, match="unsafe"):
        extract_sa(make_zip(tmp_path / "bad.zip", {"../evil.txt": b"x"}, prefix=""), tmp_path / "sa")
    target = tmp_path / "full"
    target.mkdir()
    (target / "old.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        extract_sa(make_zip(tmp_path / "sa.zip", FILES), target)
    assert (target / "old.txt").read_text() == "keep"


def test_read_sums_accepts_binary_marker_and_rejects_bad_lines(tmp_path):
    path = tmp_path / "SHA256SUMS.txt"
    path.write_text("A" * 64 + " *./x.csv\n\n")
    assert read_sums(path) == {"x.csv": "a" * 64}
    path.write_text("abc  x.csv\n")
    with pytest.raises(ValueError):
        read_sums(path)


def test_fetch_checked_keeps_only_a_matching_file(tmp_path):
    source = tmp_path / "metadata.csv"
    source.write_bytes(b"clip_uid,label\n")
    good = hashlib.sha256(source.read_bytes()).hexdigest()
    target = tmp_path / "vtuad/metadata.csv"
    fetch_checked(source.as_uri(), target, good)
    assert target.read_bytes() == b"clip_uid,label\n"
    target.unlink()
    with pytest.raises(ValueError, match="does not match"):
        fetch_checked(source.as_uri(), target, "0" * 64)
    assert not target.exists() and not target.with_name("metadata.csv.partial").exists()


def test_extract_skips_entries_outside_the_data_folder(tmp_path):
    archive = make_zip(tmp_path / "sa.zip", FILES)
    with zipfile.ZipFile(archive, "a") as zf:
        zf.writestr("__MACOSX/South_African_Real_Acoustics/._README.md", b"junk")
    target = tmp_path / "sa"
    assert extract_sa(archive, target) == 3
    assert not any(p.name.startswith("._") for p in target.rglob("*"))
