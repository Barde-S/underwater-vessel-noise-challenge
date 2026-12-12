"""The Kaggle code upload holds committed code only, and the notebook runs only the build it was given (T34)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(f"kaggle_{name}", ROOT / "kaggle/runner" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


build = load("build")
runner = load("runner")


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True,
                   capture_output=True)


@pytest.fixture
def repo(tmp_path):
    repo = tmp_path / "repo"
    for path, text in {"src/vessel/a.py": "OLD = 1\n", "scripts/predict.py": "old\n",
                       "kaggle/runner/runner.py": "runner v1\n", "notes.txt": "not code\n"}.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "one")
    git(repo, "tag", "old")
    (repo / "src/vessel/a.py").write_text("NEW = 2\n")
    (repo / "kaggle/runner/runner.py").write_text("runner v2\n")
    git(repo, "commit", "-q", "-am", "two")
    return repo


def members(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as zf:
        return {n: zf.read(n) for n in zf.namelist()}


def test_zip_holds_committed_code_and_a_version_record(repo, tmp_path):
    version = build.code_zip(repo, "HEAD", tmp_path / "code.zip")
    files = members(tmp_path / "code.zip")
    assert set(files) == {"src/vessel/a.py", "scripts/predict.py", "kaggle/runner/runner.py", "CODE_VERSION.json"}
    assert files["src/vessel/a.py"] == b"NEW = 2\n"
    assert json.loads(files["CODE_VERSION.json"]) == version
    assert version["code_commit"] == version["runner_commit"]


def test_ref_takes_code_from_the_tag_and_the_runner_from_head(repo, tmp_path):
    version = build.code_zip(repo, "old", tmp_path / "code.zip")
    files = members(tmp_path / "code.zip")
    assert files["src/vessel/a.py"] == b"OLD = 1\n"
    assert files["kaggle/runner/runner.py"] == b"runner v2\n"
    assert version["code_ref"] == "old" and version["code_commit"] != version["runner_commit"]


def test_build_ids_differ_between_builds(repo, tmp_path):
    first = build.code_zip(repo, "HEAD", tmp_path / "a.zip")["build_id"]
    assert build.code_zip(repo, "HEAD", tmp_path / "b.zip")["build_id"] != first


@pytest.mark.parametrize("change", ["modified", "untracked"])
def test_uncommitted_code_is_refused(repo, tmp_path, change):
    target = repo / ("src/vessel/a.py" if change == "modified" else "scripts/new.py")
    target.write_text("work in progress\n")
    with pytest.raises(RuntimeError, match="commit or remove"):
        build.code_zip(repo, "HEAD", tmp_path / "code.zip")


def test_changes_outside_the_code_folders_are_allowed(repo, tmp_path):
    (repo / "notes.txt").write_text("edited\n")
    build.code_zip(repo, "HEAD", tmp_path / "code.zip")


def test_notebook_stops_on_a_different_or_missing_build(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUT", str(tmp_path / "out"))
    (tmp_path / "out").mkdir()
    (tmp_path / "CODE_VERSION.json").write_text(json.dumps({"build_id": "b1"}))
    assert runner.check_code(str(tmp_path), "b1")["build_id"] == "b1"
    assert json.loads((tmp_path / "out/code_version.json").read_text())["build_id"] == "b1"
    with pytest.raises(SystemExit):
        runner.check_code(str(tmp_path), "b2")
    (tmp_path / "CODE_VERSION.json").unlink()
    with pytest.raises(SystemExit):
        runner.check_code(str(tmp_path), "b1")


def test_resolve_maps_model_and_data_names(monkeypatch):
    monkeypatch.setattr(runner, "models_root", lambda: "/input/m/models")
    monkeypatch.setattr(runner, "DATA", "/tmp/uvn/data")
    assert runner.resolve("@models/v5_E_vtuadk") == "/input/m/models/v5_E_vtuadk"
    assert runner.resolve("@data/processed/hearmyship/hearmyship_bands.csv") == (
        "/tmp/uvn/data/processed/hearmyship/hearmyship_bands.csv")
    assert runner.resolve("out/x.json") == "out/x.json"
    assert runner.resolve("@database") == "@database"


def test_every_notebook_mounts_every_dataset_the_privacy_check_covers(monkeypatch, tmp_path):
    monkeypatch.setattr(build, "STAGE", tmp_path)
    monkeypatch.setattr(build, "git", lambda *args: "# runner body\n")
    meta = json.loads((build.build_kernel("t", [["scripts/x.py"]], False, "b1") / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["dataset_sources"] == [f"{build.OWNER}/{d}" for d in build.DATASETS]
    assert "uvn-hearmyship" in build.DATASETS and "uvn-models" in build.DATASETS


@pytest.mark.parametrize("public", [None, "uvn-hearmyship", "uvn-models"])
def test_privacy_check_reads_every_dataset_and_stops_on_a_public_one(monkeypatch, public):
    checked = []

    def fake_run(cmd, **kwargs):
        name = cmd[3].split("/", 1)[1]
        checked.append(name)
        folder = Path(cmd[cmd.index("-p") + 1])
        (folder / "dataset-metadata.json").write_text(json.dumps({"info": {"isPrivate": name != public}}))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(build.subprocess, "run", fake_run)
    if public is None:
        build.check_datasets_private()
        assert checked == list(build.DATASETS)
    else:
        with pytest.raises(RuntimeError, match=public):
            build.check_datasets_private()
