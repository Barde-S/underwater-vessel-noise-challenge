"""Build and push the private code dataset and a private notebook that runs a list of jobs (D24).

Usage: python kaggle/runner/build.py --name smoke --gpu --job "scripts/logo_validation.py --help"
Add --ref sub-05 to run src/ and scripts/ from an older tag (the runner always comes from HEAD).
Only committed code is uploaded; the notebook checks that it mounted this exact build.
Each --job is a script path plus arguments, run with the notebook's Python from the code root.
Jobs run from /kaggle/working; write results with --out out/<name> (only out/ is kept).
Trained models are in the private dataset uvn-models: pass --model @models/<name>; the runner finds the mount.
Files the runner links into the data layout are named @data/<path> (for example the HearMyShip table).
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OWNER = "shuaibusanibarde"
STAGE = ROOT / "kaggle/runner/_stage"
# Every notebook mounts these private datasets, and each is checked to be private before a run (D24).
# uvn-hearmyship holds only the derived HearMyShip table (CC0), for the T25 evaluation.
DATASETS = ("uvn-private-data", "uvn-code", "uvn-models", "uvn-hearmyship")


CODE_FOLDERS = ("src", "scripts")
RUNNER = "kaggle/runner"


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout


def code_zip(root: Path, ref: str, dest: Path) -> dict:
    """Zip committed code only: src/ and scripts/ from ref, the runner from HEAD.

    The zip carries CODE_VERSION.json with a unique build id, which the notebook checks (T34). A dirty
    tree is refused, so what runs on Kaggle is always a commit someone can check out.
    """
    if dirty := git(root, "status", "--porcelain", "--", *CODE_FOLDERS, RUNNER).strip():
        raise RuntimeError(f"commit or remove these changes first:\n{dirty}")
    code_commit = git(root, "rev-parse", f"{ref}^{{commit}}").strip()
    runner_commit = git(root, "rev-parse", "HEAD").strip()
    version = {"build_id": f"{runner_commit[:12]}-{code_commit[:12]}-{time.time_ns()}", "code_ref": ref,
               "code_commit": code_commit, "runner_commit": runner_commit}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder, source in [(f, code_commit) for f in CODE_FOLDERS] + [(RUNNER, runner_commit)]:
            for path in git(root, "ls-tree", "-r", "--name-only", source, "--", folder).splitlines():
                blob = subprocess.run(["git", "-C", str(root), "show", f"{source}:{path}"], capture_output=True,
                                      check=True).stdout
                zf.writestr(path, blob)
        zf.writestr("CODE_VERSION.json", json.dumps(version, indent=2))
    return version


def build_code_dataset(ref: str) -> dict:
    target = STAGE / "code"
    shutil.rmtree(target, ignore_errors=True)
    version = code_zip(ROOT, ref, target / "uvn_code.zip")
    meta = {"title": "uvn-code", "id": f"{OWNER}/uvn-code", "licenses": [{"name": "other"}],
            "description": "PRIVATE. Team code for the Zindi Underwater Vessel Noise Challenge (D24)."}
    (target / "dataset-metadata.json").write_text(json.dumps(meta, indent=2))
    exists = subprocess.run(["kaggle", "datasets", "status", f"{OWNER}/uvn-code"], capture_output=True, text=True,
                            check=False)
    if "ready" in exists.stdout.lower():
        cmd = ["kaggle", "datasets", "version", "-p", str(target), "-m", f"code {version['build_id']}",
               "--dir-mode", "skip"]
    else:
        cmd = ["kaggle", "datasets", "create", "-p", str(target), "--dir-mode", "skip"]  # private by default
    print(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout[-300:])
    (STAGE / "last_code_version.json").write_text(json.dumps(version, indent=2))
    # Wait for the new version. "ready" can still describe the previous version for a short time, so the
    # notebook also checks the build id and stops on a mismatch.
    for _ in range(40):
        time.sleep(15)
        status = subprocess.run(["kaggle", "datasets", "status", f"{OWNER}/uvn-code"], capture_output=True,
                                text=True, check=False)
        if "ready" in status.stdout.lower():
            return version
    raise RuntimeError("uvn-code did not become ready within 10 minutes")


def check_datasets_private() -> None:
    """D24 safeguard 2, run before any notebook starts. Each call gets its own folder, so a call that
    writes nothing cannot leave the previous dataset's metadata in place."""
    for dataset in DATASETS:
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run(["kaggle", "datasets", "metadata", f"{OWNER}/{dataset}", "-p", tmp],
                           capture_output=True, text=True, check=True)
            meta = json.loads((Path(tmp) / "dataset-metadata.json").read_text()).get("info", {})
        if meta.get("isPrivate") is not True:
            raise RuntimeError(f"dataset {dataset} is not private: make it private on Kaggle now (D24)")
    print(f"privacy checked: {', '.join(DATASETS)} are private")


def check_kernel_private(kernel: str) -> None:
    """The list API leaves is_private at its default, so read the notebook's own metadata."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["kaggle", "kernels", "pull", f"{OWNER}/{kernel}", "-p", tmp, "-m"],
                       capture_output=True, text=True, check=True)
        if json.loads((Path(tmp) / "kernel-metadata.json").read_text()).get("is_private") is not True:
            raise RuntimeError(f"notebook {kernel} is not private: make it private on Kaggle now (D24)")
    print(f"privacy checked: notebook {kernel} is private")


def build_kernel(name: str, jobs: list[list[str]], gpu: bool, build_id: str) -> Path:
    target = STAGE / f"kernel-{name}"
    target.mkdir(parents=True, exist_ok=True)
    body = git(ROOT, "show", "HEAD:kaggle/runner/runner.py")
    body += f"\n\nsetup({json.dumps(build_id)})\nrun({json.dumps(jobs)})\n"
    (target / "run.py").write_text(body)
    meta = {"id": f"{OWNER}/uvn-{name}", "title": f"uvn-{name}", "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
            "enable_internet": True,
            "dataset_sources": [f"{OWNER}/{dataset}" for dataset in DATASETS],
            "competition_sources": [], "kernel_sources": []}
    assert meta["is_private"] is True
    (target / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    return target


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    parser.add_argument("--job", action="append", required=True)
    parser.add_argument("--gpu", action="store_true")
    parser.add_argument("--ref", default="HEAD", help="git ref for src/ and scripts/ (for example sub-05)")
    parser.add_argument("--skip-code", action="store_true", help="reuse the last uploaded code build")
    args = parser.parse_args()
    if args.skip_code:
        version = json.loads((STAGE / "last_code_version.json").read_text())
    else:
        version = build_code_dataset(args.ref)
    print(f"code: {version}")
    check_datasets_private()
    kernel = build_kernel(args.name, [shlex.split(j) for j in args.job], args.gpu, version["build_id"])
    pushed = subprocess.run(["kaggle", "kernels", "push", "-p", str(kernel)], capture_output=True, text=True, check=True)
    print(pushed.stdout[-300:])
    check_kernel_private(f"uvn-{args.name}")


if __name__ == "__main__":
    main()
