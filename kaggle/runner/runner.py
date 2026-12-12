"""Kaggle notebook body for the team pipeline (decision D24). build.py appends the job list.

It finds the private datasets under /kaggle/input, rebuilds the repo data layout under /tmp/uvn/data,
finds the code dataset,
installs the pinned requirements, and runs the same pipeline scripts as the repo. Jobs run from
/kaggle/working, so a job writes its results with `--out out/<name>`. Only /kaggle/working/out is
kept as notebook output. Both datasets and this notebook must stay private.
"""

import glob
import json
import os
import subprocess
import sys
import time

WORK = "/kaggle/working"
OUT = f"{WORK}/out"
DATA = "/tmp/uvn/data"
# torch is left out on purpose: the Kaggle image has a CUDA build, and the PyPI wheel may not match it.
PINNED = {"numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "lightgbm", "soundfile"}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {name} under /kaggle/input, found {hits}")
    return hits[0]


def code_root():
    # Kaggle unpacks the uploaded uvn_code.zip, so the code dataset holds plain files (seen 2026-12-01).
    return find("kaggle/runner/requirements.txt").removesuffix("/kaggle/runner/requirements.txt")


def models_root():
    # The private uvn-models dataset holds models/<name>/shrink.json; its mount path is not fixed (seen 2026-12-01).
    hits = sorted({os.path.dirname(os.path.dirname(h)) for h in glob.glob("/kaggle/input/**/models/*/shrink.json",
                                                                         recursive=True)})
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one models folder under /kaggle/input, found {hits}")
    return hits[0]


def resolve(arg):
    """A job names a stored model as @models/<name> and a file of the data layout as @data/<path>."""
    if arg.startswith("@models/"):
        return models_root() + arg[len("@models"):]
    if arg.startswith("@data/"):
        return DATA + arg[len("@data"):]
    return arg


def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if not os.path.exists(dst):
        os.symlink(src, dst)


def check_code(code, expected):
    """Stop unless the mounted code is the build that build.py pushed for this run (T34)."""
    version = {}
    if os.path.exists(f"{code}/CODE_VERSION.json"):
        with open(f"{code}/CODE_VERSION.json") as fh:
            version = json.load(fh)
    log(f"code version: {version}")
    if version.get("build_id") != expected:
        raise SystemExit(f"mounted code build {version.get('build_id')} is not {expected}; rerun when uvn-code is ready")
    with open(f"{OUT}/code_version.json", "w") as fh:  # kept with the outputs, so each result names its commit
        json.dump(version, fh, indent=2)
    return version


def setup(expected_code):
    os.makedirs(OUT, exist_ok=True)
    check_code(code_root(), expected_code)
    log(f"mounted under /kaggle/input: {sorted(glob.glob('/kaggle/input/*/*'))[:20]}")
    link(find("Test.csv"), f"{DATA}/raw/Test.csv")
    link(find("sample_submission.csv"), f"{DATA}/raw/sample_submission.csv")
    acoustics = os.path.dirname(find("01_Richards_Bay.parquet"))
    link(acoustics, f"{DATA}/processed/sa_acoustics/acoustics")
    for name in ("vtuad_segment_power.npy", "vtuad_segments_manifest.json", "metadata.csv"):
        link(find(name), f"{DATA}/processed/vtuad/{name}")
    # T25 only (evaluation): the HearMyShip table from uvn-hearmyship. Other jobs do not need it, so a
    # missing table is logged here, and hearmyship_eval.py fails on its own when it cannot read it.
    tables = sorted(glob.glob("/kaggle/input/**/hearmyship_bands.csv", recursive=True))
    if len(tables) == 1:
        link(tables[0], f"{DATA}/processed/hearmyship/hearmyship_bands.csv")
    else:
        log(f"HearMyShip table not linked: expected one hearmyship_bands.csv, found {tables}")
    log(f"data and code ready; {len(glob.glob(f'{acoustics}/*.parquet'))} SA parquet files")
    with open(f"{code_root()}/kaggle/runner/requirements.txt") as fh:
        pins = [line.strip() for line in fh if line.split("==")[0].strip() in PINNED]
    log(f"python {sys.version.split()[0]}; installing {pins}")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pins], check=True)
    probe = ("import numpy, pandas, lightgbm, torch; print('versions', numpy.__version__, pandas.__version__, "
             "lightgbm.__version__, torch.__version__, 'cuda', torch.cuda.is_available())")
    subprocess.run([sys.executable, "-c", probe], check=True)


def run(jobs):
    code = code_root()
    env = {**os.environ, "VESSEL_DATA_ROOT": DATA, "PYTHONPATH": f"{code}/src:{code}/scripts",
           "PYTHONDONTWRITEBYTECODE": "1"}
    results = []
    for job in jobs:
        job = [resolve(arg) for arg in job]
        started = time.time()
        log(f"run: {' '.join(job)}")
        proc = subprocess.run([sys.executable, f"{code}/{job[0]}", *job[1:]], cwd=WORK, env=env,
                              capture_output=True, text=True, check=False)
        print(proc.stdout[-6000:], proc.stderr[-6000:], flush=True)
        results.append({"job": job, "exit": proc.returncode, "seconds": round(time.time() - started, 1)})
        if proc.returncode != 0:
            break
    with open(f"{OUT}/jobs.json", "w") as fh:
        json.dump(results, fh, indent=2)
    log(f"done: {results}")
    if any(r["exit"] != 0 for r in results):
        raise SystemExit("a job failed; see the log above")
