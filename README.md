# Code for "Estimating added vessel energy without labels"

Author: Shuaibu Sani Barde. Zindi Underwater Vessel Noise Challenge, December 2026.

This package holds all the code behind the two final submissions (#12 and #8) and behind every figure and number in the write-up. It also holds the four trained final models, so both submissions can be rebuilt without training. No challenge data are included: the South African data may not be redistributed, and VTUAD is downloaded from its Zenodo record.

## Contents

| Path | What it holds |
|---|---|
| `src/vessel/` | Library: background windows, simulator, passage generators, channel and masks, features, per-cell CNN, shrinkage, submission writer |
| `scripts/` | One command per pipeline step (see below) |
| `kaggle/runner/` | Runs a step as a private Kaggle notebook from a committed revision |
| `kaggle/vtuad_bands/` | Converts the VTUAD WAV archives to 2-second band powers on the 25 Test bands |
| `tests/` | 304 unit and end-to-end tests; they need no challenge data and pass on macOS (arm64) and Linux (x86-64) |
| `models/` | The four trained final models: `v5_E_vtuadk` (GBM, simulator v5), `cnn_v5_PE` (CNN), `blend_cnn_gbm_v5_PE` (the blend record of #12) and `v3_PD_vtuadk` (GBM, simulator v3, #8); `SHA256SUMS` lists every file |
| `results/numbers.json` | The numbers of Sections 5.1 to 5.3 and the figures, as written by `scripts/writeup_figures.py` |
| `results/*.json` (other files) | The reports behind the remaining numbers: `hearmyship_eval.json` (HearMyShip test), and for the late round in Section 4 `logo_cnn_v5_P_E.json` and `logo_cnn2_v5_P_E.json` (CNN validation), `gbm_v5_PE_seeds5.json` and `blend_cnn_gbmseeds5_v5_PE.json` (seed ensemble and its blend), `gbm_v5_PE_dataseeds5.json` and `blend_cnn_gbmdataseeds5_v5_PE.json` (ensemble over simulated training draws and its blend) |

## Environment

- Python 3.11 or 3.12 with [uv](https://docs.astral.sh/uv/). All versions are pinned in `uv.lock`.
- Main versions: numpy 2.4.6, pandas 3.1.1, pyarrow 26.0.1, scipy 1.17.1, scikit-learn 1.9.1, lightgbm 4.7.0, torch 2.15.0, matplotlib 3.11.2.
- `scripts/coastline.py` also needs geopandas and network access (it ran once, on Kaggle).
- The Kaggle runs used Python 3.13: the runner installs the same pinned versions with pip and keeps Kaggle's own torch build (2.11.0). Peak memory was measured once, for validation (1.6 GB on the Apple M4).

```bash
uv sync
uv run pytest            # 304 tests, 2 to 4 minutes on an Apple M4 or a 4-core Kaggle CPU
```

## Data

Set `VESSEL_DATA_ROOT` to a folder with this layout:

```text
raw/Test.csv, raw/sample_submission.csv, raw/South_African_Real_Acoustics.zip   (from the Zindi data page)
processed/sa_acoustics/acoustics/*.parquet                                    (step 1)
processed/vtuad/vtuad_segment_power.npy, vtuad_segments_manifest.json, metadata.csv   (steps 2 and 3)
```

1. `python scripts/prepare_data.py sa` extracts the SA archive and checks all 14 files against the organisers' `SHA256SUMS.txt`.
2. `kaggle/vtuad_bands/vtuad_bands.py` downloads the VTUAD v1.3.2 WAV archives (doi:10.5281/zenodo.23037895, CC BY 4.0) and writes the band powers (525 clips, 75,678 segments; about 47 minutes, mostly download).
3. `python scripts/prepare_data.py vtuad-metadata` downloads `metadata.csv` from the same record and checks its SHA-256.

External data: VTUAD v1.3.2 (training passages), HearMyShip (doi:10.57760/sciencedb.13099, CC0 1.0; the transfer test only, never training) and the Natural Earth 1:10m coastline (public domain; map only). Nothing else.

For the HearMyShip test, download the 15 spreadsheets of the folder "3rd octave measurments" from the Science Data Bank record. `scripts/hearmyship_table.py` checks each file against the MD5 the record publishes and writes the 25-band table (1,124 passages). It needs `openpyxl`, a dev dependency that `uv sync` installs.

## Reproduce the final submissions

All commands run from the package root with `PYTHONPATH=src:scripts` and `VESSEL_DATA_ROOT` set. Seeds are fixed in the scripts.

**From the included models (no training; needs only `raw/Test.csv` and `raw/sample_submission.csv`)**

```bash
python scripts/blend.py predict --blend models/blend_cnn_gbm_v5_PE --out sub12.csv   # #12
python scripts/predict.py --model models/v3_PD_vtuadk --out sub08.csv              # #8 (see the note below)
```

The commands below retrain every model from the data. They write to the same `models/` folders, so copy the included ones first if you want to compare.

**#12, blend of CNN and GBM (public 0.8128)**

```bash
python scripts/logo_validation.py --simulator v5 --prior P_E --out out/logo2_v5_P_E.json        # 697 s, Apple M4
python scripts/train_v3.py --simulator v5 --prior P_E --logo out/logo2_v5_P_E.npz \
    --k-rule regret_vtuad --out models/v5_E_vtuadk
python scripts/logo_cnn.py --simulator v5 --prior P_E --out out/logo_cnn_v5_P_E.json            # 1,707 s, GPU
python scripts/train_cnn.py --simulator v5 --prior P_E --logo out/logo_cnn_v5_P_E.npz --out models/cnn_v5_PE   # 423 s, GPU
python scripts/blend.py fit --member cnn_v5_PE=out/logo_cnn_v5_P_E.npz \
    --member v5_E_vtuadk=out/logo2_v5_P_E.npz --out models/blend_cnn_gbm_v5_PE             # weight 0.10 CNN, k 0.48
python scripts/blend.py predict --blend models/blend_cnn_gbm_v5_PE --out sub12.csv             # 34 s, CPU
```

**#8, GBM simulator v3 (public 0.8088)**

```bash
python scripts/logo_validation.py --simulator v3 --prior P_D --out out/logo2_v3_P_D.json        # 606 s, Apple M4
python scripts/train_v3.py --simulator v3 --prior P_D --logo out/logo2_v3_P_D.npz \
    --k-rule regret_vtuad --out models/v3_PD_vtuadk
python scripts/predict.py --model models/v3_PD_vtuadk --out sub08.csv
```

Submission #8 was made with an earlier `predict.py` that shrank the raw prediction before clipping it to [0, 1]. The included version clips first, as validation does. With the included code, 9 of the 1,500 shares of #8 differ, by at most 0.0116; the mean share (0.1864) is the same.

Determinism: LightGBM is deterministic for a fixed thread count (4) and platform. Across platforms the results agree closely but not bit for bit: retraining both submissions on Kaggle (Linux) gave the same k, centres and blend weight as the original runs, and Test shares within an RMSE of 0.007 (#8) and 0.008 (#12) of the submitted files (correlation 0.997). The CNN is not guaranteed to be bit-identical across CPU or GPU types: on two Kaggle CPU machines, #12 from the included models had an identical share column, and its unscored score column agreed to within 2e-8.

## Reproduce the write-up analysis

The analysis uses the stored final models (`models/` above) and the released SA data only; Test is not read.

```bash
python scripts/sa_analysis.py windows  --out out/sa
python scripts/sa_analysis.py predict  --out out/sa --model models/cnn_v5_PE
python scripts/sa_analysis.py predict  --out out/sa --model models/v5_E_vtuadk
python scripts/sa_analysis.py predict  --out out/sa --model models/v3_PD_vtuadk
python scripts/sa_analysis.py combine  --out out/sa --blend models/blend_cnn_gbm_v5_PE --model models/v3_PD_vtuadk
python scripts/sa_analysis.py profiles --out out/profiles
python scripts/station_holdout.py --shrink-from models/v5_E_vtuadk --out out/station_holdout.json
python -I scripts/hearmyship_table.py --src <15 spreadsheets> --out out/hearmyship_bands.csv
python scripts/hearmyship_eval.py --table out/hearmyship_bands.csv --shrink-from models/v5_E_vtuadk \
    --out out/hearmyship_eval.json
python scripts/coastline.py --out out/coast_sa.npz
python scripts/feature_importance.py --model models/v5_E_vtuadk --out out/importance_v5_E.json
python scripts/feature_importance.py --model models/v3_PD_vtuadk --out out/importance_v3_PD.json
```

Then gather the outputs in one folder (`sa/` from `out/sa`, `profiles.parquet`, `station_holdout.json`, `coast_sa.npz`, the two `importance_*.json` files, `stations.csv` from the SA archive, and in `validation/` the files `logo2_v5_P_E.json` and `blend_cnn_gbm_v5_PE/blend.json` renamed to `blend_cnn_gbm_v5_PE.json`) and run:

```bash
python scripts/writeup_figures.py --results <that folder> --out figures
```

This writes the figures and `numbers.json`. Run each `sa_analysis.py` step as its own process: LightGBM and PyTorch must not load in one process on macOS.

| Step | Time (Kaggle CPU, 4 cores) |
|---|---|
| windows (108,141 windows) | 187 s |
| predict: CNN / GBM v5 / GBM v3 | 243 s / 1,318 s / 1,305 s (mostly feature computation) |
| combine, profiles, feature_importance | 2 s, 68 s, 5 s each |
| station_holdout (6 recorder groups) | 6,121 s |
| hearmyship_eval (one GBM, two paired arms) | 1,062 s |

## Running on Kaggle

The runs in the write-up used `kaggle/runner/build.py`. It uploads only committed code (`src/`, `scripts/`) to a private Kaggle dataset, stamps it with a build ID, and starts a private notebook that stops if the mounted code is another build. It expects four private datasets (challenge data, code, models, the HearMyShip table) under the account in `OWNER`; change `OWNER` to use it under another account.
