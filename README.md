# Explainable Vulnerability Prioritisation

Code, data, results and demonstration prototype for the MSc AI and ML dissertation "Explainable
Vulnerability Prioritisation Using Multi-Factor Risk Scoring and Machine Learning" (University of
Portsmouth). The pipeline pulls CVE data from NVD, EPSS scores from FIRST.org and the CISA KEV catalogue,
builds a cleaned and labelled dataset, evaluates a multi-factor scoring algorithm and an XGBoost
classifier against CVSS-only and EPSS-only baselines, explains the classifier with SHAP, and serves the
result in a FastAPI and React prototype. Everything runs on CPU and uses public data only.

The prototype is a demonstration of the trained model, not the research result. Its three contextual
factors (system criticality, internet exposure, firewall depth) are simulated, not real asset data.

## Where each deliverable lives

The eight deliverables in the project specification (section 5):

| # | Deliverable | Location |
|---|---|---|
| 1 | Cleaned, labelled dataset (NVD + EPSS, KEV label) | `data/processed/features.parquet` (235,387 rows x 28 columns). CSV copy: run `python src/export_dataset_csv.py` to write `data/processed/features.csv` (45 MB, not committed). Per-split counts: `results/split_summary.csv`. Notebook: `notebooks/02_data_preparation.ipynb` |
| 2 | Multi-factor risk scoring algorithm | `src/scoring_algorithm.py` (weights and rationale in the docstrings); evaluation `src/evaluate_scoring_algorithm.py`, `src/evaluate_scoring_algorithm_v2.py`; results `results/baseline_comparison.csv`, `results/scoring_algorithm_ablation.csv`. Notebook: `notebooks/03_scoring_algorithm.ipynb` |
| 3 | Trained XGBoost classifier, tuning, baseline comparison | Final model `models/xgboost_v3_grouped_cwe.model`; tuning `src/tune_xgboost.py`; comparison `results/baseline_comparison.csv`, `results/threshold_analysis.csv`, `results/matched_recall_comparison.csv`, `results/xgboost_v3_feature_ablation.csv`. Notebook: `notebooks/04_model_training_and_comparison.ipynb` |
| 4 | SHAP analysis outputs | Dissertation figures `results/figures_final/` (beeswarm, waterfalls for the six demo CVEs, dependence plots); numbers `results/shap_validation_numbers.csv`. Notebook: `notebooks/05_shap_analysis.ipynb` |
| 5 | MLflow experiment tracking | `mlflow.db` (19 runs); flat export `results/mlflow_runs.csv`. See [MLflow runs](#mlflow-runs) |
| 6 | Web application (FastAPI, React) with SHAP and AI narratives | `prototype/` (overview, CVE detail with what-if, ranked list, evaluation, explanations, weights playground, batch scoring) (see [Run the prototype](#run-the-prototype) and `prototype/README.md`); demo screenshots `results/demo_screenshots/` |
| 7 | Dissertation | Submitted separately (not in this repository) |
| 8 | Project specification | Submitted separately (not in this repository) |

The whole pipeline, from the raw data to the SHAP analysis, is also in one self-contained notebook,
`notebooks/00_full_pipeline.ipynb` (see [Notebooks](#notebooks)).

A note on the tuning: `src/tune_xgboost.py` ran `RandomizedSearchCV` with 40 candidates, scored by PR-AUC
(`average_precision`), on a single predefined train/validation split (`PredefinedSplit`: fit on a
60,000-row sample of the 2016-2022 training split, score on the 2023 validation split). It did not use
k-fold cross-validation inside the training split, so the temporal boundary is respected. The best
parameters were refit on the full training split (v2) and reused for v3. Per-candidate scores were not
saved; the search configuration and best parameters are in the MLflow run "XGBoost multi-factor (v2
tuned)" and in `TUNED_PARAMS` in `src/train_v3_grouped_cwe.py`.

## Prerequisites

- **Docker** (Docker Desktop on Windows or macOS) to build and run the prototype. Nothing else is needed
  for the demo.
- **Python 3.13 or 3.14** and `pip` for the tests, notebooks and pipeline scripts.
- **Git**.
- Optional: an **Anthropic API key** for live LLM narratives (see below), and an NVD API key to re-fetch
  the raw data faster.

## Run the prototype

From a clean clone:

```bash
git clone <repository-url> vulnerability-prioritisation
cd vulnerability-prioritisation
docker build -t vuln-prioritisation-prototype .
docker run --rm -p 8000:8000 vuln-prioritisation-prototype
```

Open http://localhost:8000. The landing page summarises the results; the CVE detail page scores a CVE with
its SHAP explanation, narrative and what-if comparison; the ranked list covers the 2024-2025 test split.
The Evaluation page shows the test PR and ROC curves, the F2 operating point, the matched-recall comparison,
both ablations and all 12 models; the Explanations page shows global SHAP importance and the limitations of
the explanations; the weights playground re-scores the test split under different scoring-algorithm weights
(exploratory, not part of the reported evaluation); and the Batch page scores up to 500 pasted CVE IDs with
a CSV download. See `prototype/README.md` for what each page reads.
The first build takes a few minutes (it installs the Python and Node
dependencies and builds the React frontend inside the image).

### Optional: live LLM narratives

The risk narrative under each SHAP explanation works without any key:

- the six demo CVEs (CVE-2021-44228, CVE-2021-34527, CVE-2017-0144, CVE-2019-0708, CVE-2020-1472,
  CVE-2024-4577) and the Log4Shell what-if used in the screenshots have **cached LLM narratives** in
  `prototype/backend/narrative_cache/`, served offline;
- every other CVE gets a deterministic **template narrative** built from the same SHAP values.

To generate new narratives live, copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY`, and pass the file
to the container:

```bash
cp .env.example .env        # then edit .env and set ANTHROPIC_API_KEY
docker run --rm -p 8000:8000 --env-file .env vuln-prioritisation-prototype
```

`GET http://localhost:8000/api/health` reports `"narrative_llm_available": true` when a key is set (the key
itself is never returned, logged, cached or copied into the image).

## Run the tests

```bash
python -m pip install -r prototype/backend/requirements-test.txt
python -m playwright install chromium     # only for the browser tests
python -m pytest prototype/backend/tests
```

The API tests load the real model and dataset and mock the Anthropic SDK, so they need no key and make no
network calls. The browser tests (`test_ranked_ui.py`, `test_pages_ui.py`, `test_analysis_ui.py`) drive the running prototype
in headless Chromium; start the container first (as above, port 8000) or they are skipped.

## Notebooks

### Full pipeline in one notebook

`notebooks/00_full_pipeline.ipynb` runs the complete pipeline with the code of every `src/` module inlined
(no imports from `src/`): data collection, cleaning and KEV labelling, the temporal split, feature
engineering with the seeded simulated context, scoring algorithm v1 and v2 with the weight ablation, the
baselines, XGBoost v1 to v4b, evaluation (F2 threshold, matched recall), the feature-group ablation, and
the SHAP analysis with the age and `cvss_version` checks, then the feature provenance audit, error
analysis and calibration. Its last section compares every recomputed number with the results files and
asserts they are equal: 1,027 values (474 headline numbers and 553 from the provenance, error-analysis
and calibration section), all equal in the saved run.
It is generated from the scripts by `tools/build_full_notebook.py`, so its code is the scripts' code.

- It writes only to `notebook_outputs/` (gitignored, about 23 MB); it never changes `results/`,
  `models/` or `mlflow.db`, and does not log MLflow runs.
- Flags in the first cell: `DOWNLOAD_RAW = False` (use the cached raw files) and `RUN_TUNING = False`
  (use the stored tuned hyperparameters instead of the 40-candidate search).
- Runtime with the default flags: about 1.5 minutes on a 20-thread CPU; no cell takes more than a
  minute.
- **What a marker needs.** The raw files are not in the repository (`data/raw/` is gitignored, 1.8 GB:
  NVD 42 files, 1,393 MB; EPSS monthly snapshots 63 files, 390 MB; current EPSS 10 MB; KEV 1.2 MB).
  From a clean clone the notebook detects that `data/raw/` is missing, loads the committed
  `data/processed/features.parquet` instead, and runs everything from the modelling dataset onwards.
  To run sections 1 to 3 from raw data, either copy `data/raw/` across or set `DOWNLOAD_RAW = True`
  (several hours for NVD; an NVD API key in `.env` makes it faster).

```bash
python -m pip install -r requirements.txt
python tools/build_full_notebook.py          # only after changing src/
cd notebooks
python -m jupyter nbconvert --to notebook --execute --inplace 00_full_pipeline.ipynb
```

### Stage notebooks

One notebook per stage, executed and saved with outputs. They call the existing scripts and read the
existing results files; they do not retrain anything or write results. Each recomputes the key figures
and shows them next to the results-file value with a match column.

| Notebook | Stage |
|---|---|
| `notebooks/02_data_preparation.ipynb` | Cleaned, labelled dataset and temporal splits |
| `notebooks/03_scoring_algorithm.ipynb` | Multi-factor scoring algorithm v1 and v2, weight ablation |
| `notebooks/04_model_training_and_comparison.ipynb` | Tuning protocol, saved models re-evaluated, full comparison |
| `notebooks/05_shap_analysis.ipynb` | SHAP values for the validation CVEs, dissertation figures |

To re-execute them:

```bash
python -m pip install -r requirements.txt
cd notebooks
python -m jupyter nbconvert --to notebook --execute --inplace 0[2-5]_*.ipynb
```

## MLflow runs

All training and evaluation runs are in the local SQLite tracking store `mlflow.db` (experiment
"vulnerability-prioritisation", 19 runs). Two ways to review them locally:

```bash
# 1. Flat CSV of every run's parameters, metrics and tags -> results/mlflow_runs.csv
python src/export_mlflow_runs.py

# 2. The MLflow UI at http://localhost:5000
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

On Python 3.14, MLflow 3.14's UI server fails to start (`ImportError: cannot import name 'Traversable'
from 'importlib.abc'`); the CSV export still works. Run the UI from the official MLflow image instead (from
the repo root; on Windows use PowerShell, or Git Bash with `MSYS_NO_PATHCONV=1`):

```bash
docker run --rm -p 5000:5000 -v "${PWD}/mlflow.db:/mlflow/mlflow.db:ro" ghcr.io/mlflow/mlflow:v3.14.0 \
  mlflow ui --backend-store-uri sqlite:////mlflow/mlflow.db --host 0.0.0.0 --port 5000
```

## Pipeline order

The committed dataset, models and results files are everything needed to review the work; re-running the
pipeline is not necessary. To reproduce it from scratch:

```bash
python -m pip install -r requirements.txt
cp .env.example .env    # optionally set NVD_API_KEY (faster NVD fetch)
```

| Step | Script | Output |
|---|---|---|
| 1. Fetch | `src/fetch_nvd.py`, `src/fetch_epss.py`, `src/fetch_epss_historical.py`, `src/fetch_kev.py` | `data/raw/` (several GB, hours for NVD) |
| 2. Merge | `src/merge_datasets.py` | `data/processed/merged_cves.parquet` |
| 3. Features and splits | `src/feature_engineering.py` | `data/processed/features.parquet` |
| 4. Baselines and XGBoost v1 | `src/train_baselines_and_model.py` | `models/xgboost_v1.model`, `results/baseline_comparison.csv` |
| 5. Tuning (v2) | `src/tune_xgboost.py` | `models/xgboost_v2_tuned.model` |
| 6. Final model (v3) | `src/train_v3_grouped_cwe.py` | `models/xgboost_v3_grouped_cwe.model` |
| 7. Other baselines | `src/train_sklearn_baselines.py`, `src/train_rf_balanced.py` | rows in `results/baseline_comparison.csv` |
| 8. Scoring algorithm | `src/evaluate_scoring_algorithm.py`, then `src/evaluate_scoring_algorithm_v2.py` | rows in `results/baseline_comparison.csv`, `results/scoring_algorithm_ablation.csv` |
| 9. Further analyses | `src/ablate_xgboost_features.py`, `src/train_v4_lean.py`, `src/train_v3_no_cvss_version.py`, `src/age_decile_analysis.py` | `results/xgboost_v3_feature_ablation.csv`, `models/xgboost_v4*.model`, `results/v3_comparison_no_cvss_version.csv`, `results/age_decile_analysis.csv` |
| 10. Thresholds and SHAP numbers | `src/export_dissertation_numbers.py` | `results/threshold_analysis.csv`, `results/matched_recall_comparison.csv`, `results/shap_validation_numbers.csv` |
| 11. SHAP figures | `src/shap_validation.py`, `src/generate_final_figures.py`, `src/export_demo_waterfalls.py` | `results/shap_*`, `results/figures_final/` |
| 12. Exports | `src/export_dataset_csv.py`, `src/export_split_summary.py`, `src/export_cvss_version_kev.py`, `src/export_mlflow_runs.py` | `data/processed/features.csv`, `results/split_summary.csv`, `results/cvss_version_kev_counts.csv`, `results/mlflow_runs.csv` |
| 13. Prototype analysis pages | `src/export_evaluation_curves.py`, `src/export_shap_summary.py` | `results/evaluation_curves.json`, `results/shap_mean_abs.csv`, `results/shap_internet_exposure_direction.csv` |
| 14. Robustness checks and raw-data manifest | `src/common_cohort_check.py`, `src/common_window_check.py`, `src/raw_data_manifest.py` | `results/common_cohort_comparison.csv`, `results/common_cohort_bootstrap.csv`, `results/common_window_comparison.csv`, `results/common_window_bootstrap.csv`, `results/raw_data_manifest.csv` |

Steps 1 to 3 need the raw downloads (`data/raw/`, not committed); `results/raw_data_manifest.csv` lists every
raw file with its snapshot or release date, download date, size and SHA-256, and `src/raw_data_manifest.py`
rebuilds it from a copy of `data/raw/`. Steps 4 to 14 (apart from the manifest), the notebooks and the prototype
start from the committed `data/processed/features.parquet` and need no raw data.

The training and evaluation scripts in steps 4 to 9 append their rows to `results/baseline_comparison.csv`
and log a new MLflow run each time, so re-running one against the committed files duplicates its rows and
runs. `src/backfill_mlflow_runs.py` was a one-off that logged runs completed before tracking was set up;
do not re-run it. NVD limits each request to a 120-day publish-date window (`fetch_nvd.py` chunks and
caches per window) and rate-limits to 5 requests per 30 s without a key (50 with one).

## Data sources

- NVD CVE API 2.0: CVE metadata, CVSS scores, CWE classification.
- EPSS (FIRST.org, via epss.cyentia.com): exploitation probability scores, looked up historically as of
  each CVE's split boundary to avoid leakage.
- CISA Known Exploited Vulnerabilities catalogue: the ground-truth label (chosen over an EPSS threshold to
  avoid label/feature circularity).

Notices and attribution (also shown in the prototype's page footer):

- This product uses the NVD API but is not endorsed or certified by the NVD.
- EPSS scores from FIRST, https://www.first.org/epss
- Known Exploited Vulnerabilities catalogue from CISA,
  https://www.cisa.gov/known-exploited-vulnerabilities-catalog, released under CC0 1.0
