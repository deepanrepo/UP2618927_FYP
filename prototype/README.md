# Prototype: CVE Scoring + SHAP Explanation Dashboard

Minimal research prototype, kept deliberately small per the project's research classification. It is a demonstration of the trained model and its explanations, not a production vulnerability management tool.

Serves the actual XGBoost v3 model (`models/xgboost_v3_grouped_cwe.model`) and `data/processed/features.parquet` from this repo. It is unrelated to the separate prototype under `Submission_Work_Dir/prototype`, which serves a different, earlier project iteration - do not conflate the two.

## What it does

Three pages, styled in the University of Portsmouth palette to match the presentation deck:

- **Overview** (landing page): what the tool does; headline facts read from the results files (test-split CVE and KEV-positive counts from `results/split_summary.csv`, test PR-AUC for EPSS-only, Logistic Regression, XGBoost v3, scoring algorithm v2 and CVSS-only from `results/baseline_comparison.csv`) with a bar chart; and a note that the contextual factors are simulated and the prototype is a demonstration, not the research result.
- **CVE detail**: look up any CVE in `features.parquet`. A summary card shows the KEV badge, split, CVSS severity and score, EPSS score and the v3 model's P(KEV), labelled above or below the F2-optimal triage threshold (`results/threshold_analysis.csv`). Next to it, a diverging SHAP bar chart (purple raises the estimate, blue lowers it, with each feature's value and its SHAP value to 2 d.p.). Below, a 3-5 sentence plain-English **risk narrative** (project spec aim 4) labelled **LLM**, **LLM (cached)** or **Template**.
- **What-if** (on the CVE detail page): override the three simulated contextual factors (`system_criticality`, `internet_exposure`, `firewall_depth`) and compare the original and what-if P(KEV), the changed factors and the SHAP values that changed, with the what-if narrative. These factors are synthetic, consistent with the project's public-data-only ethics scope; there is no real organisational asset data anywhere in this prototype.
- **Ranked list**: the test-split CVEs (2024-2025), sortable by model probability or scoring-algorithm v2 score, filterable by CVSS severity band and publication year (spec: "filtering and sorting of vulnerabilities by adjusted risk score"), paginated, with severity chips and a KEV badge. Clicking a row opens the CVE detail page.

- **Evaluation**: precision-recall and ROC curves on the test split for EPSS-only, Logistic Regression, XGBoost v3, scoring algorithm v2 and CVSS-only, with the XGBoost v3 F2 operating point (threshold 0.0246) marked; the matched-recall comparison (EPSS-only 28.2% against v3 11.2% precision); the feature-group and scoring-weight ablations as bar charts; and validation and test ROC-AUC and PR-AUC for all 12 models. Curve points come from `results/evaluation_curves.json` (written by `src/export_evaluation_curves.py` from the saved models and existing scoring code; each area equals `results/baseline_comparison.csv` to 4 d.p.), everything else from the results files named on the page.
- **Explanations**: mean absolute SHAP value per feature (`results/shap_mean_abs.csv`, from `src/export_shap_summary.py` on the beeswarm's 20,000-row sample), the beeswarm and internet exposure dependence figures from `results/figures_final/`, and a panel on three limitations of the explanations, each with its numbers and source files.
- **Weights playground**: sliders for the six scoring algorithm weights, starting at v2. Each change (debounced 300 ms) re-scores the 88,119 test CVEs with `compute_risk_score` and shows test PR-AUC and ROC-AUC, the top 20 and the change against v2; the v2 weights reproduce the reported 0.0741. Labelled as exploratory, not part of the reported evaluation. Typical response about 90 ms.
- **Batch**: paste CVE IDs or load a text or CSV file (up to 500 IDs, found anywhere in the text); returns a table ranked by P(KEV) with the scoring v2 score, severity, KEV label and top three SHAP drivers, lists IDs that are not in the dataset separately, and downloads as CSV. Template narratives only; batch mode never calls the LLM.

Pages have their own URLs (`#/overview`, `#/cve/CVE-2021-44228`, `#/ranked`, `#/evaluation`, `#/explanations`, `#/playground`, `#/batch`).

## Risk narrative

`POST /api/narrative/{cve_id}` takes the same optional context overrides as `/score` (JSON body) and returns a narrative built only from that score and its SHAP values:

- **LLM** (`source: "llm"`): written by Claude via the Anthropic Python SDK. Set `ANTHROPIC_API_KEY` (and optionally `NARRATIVE_MODEL`, default `claude-opus-5-5`) in the repo's `.env`. The prompt's grounding rules: use only the supplied values; no outside facts about the CVE; name the top 3 drivers and their direction; state the predicted probability; say the three contextual factors are simulated; and, if `cvss_version` is a top driver, say it reflects NVD re-scoring rather than a property of the vulnerability. The model receives values already rounded as the UI shows them (P(KEV) to 3 d.p., percentage to 1 d.p., EPSS to 3 d.p., SHAP to 2 d.p.), and the returned text is checked mechanically against those rules before it is shown or cached, including that it quotes no number outside those values, no raw field name (snake_case token), and no SHAP value phrased as a change ("by +0.72"); SHAP values are written "with a SHAP value of +0.72".
- **Template** (`source: "template"`): a deterministic narrative from the same SHAP values, used when there is no key, the call errors or is refused, takes longer than 8 s (`NARRATIVE_TIMEOUT_S`), or fails the grounding check. `fallback_reason` says which. This path needs no internet, so the live demo always works.
- **Cache**: grounded LLM narratives are stored in `prototype/backend/narrative_cache/`, keyed by CVE, overrides and prompt version, and served without a key or connection. Pre-generate the demo CVEs once, online: `python prototype/backend/pregenerate_narratives.py`.

The API key is never logged, returned, cached or baked into the Docker image.

## Run with Docker (recommended)

Single container: React is built to static files and served by FastAPI.

```bash
docker build -t vuln-prioritisation-prototype .
docker run --rm -p 8000:8000 vuln-prioritisation-prototype                  # template / cached narratives
docker run --rm -p 8000:8000 --env-file .env vuln-prioritisation-prototype  # live LLM narratives
```

Then open http://localhost:8000.

## Tests

```bash
python -m pytest prototype/backend/tests
```

The Anthropic SDK is mocked; no test makes a network call or needs a key.

`test_ranked_ui.py` is a browser test (headless Chromium via Playwright) against the running app, by default the Docker image on port 8000 (`PROTOTYPE_URL` to override). It changes the ranked-list filter twice in quick succession with the first response held back, and checks that the table shows the second filter's results and count. It is skipped when the app is not running.

`test_pages_ui.py` drives the three pages the same way: the overview's figures against the results files, the Log4Shell detail page (P(KEV) 0.354, ten SHAP rows, narrative badge), the what-if comparison (0.354 to 0.361), and pagination plus row click in the ranked list.

`test_analysis_pages.py` (API) and `test_analysis_ui.py` (browser) cover the four analysis pages: curve areas against the reported AUCs, the operating point and matched recall, the 12-model table, the explanation numbers against their results files, the playground's default-weights PR-AUC (0.0741) and re-scoring, and batch ranking, unknown IDs, the 500-ID cap, CSV download and the absence of LLM calls.

## Run locally without Docker

Backend (from `prototype/backend/`):

```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --reload --port 8000
```

Frontend (from `prototype/frontend/`, separate terminal):

```bash
npm install
npm run dev
```

Then open http://localhost:5173 (the Vite dev server proxies `/api/*` to `http://127.0.0.1:8000`, see `vite.config.js`).

Note: if `npm install` fails with a `tar`/`EBADF` error, it is very likely because this repo lives inside a cloud-synced folder (e.g. Google Drive Desktop) whose virtual filesystem doesn't support the file operations `npm` needs. The Docker build sidesteps this entirely, since `npm install` runs inside the container's own filesystem - use Docker if you hit this.

## API

- `GET /api/health`
- `GET /api/cves/search?q=<partial-id>&limit=20`
- `GET /api/context-options`: allowed values for the three overridable contextual factors
- `GET /api/cve/{cve_id}/score?system_criticality=&internet_exposure=&firewall_depth=`: all three override params are optional
- `POST /api/narrative/{cve_id}`: body `{"system_criticality": ..., "internet_exposure": ..., "firewall_depth": ...}`, all optional
- `GET /api/ranked?limit=15&offset=0&severity=Critical&year=2025&sort_by=predicted_probability|risk_score_v2&order=desc|asc`
- `GET /api/overview`: headline facts for the overview page, read from `results/split_summary.csv`, `results/baseline_comparison.csv` and `results/threshold_analysis.csv`, each with its source file
- `GET /api/evaluation`: curves, operating point, matched recall, ablations and the model table, each with its source file
- `GET /api/explanations`: global SHAP importance, figure links and the three limitations with their numbers and sources
- `GET /api/figures/{name}`: the two figures the Explanations page shows
- `GET /api/playground/defaults` and `POST /api/playground`: body `{"weights": {six weights between 0 and 1}}`
- `POST /api/batch` and `POST /api/batch/csv`: body `{"text": "<pasted IDs or CSV content>"}`
