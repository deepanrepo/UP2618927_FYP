# Single-container build for the vulnerability-prioritisation prototype:
# React is built to static files and served by FastAPI, per the project's
# "minimal, no polish" prototype scope. Build context is the repo root.
#
#   docker build -t vuln-prioritisation-prototype .
#   docker run --rm -p 8000:8000 vuln-prioritisation-prototype
#   docker run --rm -p 8000:8000 --env-file .env vuln-prioritisation-prototype   (LLM narratives)
#
# The image never contains .env or the API key; without --env-file the
# narrative endpoint serves cached LLM narratives or the offline template.
#   -> http://localhost:8000

# ---- Stage 1: build the React frontend ----
FROM node:20-slim AS frontend-build
WORKDIR /frontend
COPY prototype/frontend/package.json prototype/frontend/package-lock.json* ./
RUN npm install
COPY prototype/frontend/ ./
RUN npm run build

# ---- Stage 2: Python backend, serving the built frontend as static files ----
FROM python:3.13-slim AS backend
WORKDIR /app
ENV PYTHONPATH=/app \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt fastapi "uvicorn[standard]" anthropic==2.3.0

COPY config.py ./
COPY src/ ./src/
COPY models/xgboost_v3_grouped_cwe.model ./models/xgboost_v3_grouped_cwe.model
COPY data/processed/features.parquet ./data/processed/features.parquet
# Results files and figures the overview, evaluation and explanations pages read.
COPY results/split_summary.csv results/baseline_comparison.csv results/threshold_analysis.csv results/matched_recall_comparison.csv results/xgboost_v3_feature_ablation.csv results/scoring_algorithm_ablation.csv results/evaluation_curves.json results/shap_mean_abs.csv results/shap_internet_exposure_direction.csv results/age_decile_analysis.csv results/cvss_version_kev_counts.csv results/v3_comparison_no_cvss_version.csv ./results/
COPY results/figures_final/09_dependence_internet_exposure.png ./results/figures_final/
COPY results/figures_final/untitled/fig5_4_shap_summary_beeswarm.png ./results/figures_final/untitled/
COPY prototype/__init__.py ./prototype/__init__.py
COPY prototype/backend/ ./prototype/backend/
COPY --from=frontend-build /frontend/dist ./prototype/backend/static

EXPOSE 8000
CMD ["uvicorn", "prototype.backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
