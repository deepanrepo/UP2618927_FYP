"""Minimal FastAPI prototype backend for the vulnerability prioritisation
pipeline in this repo (26Jul2026/vulnerability-prioritisation).

Deliberately small, per the project's research classification: a live
scoring+explanation endpoint, a ranked list of test-split CVEs, a
plain-English risk narrative, and a search endpoint; no auth, no database.
Serves the actual trained XGBoost v3 model and features.parquet from this
repo - not the separate, unrelated prototype under Submission_Work_Dir.

CVE-to-"asset" context uses the three contextual factors already simulated
into features.parquet at feature-engineering time (system_criticality,
internet_exposure, firewall_depth) - synthetic, public-data-only, no real
organisational data, consistent with the project's ethics scope. The score
endpoint allows overriding those three factors per-request so the same CVE
can be re-scored under a different hypothetical asset context, which is the
core research idea this dashboard is meant to demonstrate.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

# ANTHROPIC_API_KEY / NARRATIVE_MODEL for the narrative endpoint. Locally they
# come from the repo's .env; in Docker, pass them with --env-file (the image
# never contains .env). Existing environment variables take precedence.
load_dotenv(PROJECT_ROOT / ".env", override=False)

from evaluate_scoring_algorithm import evaluate_score  # noqa: E402
from feature_engineering import SPLIT_REFERENCE_DATE  # noqa: E402
from scoring_algorithm import WEIGHTS_V2, compute_risk_score  # noqa: E402
from train_baselines_and_model import load_data  # noqa: E402
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH, add_grouped_cwe  # noqa: E402

from .narrative import FEATURE_LABELS, build_payload, generate_narrative, template_narrative  # noqa: E402

OVERRIDABLE_CONTEXT_FEATURES = ["system_criticality", "internet_exposure", "firewall_depth"]

RESULTS_DIR = PROJECT_ROOT / "results"
# Models on the overview page: (row in results/baseline_comparison.csv, label).
OVERVIEW_MODELS = [
    ("EPSS-only", "EPSS-only"),
    ("Logistic Regression", "Logistic Regression"),
    ("XGBoost multi-factor (v3 grouped-CWE)", "XGBoost v3"),
    ("Multi-factor scoring algorithm (v2 evidence-informed)", "Scoring algorithm v2"),
    ("CVSS-only", "CVSS-only"),
]

# Every model in results/baseline_comparison.csv, in the order of the
# Evaluation page's table, with its display label.
MODEL_LABELS = {
    "EPSS-only": "EPSS-only",
    "Logistic Regression": "Logistic Regression",
    "XGBoost multi-factor (v3 grouped-CWE)": "XGBoost v3",
    "XGBoost multi-factor (v2 tuned)": "XGBoost v2 (tuned)",
    "XGBoost v4b (EPSS + age + cvss_base_score)": "XGBoost v4b (EPSS, age, CVSS base score)",
    "XGBoost v4 (EPSS + age only)": "XGBoost v4 (EPSS and age only)",
    "Random Forest (class_weight=balanced)": "Random Forest (balanced class weights)",
    "Random Forest": "Random Forest",
    "Multi-factor scoring algorithm (v2 evidence-informed)": "Scoring algorithm v2",
    "Multi-factor scoring algorithm": "Scoring algorithm v1",
    "XGBoost multi-factor": "XGBoost v1 (untuned)",
    "CVSS-only": "CVSS-only",
}
FACTOR_LABELS = {
    "epss_score": "EPSS score",
    "cvss_base_score": "CVSS base score",
    "internet_exposure": "Internet exposure",
    "system_criticality": "System criticality",
    "firewall_depth": "Firewall depth (inverse)",
    "vulnerability_age": "Vulnerability age",
}
TOP_PLAYGROUND = 20
BATCH_LIMIT = 500
CVE_ID_PATTERN = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)

# CVSS v3.x qualitative bands, as used in the dissertation's severity table.
SEVERITY_BANDS = ["Low", "Medium", "High", "Critical"]
UNSCORED_BAND = "Unscored"

app = FastAPI(
    title="Vulnerability Prioritisation - Prototype API",
    description=(
        "Minimal research prototype: scores a CVE with the trained XGBoost v3 "
        "model and returns its SHAP explanation. Not a production tool."
    ),
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# The evaluation response carries full curve points (about 2 MB as JSON).
app.add_middleware(GZipMiddleware, minimum_size=1000)


@lru_cache(maxsize=1)
def get_model() -> xgb.XGBClassifier:
    model = xgb.XGBClassifier()
    model.load_model(str(V3_MODEL_PATH))
    return model


@lru_cache(maxsize=1)
def get_data() -> pd.DataFrame:
    df = load_data()
    df = add_grouped_cwe(df)
    return df.set_index("cve_id", drop=False)


@lru_cache(maxsize=1)
def get_explainer() -> shap.TreeExplainer:
    return shap.TreeExplainer(get_model())


@lru_cache(maxsize=1)
def get_context_categories() -> dict[str, list[str]]:
    df = get_data()
    return {col: sorted(df[col].cat.categories.tolist()) for col in OVERRIDABLE_CONTEXT_FEATURES}


def severity_band(cvss_base_score: pd.Series) -> pd.Series:
    bands = pd.cut(cvss_base_score, bins=[-0.01, 3.95, 6.95, 8.95, 10.0], labels=SEVERITY_BANDS)
    return bands.astype(object).where(cvss_base_score.notna(), UNSCORED_BAND)


@lru_cache(maxsize=1)
def get_ranked_test_split() -> pd.DataFrame:
    """Every test-split CVE scored once, under the dataset's own (simulated)
    context: the v3 model probability and the scoring algorithm v2 score."""
    df = get_data()
    test = df[df["split"] == "test"]
    ranked = pd.DataFrame({
        "cve_id": test["cve_id"],
        "published_year": test["published_date"].dt.year,
        "cvss_base_score": test["cvss_base_score"],
        "severity_band": severity_band(test["cvss_base_score"]),
        "epss_score": test["epss_score"],
        "kev_label": test["kev_label"].astype(int),
        "predicted_probability": get_model().predict_proba(test[MODEL_FEATURES_V3])[:, 1],
        "risk_score_v2": compute_risk_score(test, WEIGHTS_V2),
    })
    ranked["overall_rank"] = ranked["predicted_probability"].rank(ascending=False, method="first").astype(int)
    return ranked.reset_index(drop=True)


def _clean(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and np.isnan(value):
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def compute_score(cve_id: str, overrides: dict[str, Optional[str]]) -> dict[str, Any]:
    df = get_data()
    if cve_id not in df.index:
        raise HTTPException(status_code=404, detail=f"CVE not found in features.parquet: {cve_id}")

    row = df.loc[[cve_id]]
    X_row = row[MODEL_FEATURES_V3].copy()

    categories = get_context_categories()
    applied_overrides: dict[str, str] = {}
    for col, value in overrides.items():
        if value is None or value == "":
            continue
        if value not in categories[col]:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid value for {col}: {value!r}. Allowed: {categories[col]}",
            )
        X_row[col] = pd.Categorical([value], categories=categories[col])
        applied_overrides[col] = value

    model = get_model()
    proba = float(model.predict_proba(X_row)[0, 1])
    shap_row = get_explainer()(X_row).values[0]
    return build_score(row, X_row, proba, shap_row, applied_overrides)


def build_score(row: pd.DataFrame, X_row: pd.DataFrame, proba: float, shap_row: np.ndarray,
                applied_overrides: dict[str, str]) -> dict[str, Any]:
    """The /score response for one CVE from its model inputs, probability and
    SHAP values (shared by the single-CVE and batch endpoints)."""
    cve_id = row["cve_id"].iloc[0]
    drivers = sorted(
        (
            {
                "feature": feat,
                "label": FEATURE_LABELS.get(feat, feat),
                "feature_value": _clean(X_row[feat].iloc[0]),
                "shap_value": round(float(val), 4),
            }
            for feat, val in zip(MODEL_FEATURES_V3, shap_row)
        ),
        key=lambda d: abs(d["shap_value"]),
        reverse=True,
    )

    # Display fields for the summary card. These come from the CVE's own row and
    # are never affected by the context overrides.
    cvss = row["cvss_base_score"]
    return {
        "cve_id": cve_id,
        "split": row["split"].iloc[0],
        "kev_label": int(row["kev_label"].iloc[0]),
        "published_date": str(row["published_date"].iloc[0]),
        "cvss_base_score": _clean(cvss.iloc[0]),
        "severity_band": severity_band(cvss).iloc[0],
        "epss_score": _clean(row["epss_score"].iloc[0]),
        "predicted_probability": round(proba, 4),
        "context_overrides_applied": applied_overrides,
        "shap_explanation": drivers,
    }


@app.get("/api/health")
def health() -> dict[str, Any]:
    df = get_data()
    # Whether a key is configured for live narratives; never the key itself.
    llm_available = bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    return {"status": "ok", "model": V3_MODEL_PATH.name, "rows": int(len(df)),
            "narrative_llm_available": llm_available}


@app.get("/api/context-options")
def context_options() -> dict[str, list[str]]:
    return get_context_categories()


@app.get("/api/cves/search")
def search_cves(q: str = Query(default="", min_length=0), limit: int = Query(default=20, ge=1, le=100)) -> dict[str, Any]:
    df = get_data()
    if q:
        matches = df[df["cve_id"].str.contains(q, case=False, na=False)]
    else:
        matches = df
    matches = matches.sort_values("published_date", ascending=False).head(limit)
    items = [
        {"cve_id": row["cve_id"], "split": row["split"], "kev_label": int(row["kev_label"])}
        for _, row in matches.iterrows()
    ]
    return {"items": items}


@app.get("/api/cve/{cve_id}/score")
def score_cve(
    cve_id: str,
    system_criticality: Optional[str] = None,
    internet_exposure: Optional[str] = None,
    firewall_depth: Optional[str] = None,
) -> dict[str, Any]:
    return compute_score(cve_id, {
        "system_criticality": system_criticality,
        "internet_exposure": internet_exposure,
        "firewall_depth": firewall_depth,
    })


class NarrativeRequest(BaseModel):
    system_criticality: Optional[str] = None
    internet_exposure: Optional[str] = None
    firewall_depth: Optional[str] = None


@app.post("/api/narrative/{cve_id}")
def narrative(cve_id: str, body: Optional[NarrativeRequest] = None) -> dict[str, Any]:
    """3-5 sentence plain-English narrative for the same score and SHAP
    output /score returns, with the same optional context overrides."""
    overrides = (body or NarrativeRequest()).model_dump()
    return generate_narrative(compute_score(cve_id, overrides))


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    """Headline facts for the landing page, read from the committed results
    files (never recomputed here), each with the file it came from."""
    try:
        splits = pd.read_csv(RESULTS_DIR / "split_summary.csv").set_index("split")
        comparison = pd.read_csv(RESULTS_DIR / "baseline_comparison.csv")
        thresholds = pd.read_csv(RESULTS_DIR / "threshold_analysis.csv").set_index("split")
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Results file missing: {Path(e.filename).name}")

    test = comparison[comparison["split"] == "test"].set_index("model")
    return {
        "test_split": {
            "years": splits.loc["test", "years"],
            "n_cves": int(splits.loc["test", "n_rows"]),
            "kev_positive": int(splits.loc["test", "kev_positive"]),
            "kev_rate_pct": float(splits.loc["test", "kev_rate_pct"]),
            "source": "results/split_summary.csv",
        },
        "test_pr_auc": {
            "models": [
                {"key": key, "label": label, "pr_auc": float(test.loc[key, "pr_auc"]),
                 "n_rows": int(test.loc[key, "n_rows"])}
                for key, label in OVERVIEW_MODELS
            ],
            "source": "results/baseline_comparison.csv",
        },
        "triage_threshold": {
            "value": float(thresholds.loc["validation", "threshold"]),
            "basis": "F2-optimal threshold on the validation split's precision-recall curve",
            "source": "results/threshold_analysis.csv",
        },
    }


@app.get("/api/ranked")
def ranked(
    limit: int = Query(default=15, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    severity: Optional[Literal["Low", "Medium", "High", "Critical", "Unscored"]] = None,
    year: Optional[int] = None,
    sort_by: Literal["predicted_probability", "risk_score_v2"] = "predicted_probability",
    order: Literal["desc", "asc"] = "desc",
) -> dict[str, Any]:
    """Test-split CVEs ranked by risk, filterable by CVSS severity band and
    publication year, sortable by model probability or scoring algorithm v2.
    `rank` is the position by model probability within the current filter;
    `overall_rank` is the position across the whole test split."""
    table = get_ranked_test_split()
    if severity:
        table = table[table["severity_band"] == severity]
    if year is not None:
        table = table[table["published_year"] == year]
    table = table.assign(rank=table["predicted_probability"].rank(ascending=False, method="first").astype(int))
    table = table.sort_values(sort_by, ascending=(order == "asc"), na_position="last", kind="mergesort")
    page = table.iloc[offset:offset + limit]
    rows = [{k: _clean(v) for k, v in rec.items()} for rec in page.to_dict("records")]
    for r in rows:
        r["predicted_probability"] = round(r["predicted_probability"], 4)
        if r["risk_score_v2"] is not None:
            r["risk_score_v2"] = round(r["risk_score_v2"], 1)
    return {
        "total_matching": int(len(table)),
        "offset": offset,
        "filters": {"severity": severity, "year": year},
        "sort": {"by": sort_by, "order": order},
        "available_years": sorted(get_ranked_test_split()["published_year"].unique().tolist()),
        "items": rows,
    }


def _read_results(*names: str) -> list[pd.DataFrame]:
    try:
        return [pd.read_csv(RESULTS_DIR / n) for n in names]
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Results file missing: {Path(e.filename).name}")


@lru_cache(maxsize=1)
def _evaluation_curves() -> dict[str, Any]:
    path = RESULTS_DIR / "evaluation_curves.json"
    if not path.exists():
        raise HTTPException(status_code=503, detail="Results file missing: evaluation_curves.json")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/evaluation")
def evaluation() -> dict[str, Any]:
    """Everything on the Evaluation page, read from results files (never
    recomputed here), each block with the file it came from."""
    comparison, thresholds, matched, group_ablation, weight_ablation = _read_results(
        "baseline_comparison.csv", "threshold_analysis.csv", "matched_recall_comparison.csv",
        "xgboost_v3_feature_ablation.csv", "scoring_algorithm_ablation.csv")
    curves = _evaluation_curves()

    table = comparison.pivot(index="model", columns="split", values=["roc_auc", "pr_auc"])
    models = [{
        "model": m, "label": MODEL_LABELS.get(m, m),
        "validation_roc_auc": float(table.loc[m, ("roc_auc", "validation")]),
        "validation_pr_auc": float(table.loc[m, ("pr_auc", "validation")]),
        "test_roc_auc": float(table.loc[m, ("roc_auc", "test")]),
        "test_pr_auc": float(table.loc[m, ("pr_auc", "test")]),
    } for m in MODEL_LABELS if m in table.index]

    test_op = thresholds.set_index("split").loc["test"]
    full = group_ablation[group_ablation["n_features_removed"] == 0].iloc[0]
    return {
        "curves": {"split": "test", "models": curves["models"], "source": "results/evaluation_curves.json",
                   "auc_source": curves["source_of_reported_auc"]},
        "operating_point": {
            "model": "XGBoost v3", "split": "test", "threshold": float(test_op["threshold"]),
            "precision": float(test_op["precision"]), "recall": float(test_op["recall"]),
            "f2": float(test_op["f2"]),
            "basis": "F2-optimal threshold on the validation precision-recall curve, applied unchanged to test",
            "source": "results/threshold_analysis.csv",
        },
        "matched_recall": {
            "rows": [{"model": r["model"], "threshold": float(r["threshold"]), "recall": float(r["recall"]),
                      "precision": float(r["precision"])} for _, r in matched.iterrows()],
            "source": "results/matched_recall_comparison.csv",
        },
        "feature_group_ablation": {
            "full_model_val_pr_auc": float(full["val_pr_auc"]),
            "rows": [{"group": r["group_removed"], "n_features_removed": int(r["n_features_removed"]),
                      "val_pr_auc": float(r["val_pr_auc"]), "pr_auc_drop": float(r["pr_auc_drop"])}
                     for _, r in group_ablation[group_ablation["n_features_removed"] > 0].iterrows()],
            "source": "results/xgboost_v3_feature_ablation.csv",
        },
        "weight_ablation": {
            "full_val_pr_auc": float((weight_ablation["pr_auc_with_factor_removed"]
                                      + weight_ablation["pr_auc_drop"]).iloc[0]),
            "rows": [{"factor": r["factor_removed"], "label": FACTOR_LABELS[r["factor_removed"]],
                      "weight_v1": float(r["original_weight"]),
                      "val_pr_auc": float(r["pr_auc_with_factor_removed"]),
                      "pr_auc_drop": float(r["pr_auc_drop"])} for _, r in weight_ablation.iterrows()],
            "source": "results/scoring_algorithm_ablation.csv",
        },
        "models": {"rows": models, "source": "results/baseline_comparison.csv"},
    }


@app.get("/api/explanations")
def explanations() -> dict[str, Any]:
    """Global SHAP importance, figure links and the three limitations, each
    limitation with its supporting numbers and the file they came from."""
    mean_abs, direction, ages, group_ablation, cvss_counts, no_cvss = _read_results(
        "shap_mean_abs.csv", "shap_internet_exposure_direction.csv", "age_decile_analysis.csv",
        "xgboost_v3_feature_ablation.csv", "cvss_version_kev_counts.csv",
        "v3_comparison_no_cvss_version.csv")

    age_all = ages[(ages["subset"] == "train_all") & (ages["decile"] == "all")].iloc[0]
    age_deciles = ages[(ages["subset"] == "train_all") & (ages["decile"] != "all")]
    age_ablation = group_ablation[group_ablation["group_removed"] == "Vulnerability age"].iloc[0]
    exposure = direction.set_index("value")
    train_counts = cvss_counts[cvss_counts["split"] == "train"].set_index("cvss_version")
    test_pr = no_cvss[no_cvss["split"] == "test"].set_index("model")["pr_auc"]

    return {
        "global_importance": {
            "rows": [{"feature": r["feature"], "label": FEATURE_LABELS.get(r["feature"], r["feature"]),
                      "mean_abs_shap": float(r["mean_abs_shap"])} for _, r in mean_abs.iterrows()],
            "sample_rows": int(mean_abs["sample_rows"].iloc[0]),
            "source": "results/shap_mean_abs.csv",
        },
        "figures": {
            "beeswarm": {"url": "/api/figures/fig5_4_shap_summary_beeswarm.png",
                         "source": "results/figures_final/untitled/fig5_4_shap_summary_beeswarm.png"},
            "internet_exposure_dependence": {"url": "/api/figures/09_dependence_internet_exposure.png",
                                             "source": "results/figures_final/09_dependence_internet_exposure.png"},
        },
        "limitations": [
            {
                "key": "age",
                "title": "Vulnerability age is measured to the end of each split",
                "numbers": {
                    "reference_dates": {k: str(v.date()) for k, v in SPLIT_REFERENCE_DATE.items()},
                    "train_pearson_r": float(age_all["pearson_r"]),
                    "train_decile_kev_rate_min_pct": float(age_deciles["kev_rate_pct"].min()),
                    "train_decile_kev_rate_max_pct": float(age_deciles["kev_rate_pct"].max()),
                    "val_pr_auc_without_age": float(age_ablation["val_pr_auc"]),
                    "val_pr_auc_drop": float(age_ablation["pr_auc_drop"]),
                    "mean_abs_shap_rank": int(mean_abs.set_index("feature").loc["vulnerability_age_days", "rank"]),
                },
                "sources": ["src/feature_engineering.py (SPLIT_REFERENCE_DATE)", "results/age_decile_analysis.csv",
                            "results/xgboost_v3_feature_ablation.csv", "results/shap_mean_abs.csv"],
            },
            {
                "key": "internet_exposure",
                "title": "Internet exposure has an inverted direction",
                "numbers": {
                    "mean_shap_internal_only": float(exposure.loc["Internal-only", "mean_shap"]),
                    "mean_shap_internet_facing": float(exposure.loc["Internet-facing", "mean_shap"]),
                    "sample_rows": int(exposure["sample_rows"].iloc[0]),
                },
                "sources": ["results/shap_internet_exposure_direction.csv",
                            "results/figures_final/09_dependence_internet_exposure.png"],
            },
            {
                "key": "cvss_version",
                "title": "CVSS version records NVD re-analysis",
                "numbers": {
                    "train_v30_rows": int(train_counts.loc["3.0", "n_rows"]),
                    "train_v30_kev_positive": int(train_counts.loc["3.0", "kev_positive"]),
                    "train_v31_rows": int(train_counts.loc["3.1", "n_rows"]),
                    "train_v31_kev_positive": int(train_counts.loc["3.1", "kev_positive"]),
                    "test_pr_auc_with": float(test_pr["XGBoost v3 (tuned + grouped-CWE)"]),
                    "test_pr_auc_without": float(test_pr["XGBoost v3 without cvss_version"]),
                },
                "sources": ["results/cvss_version_kev_counts.csv", "results/v3_comparison_no_cvss_version.csv"],
            },
        ],
    }


FIGURES_DIR = RESULTS_DIR / "figures_final"
# Allowlist: served name -> file under results/figures_final/. The beeswarm is
# the untitled dissertation Figure 5.4 (x-axis "SHAP value (log-odds)").
SERVED_FIGURES = {
    "fig5_4_shap_summary_beeswarm.png": "untitled/fig5_4_shap_summary_beeswarm.png",
    "09_dependence_internet_exposure.png": "09_dependence_internet_exposure.png",
}


@app.get("/api/figures/{name}")
def figure(name: str) -> FileResponse:
    path = FIGURES_DIR / SERVED_FIGURES[name] if name in SERVED_FIGURES else None
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail=f"Figure not available: {name}")
    return FileResponse(path, media_type="image/png")


# --- Scoring weights playground ---------------------------------------------------

@lru_cache(maxsize=1)
def get_test_split() -> pd.DataFrame:
    df = get_data()
    return df[df["split"] == "test"]


def score_test_split(weights: dict[str, float]) -> tuple[pd.Series, dict[str, float]]:
    """Scoring algorithm on the test split with the given weights, evaluated
    exactly as evaluate_scoring_algorithm.py evaluates it."""
    test = get_test_split()
    score = compute_risk_score(test, weights=weights)
    metrics = evaluate_score(test, score, "test")
    return score, {"pr_auc": float(metrics["pr_auc"]), "roc_auc": float(metrics["roc_auc"])}


@lru_cache(maxsize=1)
def default_playground() -> tuple[pd.Series, dict[str, float], pd.Series]:
    score, metrics = score_test_split(dict(WEIGHTS_V2))
    rank = score.rank(ascending=False, method="first").astype(int)
    return score, metrics, rank


class PlaygroundRequest(BaseModel):
    weights: dict[str, float]


@app.get("/api/playground/defaults")
def playground_defaults() -> dict[str, Any]:
    return {"weights": dict(WEIGHTS_V2), "source": "src/scoring_algorithm.py WEIGHTS_V2"}


@app.post("/api/playground")
def playground(body: PlaygroundRequest) -> dict[str, Any]:
    """Re-score the test split with the scoring algorithm under the given six
    weights. Exploratory only: not part of the reported evaluation."""
    weights = body.weights
    if set(weights) != set(WEIGHTS_V2):
        raise HTTPException(status_code=422, detail=f"Weights must be exactly: {sorted(WEIGHTS_V2)}")
    if any(not 0.0 <= w <= 1.0 for w in weights.values()) or sum(weights.values()) <= 0:
        raise HTTPException(status_code=422, detail="Each weight must be between 0 and 1, and at least one above 0")

    default_score, default_metrics, default_rank = default_playground()
    is_default = all(weights[k] == WEIGHTS_V2[k] for k in WEIGHTS_V2)
    score, metrics = (default_score, default_metrics) if is_default else score_test_split(weights)

    test = get_test_split()
    rank = score.rank(ascending=False, method="first").astype(int)
    top = score.nlargest(TOP_PLAYGROUND, keep="first").index
    rows = [{
        "rank": int(rank[i]), "default_rank": int(default_rank[i]), "cve_id": i,
        "risk_score": round(float(score[i]), 1), "default_risk_score": round(float(default_score[i]), 1),
        "severity_band": severity_band(test.loc[[i], "cvss_base_score"]).iloc[0],
        "epss_score": _clean(test.loc[i, "epss_score"]), "kev_label": int(test.loc[i, "kev_label"]),
    } for i in top]
    return {
        "exploratory": True,
        "weights": weights, "default_weights": dict(WEIGHTS_V2),
        "test_pr_auc": metrics["pr_auc"], "test_roc_auc": metrics["roc_auc"],
        "default_test_pr_auc": default_metrics["pr_auc"], "default_test_roc_auc": default_metrics["roc_auc"],
        "change_pr_auc": metrics["pr_auc"] - default_metrics["pr_auc"],
        "change_roc_auc": metrics["roc_auc"] - default_metrics["roc_auc"],
        "kev_in_top": int(test.loc[top, "kev_label"].sum()),
        "default_kev_in_top": int(test.loc[default_score.nlargest(TOP_PLAYGROUND, keep="first").index,
                                           "kev_label"].sum()),
        "top": rows, "n_rows": int(len(test)),
        "source": "src/scoring_algorithm.py compute_risk_score on the test split; metrics as "
                  "src/evaluate_scoring_algorithm.py evaluate_score",
    }


# --- Batch scoring ------------------------------------------------------------------

class BatchRequest(BaseModel):
    text: str


def parse_cve_ids(text: str) -> list[str]:
    """CVE IDs found anywhere in pasted text or CSV content, upper-cased,
    first occurrence kept, in input order."""
    seen: dict[str, None] = {}
    for m in CVE_ID_PATTERN.findall(text):
        seen.setdefault(m.upper(), None)
    return list(seen)


def score_batch(text: str) -> dict[str, Any]:
    ids = parse_cve_ids(text)
    if not ids:
        raise HTTPException(status_code=422, detail="No CVE IDs found (expected the form CVE-2021-44228)")
    if len(ids) > BATCH_LIMIT:
        raise HTTPException(status_code=422, detail=f"{len(ids)} CVE IDs found; the limit is {BATCH_LIMIT}")

    df = get_data()
    known = [c for c in ids if c in df.index]
    unknown = [c for c in ids if c not in df.index]
    items = []
    if known:
        rows = df.loc[known]
        X = rows[MODEL_FEATURES_V3]
        probas = get_model().predict_proba(X)[:, 1]
        shap_rows = get_explainer()(X).values
        risk = compute_risk_score(rows, weights=WEIGHTS_V2)
        for i, cve_id in enumerate(known):
            score = build_score(rows.iloc[[i]], X.iloc[[i]], float(probas[i]), shap_rows[i], {})
            items.append({
                "cve_id": cve_id, "split": score["split"],
                "predicted_probability": score["predicted_probability"],
                "risk_score_v2": None if pd.isna(risk.iloc[i]) else round(float(risk.iloc[i]), 1),
                "cvss_base_score": score["cvss_base_score"], "severity_band": score["severity_band"],
                "kev_label": score["kev_label"],
                "top_drivers": [{"feature": d["feature"], "label": d["label"], "feature_value": d["feature_value"],
                                 "shap_value": d["shap_value"]} for d in score["shap_explanation"][:3]],
                "narrative": template_narrative(build_payload(score)),
            })
    items.sort(key=lambda r: r["predicted_probability"], reverse=True)
    for rank, item in enumerate(items, start=1):
        item["rank"] = rank
    return {"n_requested": len(ids), "items": items, "unknown": unknown, "limit": BATCH_LIMIT,
            "narrative_source": "template"}


@app.post("/api/batch")
def batch(body: BatchRequest) -> dict[str, Any]:
    """Score up to 500 CVE IDs found in pasted text or CSV content. Template
    narratives only: batch mode never calls the LLM."""
    return score_batch(body.text)


@app.post("/api/batch/csv")
def batch_csv(body: BatchRequest) -> Response:
    result = score_batch(body.text)
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["rank", "cve_id", "split", "p_kev", "risk_score_v2", "cvss_base_score", "severity_band",
                     "kev_label", "driver_1", "driver_1_shap", "driver_2", "driver_2_shap", "driver_3",
                     "driver_3_shap", "template_narrative"])
    for r in result["items"]:
        drivers = []
        for d in r["top_drivers"]:
            drivers += [f"{d['label']} = {d['feature_value']}", f"{d['shap_value']:+.4f}"]
        writer.writerow([r["rank"], r["cve_id"], r["split"], f"{r['predicted_probability']:.4f}",
                         "" if r["risk_score_v2"] is None else r["risk_score_v2"],
                         "" if r["cvss_base_score"] is None else r["cvss_base_score"], r["severity_band"],
                         r["kev_label"], *drivers, r["narrative"]])
    for cve_id in result["unknown"]:
        writer.writerow(["", cve_id, "not in dataset"] + [""] * 12)
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="batch_scores.csv"'})


# Serves the built React app (prototype/frontend, `npm run build`) when the
# Docker image bakes it in at ./static, next to this app package. Registered
# last so it never shadows the /api/* routes above - Starlette matches
# routes in registration order, and this mount is a catch-all on "/".
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
else:
    @app.get("/")
    def root() -> dict[str, str]:
        return {
            "message": "Vulnerability Prioritisation Prototype API (frontend not built - run `npm run build` in prototype/frontend and restart, or use the Docker image)",
            "docs": "/docs",
        }
