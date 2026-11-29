"""Evaluation, Explanations, weights playground and batch endpoints."""

import csv
import io
from pathlib import Path

import numpy as np
import pandas as pd

from prototype.backend.app import narrative
from prototype.backend.app.main import WEIGHTS_V2

RESULTS = Path(__file__).resolve().parents[3] / "results"
DEMO_CVES = ["CVE-2021-44228", "CVE-2021-34527", "CVE-2017-0144", "CVE-2019-0708", "CVE-2020-1472", "CVE-2024-4577"]


def baseline(split="test"):
    return pd.read_csv(RESULTS / "baseline_comparison.csv").query("split == @split").set_index("model")


# --- Evaluation ---------------------------------------------------------------------

def test_curve_areas_match_the_reported_aucs_to_four_decimals(client):
    body = client.get("/api/evaluation").json()
    test = baseline()
    labels = [m["label"] for m in body["curves"]["models"]]
    assert labels == ["EPSS-only", "Logistic Regression", "XGBoost v3", "Scoring algorithm v2", "CVSS-only"]
    for m in body["curves"]["models"]:
        fpr, tpr = np.array(m["roc"]["fpr"]), np.array(m["roc"]["tpr"])
        recall, precision = np.array(m["pr"]["recall"]), np.array(m["pr"]["precision"])
        roc_area = np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2)
        pr_area = -np.sum(np.diff(recall) * precision[:-1])
        assert round(roc_area, 4) == round(test.loc[m["key"], "roc_auc"], 4), m["label"]
        assert round(pr_area, 4) == round(test.loc[m["key"], "pr_auc"], 4), m["label"]


def test_operating_point_and_matched_recall_come_from_the_results_files(client):
    body = client.get("/api/evaluation").json()
    op = body["operating_point"]
    assert f"{op['threshold']:.4f}" == "0.0246"
    row = pd.read_csv(RESULTS / "threshold_analysis.csv").set_index("split").loc["test"]
    assert (op["precision"], op["recall"], op["f2"]) == (row["precision"], row["recall"], row["f2"])

    matched = {r["model"].split()[0]: r for r in body["matched_recall"]["rows"]}
    assert f"{matched['EPSS-only']['precision']:.1%}" == "28.2%"
    assert f"{matched['XGBoost']['precision']:.1%}" == "11.2%"
    assert round(matched["EPSS-only"]["recall"], 4) == round(matched["XGBoost"]["recall"], 4)


def test_model_table_has_all_twelve_models_and_both_ablations(client):
    body = client.get("/api/evaluation").json()
    rows = body["models"]["rows"]
    assert len(rows) == 12
    test, val = baseline("test"), baseline("validation")
    for r in rows:
        assert r["test_pr_auc"] == test.loc[r["model"], "pr_auc"]
        assert r["validation_roc_auc"] == val.loc[r["model"], "roc_auc"]
    assert len(body["feature_group_ablation"]["rows"]) == 5
    assert {r["factor"] for r in body["weight_ablation"]["rows"]} == set(WEIGHTS_V2)


# --- Explanations -------------------------------------------------------------------

def test_explanations_cite_the_numbers_in_the_results_files(client):
    body = client.get("/api/explanations").json()
    assert len(body["global_importance"]["rows"]) == 19
    assert body["global_importance"]["rows"][0]["feature"] == "cvss_version"

    lim = {item["key"]: item["numbers"] for item in body["limitations"]}
    assert set(lim) == {"age", "internet_exposure", "cvss_version"}
    assert (lim["cvss_version"]["train_v30_kev_positive"], lim["cvss_version"]["train_v30_rows"]) == (1, 41208)
    assert f"{lim['cvss_version']['test_pr_auc_with']:.4f}" == "0.2068"
    assert f"{lim['cvss_version']['test_pr_auc_without']:.4f}" == "0.2039"
    assert lim["internet_exposure"]["mean_shap_internal_only"] > 0 > lim["internet_exposure"]["mean_shap_internet_facing"]
    assert lim["age"]["reference_dates"] == {"train": "2022-12-31", "validation": "2023-12-31", "test": "2025-12-31"}


def test_only_the_listed_figures_are_served(client):
    assert client.get("/api/figures/fig5_4_shap_summary_beeswarm.png").headers["content-type"] == "image/png"
    assert client.get("/api/figures/01_shap_summary_beeswarm.png").status_code == 404
    assert client.get("/api/figures/09_dependence_internet_exposure.png").status_code == 200
    assert client.get("/api/figures/02_waterfall_named_CVE-2017-0144.png").status_code == 404
    assert client.get("/api/figures/..%2Fbaseline_comparison.csv").status_code == 404


# --- Weights playground --------------------------------------------------------------

def test_default_weights_reproduce_scoring_v2_test_pr_auc(client):
    body = client.post("/api/playground", json={"weights": WEIGHTS_V2}).json()
    reported = baseline().loc["Multi-factor scoring algorithm (v2 evidence-informed)"]
    assert f"{body['test_pr_auc']:.4f}" == "0.0741"
    # results/baseline_comparison.csv stores 16 significant digits, so equal to that precision.
    assert abs(body["test_pr_auc"] - reported["pr_auc"]) < 1e-15
    assert abs(body["test_roc_auc"] - reported["roc_auc"]) < 1e-15
    assert body["change_pr_auc"] == 0 and len(body["top"]) == 20
    assert all(r["rank"] == r["default_rank"] for r in body["top"])


def test_changed_weights_rescore_the_test_split(client):
    weights = dict(WEIGHTS_V2, epss_score=0.0)
    body = client.post("/api/playground", json={"weights": weights}).json()
    assert body["test_pr_auc"] < body["default_test_pr_auc"]
    assert body["change_pr_auc"] == body["test_pr_auc"] - body["default_test_pr_auc"]
    assert [r["rank"] for r in body["top"]] == list(range(1, 21))


def test_invalid_weights_are_rejected(client):
    assert client.post("/api/playground", json={"weights": {"epss_score": 1.0}}).status_code == 422
    assert client.post("/api/playground", json={"weights": dict(WEIGHTS_V2, epss_score=1.5)}).status_code == 422
    assert client.post("/api/playground", json={"weights": {k: 0.0 for k in WEIGHTS_V2}}).status_code == 422


# --- Batch ----------------------------------------------------------------------------

def test_batch_ranks_known_ids_and_lists_unknown_ones(client, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-real-key")
    monkeypatch.setattr(narrative.anthropic, "Anthropic", lambda **kw: (_ for _ in ()).throw(AssertionError("LLM called")))
    text = "cve_id\n" + "\n".join(DEMO_CVES) + "\ncve-2021-44228\nCVE-1999-0001\nnot-an-id"
    body = client.post("/api/batch", json={"text": text}).json()

    assert body["n_requested"] == 7 and body["unknown"] == ["CVE-1999-0001"]
    items = body["items"]
    assert sorted(i["cve_id"] for i in items) == sorted(DEMO_CVES)
    probs = [i["predicted_probability"] for i in items]
    assert probs == sorted(probs, reverse=True) and [i["rank"] for i in items] == list(range(1, 7))
    log4shell = next(i for i in items if i["cve_id"] == "CVE-2021-44228")
    single = client.get("/api/cve/CVE-2021-44228/score").json()
    assert log4shell["predicted_probability"] == single["predicted_probability"] == 0.3539
    assert [d["shap_value"] for d in log4shell["top_drivers"]] == [d["shap_value"] for d in single["shap_explanation"][:3]]
    assert log4shell["narrative"].startswith("The model estimates a probability of 0.354")
    assert body["narrative_source"] == "template"


def test_batch_is_capped_at_500_ids(client):
    ids = " ".join(f"CVE-2024-{i:05d}" for i in range(501))
    response = client.post("/api/batch", json={"text": ids})
    assert response.status_code == 422 and "500" in response.json()["detail"]
    assert client.post("/api/batch", json={"text": "nothing here"}).status_code == 422


def test_batch_csv_download(client):
    response = client.post("/api/batch/csv", json={"text": "CVE-2021-44228, CVE-1999-0001"})
    assert response.headers["content-type"].startswith("text/csv")
    rows = list(csv.DictReader(io.StringIO(response.text)))
    assert [r["cve_id"] for r in rows] == ["CVE-2021-44228", "CVE-1999-0001"]
    assert rows[0]["p_kev"] == "0.3539" and rows[0]["driver_1"].startswith("EPSS score")
    assert rows[1]["split"] == "not in dataset"
