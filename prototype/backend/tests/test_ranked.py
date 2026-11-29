"""GET /api/ranked: test-split CVEs ranked by risk, with filters and sorting."""


def test_default_is_top_test_cves_by_model_probability(client):
    body = client.get("/api/ranked", params={"limit": 20}).json()
    items = body["items"]

    assert len(items) == 20
    assert body["total_matching"] == 88119
    probs = [i["predicted_probability"] for i in items]
    assert probs == sorted(probs, reverse=True)
    assert [i["rank"] for i in items] == list(range(1, 21))
    assert [i["overall_rank"] for i in items] == list(range(1, 21))
    assert {i["published_year"] for i in items} <= {2024, 2025}


def test_sort_by_scoring_algorithm_v2_ascending(client):
    items = client.get("/api/ranked", params={"sort_by": "risk_score_v2", "order": "asc", "limit": 50}).json()["items"]
    scores = [i["risk_score_v2"] for i in items]
    assert scores == sorted(scores)


def test_filter_by_severity_band_and_year(client):
    body = client.get("/api/ranked", params={"severity": "Critical", "year": 2024, "limit": 100}).json()

    assert body["total_matching"] > 0
    assert all(i["severity_band"] == "Critical" and i["published_year"] == 2024 for i in body["items"])
    assert all(i["cvss_base_score"] >= 9.0 for i in body["items"])


def test_band_counts_match_dissertation_severity_table(client):
    totals = {band: client.get("/api/ranked", params={"severity": band, "limit": 1}).json()["total_matching"]
              for band in ("Low", "Medium", "High", "Critical", "Unscored")}
    assert totals == {"Low": 1933, "Medium": 41499, "High": 30172, "Critical": 10977, "Unscored": 3538}


def test_invalid_parameters_are_rejected(client):
    assert client.get("/api/ranked", params={"severity": "Severe"}).status_code == 422
    assert client.get("/api/ranked", params={"sort_by": "cvss"}).status_code == 422
    assert client.get("/api/ranked", params={"limit": 0}).status_code == 422


def test_rank_restarts_within_the_filter_and_overall_rank_is_kept(client):
    items = client.get("/api/ranked", params={"severity": "Medium", "limit": 15}).json()["items"]
    assert [i["rank"] for i in items] == list(range(1, 16))
    overall = [i["overall_rank"] for i in items]
    assert overall == sorted(overall) and overall[0] > 1


def test_default_limit_is_fifteen_rows(client):
    assert len(client.get("/api/ranked").json()["items"]) == 15


def test_offset_pages_through_the_same_ordering(client):
    first = client.get("/api/ranked", params={"severity": "Critical", "limit": 30}).json()["items"]
    second_page = client.get("/api/ranked", params={"severity": "Critical", "limit": 15, "offset": 15}).json()
    assert second_page["offset"] == 15
    assert [i["cve_id"] for i in second_page["items"]] == [i["cve_id"] for i in first[15:30]]
    assert [i["rank"] for i in second_page["items"]] == list(range(16, 31))


def test_overview_reads_figures_from_the_results_files(client):
    import pandas as pd
    from prototype.backend.app.main import RESULTS_DIR

    body = client.get("/api/overview").json()
    splits = pd.read_csv(RESULTS_DIR / "split_summary.csv").set_index("split")
    test = pd.read_csv(RESULTS_DIR / "baseline_comparison.csv").query("split == 'test'").set_index("model")

    assert body["test_split"]["n_cves"] == splits.loc["test", "n_rows"] == 88119
    assert body["test_split"]["kev_positive"] == splits.loc["test", "kev_positive"] == 354
    assert {m["key"]: m["pr_auc"] for m in body["test_pr_auc"]["models"]} == {
        k: test.loc[k, "pr_auc"] for k in ("EPSS-only", "Logistic Regression", "XGBoost multi-factor (v3 grouped-CWE)",
                                           "Multi-factor scoring algorithm (v2 evidence-informed)", "CVSS-only")}
    threshold = pd.read_csv(RESULTS_DIR / "threshold_analysis.csv").set_index("split").loc["validation", "threshold"]
    assert body["triage_threshold"]["value"] == threshold


def test_score_includes_summary_fields_unaffected_by_overrides(client):
    base = client.get("/api/cve/CVE-2021-44228/score").json()
    what_if = client.get("/api/cve/CVE-2021-44228/score", params={"internet_exposure": "Internal-only"}).json()
    assert (base["cvss_base_score"], base["severity_band"], base["epss_score"]) == (10.0, "Critical", 0.93275)
    assert {k: what_if[k] for k in ("cvss_base_score", "severity_band", "epss_score")} == \
        {k: base[k] for k in ("cvss_base_score", "severity_band", "epss_score")}
