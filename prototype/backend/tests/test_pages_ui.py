"""Browser tests for the three pages (Overview, CVE detail, Ranked list).

Runs headless Chromium (Playwright) against the built app, by default the
Docker image on port 8000 (override with PROTOTYPE_URL); skipped when
Playwright or the server is unavailable. Figures on the overview page are
checked against the results files they are read from.
"""

import os
import re
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")

BASE_URL = os.environ.get("PROTOTYPE_URL", "http://127.0.0.1:8000")
RESULTS = Path(__file__).resolve().parents[3] / "results"
LOG4SHELL = "CVE-2021-44228"


def _server_up() -> bool:
    try:
        urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=3)
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _server_up(), reason=f"prototype not running at {BASE_URL}")


NVD_NOTICE = "This product uses the NVD API but is not endorsed or certified by the NVD."


LLM_FOOTER = "Written by a large language model from the score and SHAP values above only."
VENDOR_OR_MODEL = re.compile(r"claude|anthropic|opus|sonnet|haiku|fable", re.IGNORECASE)


def assert_no_vendor_or_model_name(page):
    """No LLM vendor or model name may appear anywhere on screen."""
    assert not VENDOR_OR_MODEL.search(page.locator("body").inner_text())


def assert_footer_notices(page):
    footer = page.locator(".site-footer").inner_text()
    assert NVD_NOTICE in footer
    assert "EPSS scores from FIRST, https://www.first.org/epss" in footer
    assert "CISA" in footer and "CC0" in footer


@pytest.fixture(scope="module")
def page():
    with playwright_sync.sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1600, "height": 1000})
        yield pg
        browser.close()


def test_overview_shows_headline_facts_from_the_results_files(page):
    page.goto(f"{BASE_URL}/#/overview")
    page.wait_for_selector(".bar-chart")
    splits = pd.read_csv(RESULTS / "split_summary.csv").set_index("split")
    test = pd.read_csv(RESULTS / "baseline_comparison.csv").query("split == 'test'").set_index("model")

    facts = dict(zip(page.locator(".fact-label").all_inner_texts(), page.locator(".fact-value").all_inner_texts()))
    assert facts["Test-split CVEs"] == f"{splits.loc['test', 'n_rows']:,}"
    assert facts["KEV-positive in test"] == f"{splits.loc['test', 'kev_positive']:,}"
    for label, model in [("EPSS-only", "EPSS-only"), ("Logistic Regression", "Logistic Regression"),
                         ("XGBoost v3", "XGBoost multi-factor (v3 grouped-CWE)"),
                         ("Scoring algorithm v2", "Multi-factor scoring algorithm (v2 evidence-informed)"),
                         ("CVSS-only", "CVSS-only")]:
        assert facts[label] == f"{test.loc[model, 'pr_auc']:.3f}"
    assert page.locator(".bar-row").count() == 5
    assert "simulated" in page.locator(".notice").inner_text().lower()
    assert "written by a large language model" in page.locator("body").inner_text()
    assert_no_vendor_or_model_name(page)
    assert_footer_notices(page)


def test_cve_detail_shows_summary_shap_chart_and_narrative(page):
    page.goto(f"{BASE_URL}/#/overview")
    page.get_by_role("button", name="CVE detail", exact=True).click()
    page.fill("#cve-input", LOG4SHELL)
    page.get_by_role("button", name="Score", exact=True).click()
    page.wait_for_selector(".narrative-card .narrative-text", timeout=30_000)

    assert page.url.endswith(f"#/cve/{LOG4SHELL}")
    assert page.get_by_test_id("pkev").inner_text() == "0.354"
    summary = page.locator(".summary").inner_text()
    assert "In CISA KEV" in summary and "Critical" in summary and "Above triage threshold" in summary
    assert page.locator(".shap-row").count() == 10
    assert re.fullmatch(r"[+-]\d\.\d\d", page.locator(".shap-number").first.inner_text())
    badge = page.locator(".narrative-card .badge").inner_text()
    assert badge in {"LLM", "LLM (cached)", "Template"}
    footer = page.locator(".narrative-card .narrative-footer").inner_text()
    assert footer == (LLM_FOOTER if badge.startswith("LLM") else "Template narrative (offline)")
    assert_no_vendor_or_model_name(page)
    assert_footer_notices(page)


def test_what_if_compares_original_and_simulated_context(page):
    page.goto(f"{BASE_URL}/#/cve/{LOG4SHELL}")
    page.wait_for_selector(".narrative-card .narrative-text", timeout=30_000)
    page.select_option("#system_criticality", "Low")
    page.select_option("#internet_exposure", "Internal-only")
    page.get_by_role("button", name="Run what-if", exact=True).click()
    page.wait_for_selector("#what-if .narrative-text", timeout=30_000)

    assert page.get_by_test_id("pkev-original").inner_text() == "0.354"
    assert page.get_by_test_id("pkev-whatif").inner_text() == "0.361"
    assert page.locator(".compare-delta").inner_text() == "Change +0.007"
    assert page.locator(".compare-table tr.changed").count() == 2
    assert "simulated" in page.locator("#what-if .card-subtitle").inner_text().lower()
    assert_no_vendor_or_model_name(page)


def test_ranked_row_click_opens_cve_detail(page):
    page.goto(f"{BASE_URL}/#/overview")
    page.get_by_role("button", name="Ranked list", exact=True).click()
    page.wait_for_selector("table.ranked tbody tr")
    with page.expect_response(lambda r: "severity=Critical" in r.url):
        page.select_option("#severity", "Critical")
    page.wait_for_selector("table.ranked tbody:not(.loading) tr")
    assert page.locator(".match-count").inner_text() == "10,977 matching"
    assert page.locator("table.ranked tbody tr").count() == 15
    assert_footer_notices(page)

    with page.expect_response(lambda r: "offset=15" in r.url):
        page.get_by_role("button", name="Next", exact=True).click()
    page.wait_for_selector("table.ranked tbody:not(.loading) tr")
    assert page.locator("table.ranked tbody tr td").first.inner_text() == "16"

    first = page.locator("table.ranked tbody tr td.mono").first.inner_text()
    page.locator("table.ranked tbody tr").first.click()
    page.wait_for_selector(".summary")
    assert page.url.endswith(f"#/cve/{first}")
    assert page.locator(".summary-id").inner_text() == first
