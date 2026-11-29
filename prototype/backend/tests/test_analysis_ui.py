"""Browser tests of the Evaluation, Explanations, weights playground and
batch pages, against the running prototype (Docker image on port 8000, or
PROTOTYPE_URL). Skipped when the app is not running."""

import os
import urllib.request

import pytest

playwright_sync = pytest.importorskip("playwright.sync_api")

BASE_URL = os.environ.get("PROTOTYPE_URL", "http://127.0.0.1:8000")
DEMO_CVES = ["CVE-2021-44228", "CVE-2021-34527", "CVE-2017-0144", "CVE-2019-0708", "CVE-2020-1472", "CVE-2024-4577"]


def _server_up() -> bool:
    try:
        urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=3)
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _server_up(), reason=f"prototype not running at {BASE_URL}")


@pytest.fixture(scope="module")
def page():
    with playwright_sync.sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1600, "height": 1000}, accept_downloads=True)
        yield pg
        browser.close()


def test_evaluation_page_shows_curves_operating_point_and_tables(page):
    page.goto(f"{BASE_URL}/#/overview")
    page.get_by_role("button", name="Evaluation", exact=True).click()
    page.wait_for_selector("[data-testid=model-table] tbody tr")

    assert page.locator("svg.curve-chart").count() == 2
    assert page.locator("svg.curve-chart").first.locator("path").count() == 5
    assert "0.0246" in page.get_by_test_id("operating-point").text_content()
    matched = page.get_by_test_id("matched-recall").inner_text()
    assert "28.2%" in matched and "11.2%" in matched
    assert page.locator("[data-testid=model-table] tbody tr").count() == 12
    assert page.locator("[data-testid=group-ablation] .drop-row").count() == 5
    assert page.locator("[data-testid=weight-ablation] .drop-row").count() == 6


def test_explanations_page_shows_importance_figures_and_limitations(page):
    page.goto(f"{BASE_URL}/#/explanations")
    page.wait_for_selector("[data-testid=limitation-cvss_version]")

    assert page.locator("[data-testid=importance] .bar-row").count() == 19
    page.wait_for_function("[...document.querySelectorAll('.figure img')].every(i => i.complete && i.naturalWidth > 0)")
    assert page.locator(".figure img").count() == 2
    assert page.locator(".figure img").first.get_attribute("src") == "/api/figures/fig5_4_shap_summary_beeswarm.png"
    cvss = page.get_by_test_id("limitation-cvss_version").inner_text()
    assert "1 KEV-positive of 41,208" in cvss and "0.2068 to 0.2039" in cvss
    assert "inverted" in page.get_by_test_id("limitation-internet_exposure").inner_text()
    assert "2022-12-31" in page.get_by_test_id("limitation-age").inner_text()


def test_playground_reproduces_v2_and_rescores_on_slider_change(page):
    page.goto(f"{BASE_URL}/#/playground")
    page.wait_for_selector("[data-testid=playground-top] tbody tr")

    assert page.get_by_test_id("exploratory-label").inner_text() == \
        "Exploratory: values here are not part of the dissertation’s reported evaluation."
    assert page.get_by_test_id("pg-pr-auc").inner_text() == "0.0741"
    assert page.locator("[data-testid=playground-top] tbody tr").count() == 20

    with page.expect_response(lambda r: r.url.endswith("/api/playground")):
        page.locator("#w-epss_score").fill("0")
    page.wait_for_function("document.querySelector('[data-testid=pg-pr-auc]').textContent !== '0.0741'")
    with page.expect_response(lambda r: r.url.endswith("/api/playground")):
        page.get_by_role("button", name="Reset to v2 weights").click()
    page.wait_for_function("document.querySelector('[data-testid=pg-pr-auc]').textContent === '0.0741'")


def test_batch_scores_demo_cves_lists_unknown_and_downloads_csv(page):
    page.goto(f"{BASE_URL}/#/batch")
    page.fill("#batch-input", "\n".join(DEMO_CVES + ["CVE-1999-0001"]))
    page.get_by_role("button", name="Score", exact=True).click()
    page.wait_for_selector("[data-testid=batch-table] tbody tr")

    rows = page.locator("[data-testid=batch-table] tbody tr")
    assert rows.count() == 6
    assert rows.first.locator("td").nth(1).inner_text() == "CVE-2024-4577"
    assert "CVE-1999-0001" in page.get_by_test_id("batch-unknown").inner_text()
    with page.expect_download() as download:
        page.get_by_role("button", name="Download CSV").click()
    assert download.value.suggested_filename == "batch_scores.csv"
