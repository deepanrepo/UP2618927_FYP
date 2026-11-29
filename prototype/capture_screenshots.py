"""Capture fallback screenshots of the prototype for the presentation, in
case the live demo fails. Needs the Docker image running on port 8000 and
Playwright's Chromium (`python -m playwright install chromium`):

    docker run --rm -p 8000:8000 vuln-prioritisation-prototype
    python prototype/capture_screenshots.py
    python prototype/capture_screenshots.py --only explanations   (06 and 06b only)

Writes 1600x1000 PNGs to results/demo_screenshots/:
    01_single_cve_log4shell.png            CVE detail: summary, SHAP chart, narrative
    02_single_cve_log4shell_override.png   what-if comparison (criticality Low, exposure Internal-only)
    03_ranked_list_critical.png            ranked list, Critical band, sorted by P(KEV), 15 rows
    04_overview.png                        overview: headline facts, PR-AUC chart, notes
    05_evaluation.png                      evaluation: PR and ROC curves, operating point, matched recall
    06_explanations.png                    explanations: mean |SHAP|, beeswarm, limitations
    06b_explanations_limitations.png       explanations: scrolled to the limitations panel
    07_playground_default_weights.png      weights playground at the v2 weights
    08_batch_demo_cves.png                 batch results for the six demo CVEs

Prints P(KEV), the narrative source and the Critical count, so a silent
template fallback or a changed number is visible.
"""

import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

BASE_URL = "http://127.0.0.1:8000"
OUT_DIR = Path(__file__).resolve().parents[1] / "results" / "demo_screenshots"
VIEWPORT = {"width": 1600, "height": 1000}
CVE = "CVE-2021-44228"
OVERRIDES = {"system_criticality": "Low", "internet_exposure": "Internal-only"}
DEMO_CVES = ["CVE-2021-44228", "CVE-2021-34527", "CVE-2017-0144", "CVE-2019-0708", "CVE-2020-1472", "CVE-2024-4577"]


def narrative_source(page, scope):
    page.wait_for_selector(f"{scope} .narrative-text", timeout=30_000)
    badge = page.locator(f"{scope} .narrative-header .badge").inner_text()
    footer = page.locator(f"{scope} .narrative-footer").inner_text()
    return f"narrative: {badge} | {footer}"


def scroll_below_header(page, selector):
    # Align the element's top just below the sticky header bar.
    page.evaluate(
        """sel => {
            const el = document.querySelector(sel);
            const header = document.querySelector('.topbar').offsetHeight;
            window.scrollTo(0, el.getBoundingClientRect().top + window.scrollY - header - 16);
        }""",
        selector,
    )


def capture_explanations(page):
    """06 (top of the page) and 06b (limitations panel fully in view)."""
    page.get_by_role("button", name="Explanations", exact=True).click()
    page.wait_for_selector("[data-testid=limitation-cvss_version]")
    page.wait_for_function("[...document.querySelectorAll('.figure img')].every(i => i.complete && i.naturalWidth > 0)")
    page.evaluate("window.scrollTo(0, 0)")
    page.screenshot(path=str(OUT_DIR / "06_explanations.png"))
    print(f"06 captured, beeswarm: {page.locator('.figure img').first.get_attribute('src')}")

    scroll_below_header(page, "#limitations")
    box = page.locator("#limitations").bounding_box()
    assert box["y"] >= 0 and box["y"] + box["height"] <= VIEWPORT["height"], f"limitations panel not fully visible: {box}"
    page.screenshot(path=str(OUT_DIR / "06b_explanations_limitations.png"))
    print(f"06b captured, limitations panel at y={box['y']:.0f} to {box['y'] + box['height']:.0f}")


def main():
    # --only explanations re-captures 06 and 06b and nothing else.
    only = sys.argv[2] if len(sys.argv) > 2 and sys.argv[1] == "--only" else None
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport=VIEWPORT)

        if only == "explanations":
            page.goto(f"{BASE_URL}/#/overview")
            capture_explanations(page)
            browser.close()
            return

        page.goto(f"{BASE_URL}/#/cve")
        page.fill("#cve-input", CVE)
        page.get_by_role("button", name="Score", exact=True).click()
        source = narrative_source(page, ".narrative-card")
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(OUT_DIR / "01_single_cve_log4shell.png"))
        print(f"01 P(KEV) = {page.get_by_test_id('pkev').inner_text()} | {source}")

        for field, value in OVERRIDES.items():
            page.select_option(f"#{field}", value)
        page.get_by_role("button", name="Run what-if", exact=True).click()
        source = narrative_source(page, "#what-if")
        scroll_below_header(page, "#what-if")
        page.screenshot(path=str(OUT_DIR / "02_single_cve_log4shell_override.png"))
        print(f"02 P(KEV) = {page.get_by_test_id('pkev-original').inner_text()} -> "
              f"{page.get_by_test_id('pkev-whatif').inner_text()} | {source}")

        page.get_by_role("button", name="Ranked list", exact=True).click()
        page.wait_for_selector("table.ranked tbody tr")
        # Wait for the filtered response itself, then for the table to finish
        # rendering it. Checking the rows alone is not enough: the unfiltered
        # top rows are all Critical too, so they pass a row check while the
        # filtered request is still in flight.
        with page.expect_response(lambda r: "/api/ranked" in r.url and "severity=Critical" in r.url) as resp:
            page.select_option("#severity", "Critical")
        expected = f"{resp.value.json()['total_matching']:,} matching"
        page.wait_for_selector("table.ranked tbody:not(.loading) tr")
        page.wait_for_function(
            "text => document.querySelector('.match-count')?.textContent === text", arg=expected,
        )
        page.screenshot(path=str(OUT_DIR / "03_ranked_list_critical.png"))
        print(f"03 captured with '{expected}'")

        page.get_by_role("button", name="Overview", exact=True).click()
        page.wait_for_selector(".bar-chart")
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(OUT_DIR / "04_overview.png"))
        facts = dict(zip(page.locator(".fact-label").all_inner_texts(), page.locator(".fact-value").all_inner_texts()))
        print(f"04 facts: {facts}")

        page.get_by_role("button", name="Evaluation", exact=True).click()
        page.wait_for_selector("[data-testid=model-table] tbody tr")
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(OUT_DIR / "05_evaluation.png"))
        print(f"05 matched recall: {page.get_by_test_id('matched-recall').inner_text()!r}")

        capture_explanations(page)

        page.get_by_role("button", name="Weights playground", exact=True).click()
        page.wait_for_selector("[data-testid=playground-top] tbody tr")
        page.wait_for_function("document.querySelector('[data-testid=pg-pr-auc]')?.textContent === '0.0741'")
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(OUT_DIR / "07_playground_default_weights.png"))
        print(f"07 PR-AUC = {page.get_by_test_id('pg-pr-auc').inner_text()}")

        page.get_by_role("button", name="Batch", exact=True).click()
        page.fill("#batch-input", "\n".join(DEMO_CVES))
        page.get_by_role("button", name="Score", exact=True).click()
        page.wait_for_selector("[data-testid=batch-table] tbody tr")
        page.evaluate("window.scrollTo(0, 0)")
        page.screenshot(path=str(OUT_DIR / "08_batch_demo_cves.png"))
        print(f"08 rows: {page.locator('[data-testid=batch-table] tbody tr').count()}")

        browser.close()
    print(f"saved 9 screenshots to {OUT_DIR}")


if __name__ == "__main__":
    sys.exit(main())
