"""Browser test for the ranked list: an outdated response must never
overwrite a newer filter's results.

Runs headless Chromium (Playwright) against the built app, by default the
Docker image on port 8000 (override with PROTOTYPE_URL):

    docker run --rm -p 8000:8000 vuln-prioritisation-prototype
    python -m pytest prototype/backend/tests/test_ranked_ui.py

Skipped when Playwright or the server is unavailable. Uses the async API so
the first request can be held back without blocking the second one.
"""

import asyncio
import os
import urllib.request

import pytest

playwright_async = pytest.importorskip("playwright.async_api")

BASE_URL = os.environ.get("PROTOTYPE_URL", "http://127.0.0.1:8000")
DELAY_S = 1.5


def _server_up() -> bool:
    try:
        urllib.request.urlopen(f"{BASE_URL}/api/health", timeout=3)
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(not _server_up(), reason=f"prototype not running at {BASE_URL}")


def _expected_count(severity: str) -> str:
    with urllib.request.urlopen(f"{BASE_URL}/api/ranked?severity={severity}&limit=1") as r:
        import json
        return f"{json.load(r)['total_matching']:,} matching"


async def _first_filter_delayed_then_second():
    async with playwright_async.async_playwright() as p:
        browser = await p.chromium.launch()
        page = await browser.new_page(viewport={"width": 1600, "height": 1000})
        delayed_done = asyncio.Event()

        async def hold_back_high(route):
            try:
                if "severity=High" in route.request.url:
                    await asyncio.sleep(DELAY_S)
                    response = await route.fetch()
                    await route.fulfill(response=response)
                else:
                    await route.continue_()
            except Exception:
                pass  # the browser may already have aborted the request
            finally:
                if "severity=High" in route.request.url:
                    delayed_done.set()

        await page.goto(BASE_URL)
        await page.get_by_role("button", name="Ranked list", exact=True).click()
        await page.wait_for_selector("table.ranked tbody tr")
        await page.route("**/api/ranked?**", hold_back_high)

        async with page.expect_response(lambda r: "severity=Critical" in r.url):
            await page.select_option("#severity", "High")       # response held back
            await page.select_option("#severity", "Critical")   # answered immediately
        await asyncio.wait_for(delayed_done.wait(), timeout=DELAY_S + 5)
        await page.wait_for_timeout(500)  # let any late render land

        state = {
            "select": await page.input_value("#severity"),
            "count": await page.locator(".match-count").inner_text(),
            "loading": await page.get_attribute("table.ranked tbody", "class"),
            "severities": await page.locator("table.ranked tbody tr td:nth-child(5)").all_inner_texts(),
        }
        await browser.close()
        return state


def test_outdated_response_does_not_overwrite_newer_filter():
    state = asyncio.run(_first_filter_delayed_then_second())

    assert state["select"] == "Critical"
    assert state["count"] == _expected_count("Critical")
    assert state["loading"] in (None, "")
    assert state["severities"] and set(state["severities"]) == {"Critical"}
