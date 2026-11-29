"""Fetch CVE records from the NVD CVE API v2.0 for a configurable year range.

Caches one JSON file per (year, chunk) window under data/raw/nvd/. Re-running
without --force skips windows that are already cached.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# NVD rejects ranges longer than 120 days in a single request.
MAX_WINDOW_DAYS = 120


def year_windows(start_year, end_year):
    """Split each year in [start_year, end_year] into <=120-day windows."""
    windows = []
    today = datetime.now(timezone.utc).replace(tzinfo=None)
    for year in range(start_year, end_year + 1):
        year_start = datetime(year, 1, 1)
        year_end = datetime(year, 12, 31, 23, 59, 59)
        if year_end > today:
            year_end = today
        if year_start > year_end:
            continue

        cursor = year_start
        while cursor <= year_end:
            window_end = min(cursor + timedelta(days=MAX_WINDOW_DAYS - 1), year_end)
            windows.append((year, cursor, window_end))
            cursor = window_end + timedelta(seconds=1)
    return windows


def _fmt(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S.000")


class RateLimiter:
    """Sliding-window limiter honoring NVD's requests-per-30s quota."""

    def __init__(self, max_requests, window_seconds):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.timestamps = []

    def wait(self):
        now = time.monotonic()
        self.timestamps = [t for t in self.timestamps if now - t < self.window_seconds]
        if len(self.timestamps) >= self.max_requests:
            sleep_for = self.window_seconds - (now - self.timestamps[0]) + 0.1
            if sleep_for > 0:
                time.sleep(sleep_for)
            now = time.monotonic()
            self.timestamps = [t for t in self.timestamps if now - t < self.window_seconds]
        self.timestamps.append(time.monotonic())


def fetch_window(session, limiter, start_dt, end_dt):
    """Fetch all pages of CVE records published in [start_dt, end_dt]."""
    headers = {}
    if config.NVD_API_KEY:
        headers["apiKey"] = config.NVD_API_KEY

    all_vulns = []
    start_index = 0
    total_results = None

    while total_results is None or start_index < total_results:
        params = {
            "pubStartDate": _fmt(start_dt),
            "pubEndDate": _fmt(end_dt),
            "resultsPerPage": config.NVD_RESULTS_PER_PAGE,
            "startIndex": start_index,
        }

        for attempt in range(config.NVD_MAX_RETRIES):
            limiter.wait()
            resp = session.get(config.NVD_BASE_URL, params=params, headers=headers, timeout=60)
            if resp.status_code == 429:
                backoff = config.NVD_BACKOFF_BASE_SECONDS * (2 ** attempt)
                print(f"    429 rate-limited, backing off {backoff}s (attempt {attempt + 1})")
                time.sleep(backoff)
                continue
            if resp.status_code >= 500:
                backoff = config.NVD_BACKOFF_BASE_SECONDS * (2 ** attempt)
                print(f"    server error {resp.status_code}, retrying in {backoff}s")
                time.sleep(backoff)
                continue
            resp.raise_for_status()
            break
        else:
            raise RuntimeError(f"NVD request failed after {config.NVD_MAX_RETRIES} retries")

        data = resp.json()
        total_results = data.get("totalResults", 0)
        vulns = data.get("vulnerabilities", [])
        all_vulns.extend(vulns)
        start_index += config.NVD_RESULTS_PER_PAGE

    return all_vulns


def fetch_year_range(start_year, end_year, force=False):
    session = requests.Session()
    limiter = RateLimiter(config.NVD_MAX_REQUESTS_PER_WINDOW, config.NVD_RATE_WINDOW_SECONDS)

    windows = year_windows(start_year, end_year)
    total_cves = 0

    for year, w_start, w_end in windows:
        out_path = config.NVD_RAW_DIR / f"nvd_{year}_{w_start.strftime('%m%d')}_{w_end.strftime('%m%d')}.json"

        if out_path.exists() and not force:
            with open(out_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            count = len(cached)
            print(f"  [cached] {out_path.name}: {count} CVEs")
            total_cves += count
            continue

        print(f"  fetching {w_start.date()} -> {w_end.date()} ...")
        vulns = fetch_window(session, limiter, w_start, w_end)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(vulns, f)
        print(f"  [fetched] {out_path.name}: {len(vulns)} CVEs")
        total_cves += len(vulns)

    return total_cves


def load_all_cached(start_year, end_year):
    """Load and concatenate all cached window files for the given year range."""
    windows = year_windows(start_year, end_year)
    all_vulns = []
    for year, w_start, w_end in windows:
        path = config.NVD_RAW_DIR / f"nvd_{year}_{w_start.strftime('%m%d')}_{w_end.strftime('%m%d')}.json"
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                all_vulns.extend(json.load(f))
    return all_vulns


def main():
    parser = argparse.ArgumentParser(description="Fetch NVD CVE data.")
    parser.add_argument("--start-year", type=int, default=config.START_YEAR)
    parser.add_argument("--end-year", type=int, default=config.END_YEAR)
    parser.add_argument("--force", action="store_true", help="Re-fetch even if cached")
    args = parser.parse_args()

    key_status = "with API key" if config.NVD_API_KEY else "without API key (slower)"
    print(f"Fetching NVD CVEs for {args.start_year}-{args.end_year} ({key_status})")

    total = fetch_year_range(args.start_year, args.end_year, force=args.force)
    print(f"\nTotal CVEs pulled/cached: {total}")


if __name__ == "__main__":
    main()
