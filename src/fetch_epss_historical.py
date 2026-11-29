"""Download one EPSS snapshot per month, from EPSS's launch through the most
recently completed calendar month, and cache them to data/raw/epss_historical/.

Why monthly, not daily: EPSS publishes a new snapshot every day, and in
principle a fully leakage-free feature would look up the exact daily snapshot
closest to each CVE's target date. Downloading and indexing ~1,900 daily files
(2021-04-14 to present) is not a tractable amount of I/O for a project at this
scale, and EPSS scores move gradually day-to-day for the vast majority of
CVEs (they are not typically volatile within a single month). One snapshot per
month is a deliberate tractability trade-off that still eliminates the
temporal leakage problem (using a 2026 snapshot for a 2016 CVE), at the cost
of month-level rather than day-level lookup precision. This trade-off should
be stated explicitly in the dissertation's data collection section.

Each month is represented by its first available daily snapshot starting from
the 1st (the 1st itself, except for 2021-04 where EPSS launched on the 14th,
so that month falls back to the first available date on/after the 1st).
"""

import argparse
import gzip
import shutil
import sys
from datetime import date, timedelta
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

MAX_DAY_FALLBACK = 15  # how many days into the month to search for a snapshot


def month_range(start_year_month, end_year_month):
    """Yield (year, month) tuples from start to end inclusive."""
    y, m = start_year_month
    end_y, end_m = end_year_month
    while (y, m) <= (end_y, end_m):
        yield (y, m)
        m += 1
        if m > 12:
            m = 1
            y += 1


def last_complete_month():
    today = date.today()
    if today.month == 1:
        return (today.year - 1, 12)
    return (today.year, today.month - 1)


def find_available_snapshot(session, year, month):
    """Try day 1, then walk forward until a snapshot is found (handles the
    2021-04 launch month, where the 1st-13th predate EPSS's existence)."""
    for offset in range(MAX_DAY_FALLBACK):
        try:
            day_date = date(year, month, 1) + timedelta(days=offset)
        except ValueError:
            break
        if day_date.month != month:
            break  # ran past the end of the month without finding one
        url = config.EPSS_HISTORICAL_URL_TEMPLATE.format(date=day_date.isoformat())
        resp = session.head(url, timeout=30, allow_redirects=True)
        if resp.status_code == 200:
            return day_date, url
    return None, None


def fetch_month(session, year, month, force=False):
    existing = list(config.EPSS_HISTORICAL_DIR.glob(f"epss_scores-{year:04d}-{month:02d}-*.csv"))
    if existing and not force:
        print(f"  [cached] {existing[0].name}")
        return

    snapshot_date, url = find_available_snapshot(session, year, month)
    if snapshot_date is None:
        print(f"  [skip] no snapshot found for {year:04d}-{month:02d}")
        return

    resp = session.get(url, timeout=120)
    resp.raise_for_status()

    gz_path = config.EPSS_HISTORICAL_DIR / f"{snapshot_date.isoformat()}.csv.gz"
    with open(gz_path, "wb") as f:
        f.write(resp.content)

    # Cache filename encodes the actual snapshot date used, for auditability.
    final_path = config.EPSS_HISTORICAL_DIR / f"epss_scores-{snapshot_date.isoformat()}.csv"
    with gzip.open(gz_path, "rb") as f_in, open(final_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    gz_path.unlink()

    print(f"  [fetched] {final_path.name} (for {year:04d}-{month:02d})")


def main():
    parser = argparse.ArgumentParser(description="Fetch monthly historical EPSS snapshots.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args()

    start = (2021, 4)
    end = last_complete_month()
    print(f"Fetching monthly EPSS snapshots {start[0]}-{start[1]:02d} through {end[0]}-{end[1]:02d} ...")

    session = requests.Session()
    for year, month in month_range(start, end):
        fetch_month(session, year, month, force=args.force)

    n_cached = len(list(config.EPSS_HISTORICAL_DIR.glob("epss_scores-*.csv")))
    print(f"\nTotal cached monthly snapshots: {n_cached}")


if __name__ == "__main__":
    main()
