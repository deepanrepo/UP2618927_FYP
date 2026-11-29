"""Download and cache the EPSS bulk CSV snapshot (current scores for all CVEs)."""

import argparse
import gzip
import shutil
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def fetch_epss(force=False):
    gz_path = config.EPSS_RAW_DIR / "epss_scores-current.csv.gz"
    csv_path = config.EPSS_RAW_DIR / "epss_scores-current.csv"

    if csv_path.exists() and not force:
        print(f"  [cached] {csv_path.name}")
        return csv_path

    print(f"  downloading {config.EPSS_URL} ...")
    resp = requests.get(config.EPSS_URL, timeout=120)
    resp.raise_for_status()
    with open(gz_path, "wb") as f:
        f.write(resp.content)

    with gzip.open(gz_path, "rb") as f_in, open(csv_path, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)

    print(f"  [fetched] {csv_path.name}")
    return csv_path


def main():
    parser = argparse.ArgumentParser(description="Fetch EPSS bulk score snapshot.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args()

    print("Fetching EPSS scores...")
    path = fetch_epss(force=args.force)

    # Quick sanity count (skip the metadata comment line EPSS prepends).
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
        header_offset = 1 if first_line.startswith("#") else 0
        if header_offset:
            f.readline()  # actual header
        count = sum(1 for _ in f)
    print(f"\nTotal EPSS records: {count}")


if __name__ == "__main__":
    main()
