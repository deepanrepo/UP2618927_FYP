"""Download and cache the CISA Known Exploited Vulnerabilities (KEV) catalog."""

import argparse
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def fetch_kev(force=False):
    out_path = config.KEV_RAW_DIR / "known_exploited_vulnerabilities.json"

    if out_path.exists() and not force:
        print(f"  [cached] {out_path.name}")
        with open(out_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print(f"  downloading {config.KEV_URL} ...")
    resp = requests.get(config.KEV_URL, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f)

    print(f"  [fetched] {out_path.name}")
    return data


def main():
    parser = argparse.ArgumentParser(description="Fetch CISA KEV catalog.")
    parser.add_argument("--force", action="store_true", help="Re-download even if cached")
    args = parser.parse_args()

    print("Fetching CISA KEV catalog...")
    data = fetch_kev(force=args.force)
    vulns = data.get("vulnerabilities", [])
    print(f"\nTotal KEV entries: {len(vulns)}")
    print(f"Catalog version: {data.get('catalogVersion')}, dateReleased: {data.get('dateReleased')}")


if __name__ == "__main__":
    main()
