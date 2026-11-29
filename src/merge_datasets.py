"""Merge NVD + EPSS + KEV data into a single feature-ready (raw-ish) dataset.

No feature engineering here - just extraction, joining, and validation.
Output: data/processed/merged_cves.parquet
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from fetch_nvd import load_all_cached as load_nvd_cached
from fetch_kev import fetch_kev


def _best_cvss_v3(metrics):
    """Prefer cvssMetricV31, fall back to cvssMetricV30. Prefer NVD source."""
    for key in ("cvssMetricV31", "cvssMetricV30"):
        entries = metrics.get(key)
        if not entries:
            continue
        chosen = next((e for e in entries if e.get("source") == "nvd@nist.gov"), entries[0])
        return chosen
    return None


def extract_nvd_record(item):
    cve = item.get("cve", {})
    cve_id = cve.get("id")
    published = cve.get("published")
    vuln_status = cve.get("vulnStatus")

    metrics = cve.get("metrics", {})
    cvss_entry = _best_cvss_v3(metrics)

    cvss_version = None
    base_score = None
    base_severity = None
    exploitability_score = None
    impact_score = None
    attack_vector = None
    attack_complexity = None
    privileges_required = None
    user_interaction = None
    scope = None
    confidentiality_impact = None
    integrity_impact = None
    availability_impact = None

    if cvss_entry:
        cvss_data = cvss_entry.get("cvssData", {})
        cvss_version = cvss_data.get("version")
        base_score = cvss_data.get("baseScore")
        base_severity = cvss_data.get("baseSeverity")
        exploitability_score = cvss_entry.get("exploitabilityScore")
        impact_score = cvss_entry.get("impactScore")
        attack_vector = cvss_data.get("attackVector")
        attack_complexity = cvss_data.get("attackComplexity")
        privileges_required = cvss_data.get("privilegesRequired")
        user_interaction = cvss_data.get("userInteraction")
        scope = cvss_data.get("scope")
        confidentiality_impact = cvss_data.get("confidentialityImpact")
        integrity_impact = cvss_data.get("integrityImpact")
        availability_impact = cvss_data.get("availabilityImpact")

    cwe_id = None
    weaknesses = cve.get("weaknesses", [])
    if weaknesses:
        descs = weaknesses[0].get("description", [])
        en_desc = next((d.get("value") for d in descs if d.get("lang") == "en"), None)
        cwe_id = en_desc

    return {
        "cve_id": cve_id,
        "published_date": published,
        "vuln_status": vuln_status,
        "cvss_version": cvss_version,
        "cvss_base_score": base_score,
        "cvss_base_severity": base_severity,
        "cvss_exploitability_score": exploitability_score,
        "cvss_impact_score": impact_score,
        "attack_vector": attack_vector,
        "attack_complexity": attack_complexity,
        "privileges_required": privileges_required,
        "user_interaction": user_interaction,
        "scope": scope,
        "confidentiality_impact": confidentiality_impact,
        "integrity_impact": integrity_impact,
        "availability_impact": availability_impact,
        "cwe_id": cwe_id,
    }


def build_nvd_df(start_year, end_year):
    raw_items = load_nvd_cached(start_year, end_year)
    records = [extract_nvd_record(item) for item in raw_items]
    df = pd.DataFrame(records)
    df = df.dropna(subset=["cve_id"]).drop_duplicates(subset=["cve_id"], keep="last")
    return df


def build_epss_df():
    csv_path = config.EPSS_RAW_DIR / "epss_scores-current.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"EPSS CSV not found at {csv_path}. Run fetch_epss.py first.")
    df = pd.read_csv(csv_path, comment="#")
    df = df.rename(columns={"cve": "cve_id", "epss": "epss_score", "percentile": "epss_percentile"})
    return df[["cve_id", "epss_score", "epss_percentile"]]


def build_kev_df():
    data = fetch_kev(force=False)
    vulns = data.get("vulnerabilities", [])
    records = [
        {
            "cve_id": v.get("cveID"),
            "kev_label": 1,
            "kev_date_added": v.get("dateAdded"),
        }
        for v in vulns
    ]
    return pd.DataFrame(records)


def merge_all(start_year, end_year):
    print("Loading cached NVD data...")
    nvd_df = build_nvd_df(start_year, end_year)
    print(f"  NVD CVEs: {len(nvd_df)}")

    print("Loading EPSS data...")
    epss_df = build_epss_df()
    print(f"  EPSS records: {len(epss_df)}")

    print("Loading KEV data...")
    kev_df = build_kev_df()
    print(f"  KEV entries: {len(kev_df)}")

    merged = nvd_df.merge(epss_df, on="cve_id", how="left")
    merged = merged.merge(kev_df, on="cve_id", how="left")
    merged["kev_label"] = merged["kev_label"].fillna(0).astype(int)

    epss_matched = merged["epss_score"].notna().sum()
    kev_matched = (merged["kev_label"] == 1).sum()
    print(f"\nMatched to EPSS: {epss_matched}/{len(merged)}")
    print(f"Matched to KEV: {kev_matched}/{len(merged)}")

    return merged


def drop_rejected(df):
    """Drop CVEs with vulnStatus == 'Rejected' (duplicate/withdrawn candidates, not real vulnerabilities)."""
    n_before = len(df)
    rejected_mask = df["vuln_status"] == "Rejected"
    n_rejected = rejected_mask.sum()
    cleaned = df.loc[~rejected_mask].reset_index(drop=True)
    print(f"\nDropped {n_rejected} rows with vuln_status == 'Rejected' ({n_before} -> {len(cleaned)})")
    return cleaned


def print_summary(df):
    print("\n" + "=" * 70)
    print("MERGE SUMMARY")
    print("=" * 70)
    print(f"Row count: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    print("\nMissing values per column:")
    print(df.isna().sum().to_string())

    print("\nDuplicate CVE IDs:", df["cve_id"].duplicated().sum())

    print("\nKEV label class balance:")
    print(df["kev_label"].value_counts().to_string())
    pct = df["kev_label"].mean() * 100
    print(f"  -> {pct:.3f}% positive (KEV) class")

    missing_cvss = df["cvss_base_score"].isna().sum()
    print(f"\nCVEs with no CVSS v3.x base score: {missing_cvss} ({missing_cvss / len(df) * 100:.1f}%)")

    missing_epss = df["epss_score"].isna().sum()
    print(f"CVEs unmatched to EPSS: {missing_epss} ({missing_epss / len(df) * 100:.1f}%)")


def main():
    parser = argparse.ArgumentParser(description="Merge NVD + EPSS + KEV into one dataset.")
    parser.add_argument("--start-year", type=int, default=config.START_YEAR)
    parser.add_argument("--end-year", type=int, default=config.END_YEAR)
    parser.add_argument(
        "--output", type=str, default=str(config.MERGED_OUTPUT_PATH), help="Output path (.parquet or .csv)"
    )
    args = parser.parse_args()

    merged = merge_all(args.start_year, args.end_year)
    merged = drop_rejected(merged)
    print_summary(merged)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix == ".csv":
        merged.to_csv(out_path, index=False)
    else:
        merged.to_parquet(out_path, index=False)
    print(f"\nSaved merged dataset to {out_path}")


if __name__ == "__main__":
    main()
