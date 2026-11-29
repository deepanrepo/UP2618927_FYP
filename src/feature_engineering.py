"""Build the final training-ready feature dataset from data/processed/merged_cves.parquet.

Output: data/processed/features.parquet

Temporal split (confirmed against per-year KEV-positive counts - see notebook /
console output from the split-boundary check):
    train      2016-2022   118,451 rows / 835 KEV+ (0.705%)
    validation 2023         28,817 rows / 164 KEV+ (0.569%)
    test       2024-2025    88,119 rows / 354 KEV+ (0.402%)
    (excluded) 2026         43,821 rows / 106 KEV+  -- partial year (Jan-Jul),
        dropped entirely: both the CVE-age feature and the KEV label itself are
        right-censored for very recent publish dates (not enough time has
        passed for exploitation to be observed and added to KEV), so this
        slice is not safe to train, validate, or test on.

No imputation: missing CVSS values are left as NaN throughout (XGBoost's
sparsity-aware split finding handles this natively). No SMOTE here - that is
applied later, and only to the training split, downstream of this script.

EPSS temporal leakage fix: epss_score/epss_percentile are NOT taken from the
current EPSS snapshot (data/raw/epss/), because EPSS accumulates threat
intelligence daily and a current score reflects everything learned about a
CVE up to today - using it for a 2016-era CVE would leak years of future
information into a feature meant to represent "what was knowable near publish
time." Instead, each CVE is looked up in the monthly historical snapshot
(data/raw/epss_historical/, built by fetch_epss_historical.py) nearest to
published_date + 30 days, matching EPSS's own 30-day exploitation-prediction
window. CVEs whose target date predates EPSS's 2021-04-14 launch get NaN
(epss_historical_available=False) - there is genuinely no historical score to
look up, and it is not backfilled or approximated.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# --- Reproducibility ---------------------------------------------------------
# Fixed seed for all simulated contextual factors below. Report this seed in
# the dissertation methodology chapter so the simulation is reproducible.
RANDOM_SEED = 42

FEATURES_OUTPUT_PATH = config.PROCESSED_DIR / "features.parquet"

# --- Temporal split boundaries (publish year -> split label) -----------------
SPLIT_YEAR_RANGES = {
    "train": range(2016, 2023),       # 2016-2022 inclusive
    "validation": range(2023, 2024),  # 2023
    "test": range(2024, 2026),        # 2024-2025 inclusive
}
EXCLUDED_YEARS = {2026}

# Reference date per split for the vulnerability-age feature: the END of that
# split's own publish-date window. Using each split's own boundary (rather
# than "today") prevents future information from leaking into age values -
# e.g. a 2017 CVE's age as seen from the training window end (2022-12-31),
# not from today's date.
SPLIT_REFERENCE_DATE = {
    "train": pd.Timestamp("2022-12-31"),
    "validation": pd.Timestamp("2023-12-31"),
    "test": pd.Timestamp("2025-12-31"),
}

CATEGORICAL_COLUMNS = [
    "cvss_version",
    "cvss_base_severity",
    "attack_vector",
    "attack_complexity",
    "privileges_required",
    "user_interaction",
    "scope",
    "confidentiality_impact",
    "integrity_impact",
    "availability_impact",
    "cwe_id",
    "vuln_status",
    "system_criticality",
    "internet_exposure",
    "firewall_depth",
    "split",
]


def assign_split(df):
    pub_year = df["published_date"].dt.year
    df = df.loc[~pub_year.isin(EXCLUDED_YEARS)].copy()
    pub_year = df["published_date"].dt.year

    split = pd.Series(pd.NA, index=df.index, dtype="object")
    for label, years in SPLIT_YEAR_RANGES.items():
        split.loc[pub_year.isin(set(years))] = label
    df["split"] = split
    return df


def add_vulnerability_age(df):
    ref_dates = df["split"].map(SPLIT_REFERENCE_DATE)
    df["vulnerability_age_days"] = (ref_dates - df["published_date"]).dt.days
    return df


# --- Historical (leakage-safe) EPSS lookup ------------------------------------

EPSS_PREDICTION_WINDOW_DAYS = 30


def load_historical_epss_snapshots():
    """Load every cached monthly EPSS snapshot into {date: Series(cve_id -> (score, percentile))}."""
    paths = sorted(config.EPSS_HISTORICAL_DIR.glob("epss_scores-????-??-??.csv"))
    if not paths:
        raise FileNotFoundError(
            f"No historical EPSS snapshots found in {config.EPSS_HISTORICAL_DIR}. "
            "Run fetch_epss_historical.py first."
        )

    snapshots = {}
    for path in paths:
        snap_date = pd.Timestamp(path.stem.replace("epss_scores-", ""))
        snap_df = pd.read_csv(path, comment="#")
        snap_df = snap_df.rename(columns={"cve": "cve_id", "epss": "epss_score", "percentile": "epss_percentile"})
        if "epss_percentile" not in snap_df.columns:
            # EPSS's very first release (2021-04-14) shipped without a percentile column.
            snap_df["epss_percentile"] = np.nan
        snapshots[snap_date] = snap_df.set_index("cve_id")[["epss_score", "epss_percentile"]]

    print(f"  loaded {len(snapshots)} historical EPSS snapshots "
          f"({min(snapshots):%Y-%m-%d} .. {max(snapshots):%Y-%m-%d})")
    return snapshots


def _nearest_snapshot_dates(target_dates, snapshot_dates_sorted):
    """Vectorized nearest-date lookup: for each target date, the closest available snapshot date."""
    snap_arr = np.array(snapshot_dates_sorted, dtype="datetime64[D]")
    target_arr = target_dates.values.astype("datetime64[D]")

    insert_idx = np.searchsorted(snap_arr, target_arr)
    left_idx = np.clip(insert_idx - 1, 0, len(snap_arr) - 1)
    right_idx = np.clip(insert_idx, 0, len(snap_arr) - 1)

    left_diff = np.abs((target_arr - snap_arr[left_idx]).astype("timedelta64[D]").astype(int))
    right_diff = np.abs((target_arr - snap_arr[right_idx]).astype("timedelta64[D]").astype(int))
    nearest_idx = np.where(left_diff <= right_diff, left_idx, right_idx)

    return snap_arr[nearest_idx]


def add_historical_epss(df, snapshots):
    df = df.drop(columns=["epss_score", "epss_percentile"], errors="ignore")

    launch_date = pd.Timestamp(config.EPSS_LAUNCH_DATE)
    target_date = df["published_date"] + pd.Timedelta(days=EPSS_PREDICTION_WINDOW_DAYS)

    pre_launch = target_date < launch_date

    snapshot_dates_sorted = sorted(snapshots.keys())
    nearest = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    nearest.loc[~pre_launch] = pd.to_datetime(
        _nearest_snapshot_dates(target_date.loc[~pre_launch], snapshot_dates_sorted)
    )

    df["epss_lookup_date"] = nearest
    df["epss_historical_available"] = ~pre_launch

    epss_score = pd.Series(np.nan, index=df.index, dtype="float64")
    epss_percentile = pd.Series(np.nan, index=df.index, dtype="float64")

    for snap_date in nearest.dropna().unique():
        snap_date = pd.Timestamp(snap_date)
        mask = nearest == snap_date
        lookup = snapshots[snap_date]
        matched = df.loc[mask, "cve_id"].map(lookup["epss_score"])
        matched_pct = df.loc[mask, "cve_id"].map(lookup["epss_percentile"])
        epss_score.loc[mask] = matched.values
        epss_percentile.loc[mask] = matched_pct.values

    df["epss_score"] = epss_score
    df["epss_percentile"] = epss_percentile

    n_no_match = (df["epss_historical_available"] & df["epss_score"].isna()).sum()
    if n_no_match:
        print(f"  note: {n_no_match} rows had a historical snapshot available but no matching "
              f"CVE entry in it (likely published too close to the lookup snapshot's own cutoff)")

    return df


# ------------------------------------------------------------------------------
# Simulated contextual (environmental) factors
#
# CVSS provides an Environmental Metrics group (Security Requirements: CR/IR/AR
# for Confidentiality/Integrity/Availability, plus Modified Base Metrics) that
# lets an organisation re-score a vulnerability against its own asset context -
# e.g. how business-critical the affected system is, and how exposed it is to
# attackers. A real deployment of this pipeline would source these values from
# an organisation's asset inventory / CMDB (criticality tier, network
# segmentation, firewall posture). No such organisational data exists for this
# research project, so these three factors are SIMULATED: values are drawn
# from a fixed-seed random generator rather than measured. They stand in for
# the environmental-context inputs the CVSS standard anticipates, and are
# clearly labelled as simulated in the dissertation methodology chapter - not
# claimed as real telemetry.
# ------------------------------------------------------------------------------

# system_criticality: business-criticality tier of the affected asset.
# Skewed toward Medium, since most assets in a typical estate are neither
# mission-critical nor throwaway.
SYSTEM_CRITICALITY_LEVELS = ["Low", "Medium", "High"]
SYSTEM_CRITICALITY_PROBS = [0.25, 0.50, 0.25]

# internet_exposure: whether the affected asset is reachable from the public
# internet. Not drawn independently of CVSS - conditioned on attack_vector,
# since a vulnerability exploitable over NETWORK is far more likely to sit on
# an internet-facing asset than one requiring PHYSICAL or LOCAL access.
INTERNET_FACING_PROB_BY_ATTACK_VECTOR = {
    "NETWORK": 0.75,
    "ADJACENT_NETWORK": 0.45,
    "LOCAL": 0.15,
    "PHYSICAL": 0.05,
}
INTERNET_FACING_PROB_DEFAULT = 0.35  # used when attack_vector is missing (NaN)

# firewall_depth: layers of network filtering in front of the asset.
# Skewed toward Standard, reflecting a typical estate where a minority of
# assets are unprotected and a minority are hardened (defense-in-depth).
FIREWALL_DEPTH_LEVELS = ["None", "Standard", "Hardened"]
FIREWALL_DEPTH_PROBS = [0.20, 0.55, 0.25]


def add_simulated_context(df):
    # Sort by cve_id first so the random draws are reproducible regardless of
    # the row order the upstream merge happened to produce.
    df = df.sort_values("cve_id").reset_index(drop=True)
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(df)

    df["system_criticality"] = rng.choice(
        SYSTEM_CRITICALITY_LEVELS, size=n, p=SYSTEM_CRITICALITY_PROBS
    )

    internet_facing_prob = (
        df["attack_vector"].map(INTERNET_FACING_PROB_BY_ATTACK_VECTOR).fillna(INTERNET_FACING_PROB_DEFAULT)
    )
    draws = rng.random(n)
    df["internet_exposure"] = np.where(
        draws < internet_facing_prob.to_numpy(), "Internet-facing", "Internal-only"
    )

    df["firewall_depth"] = rng.choice(FIREWALL_DEPTH_LEVELS, size=n, p=FIREWALL_DEPTH_PROBS)

    return df


def build_features():
    print(f"Loading {config.MERGED_OUTPUT_PATH} ...")
    df = pd.read_parquet(config.MERGED_OUTPUT_PATH)
    print(f"  rows: {len(df)}")

    df["published_date"] = pd.to_datetime(df["published_date"])

    df = assign_split(df)
    print(f"  rows after excluding {sorted(EXCLUDED_YEARS)}: {len(df)}")

    df = add_vulnerability_age(df)

    print("Loading historical EPSS snapshots...")
    snapshots = load_historical_epss_snapshots()
    df = add_historical_epss(df, snapshots)

    df = add_simulated_context(df)

    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("category")

    return df


def print_split_summary(df):
    print("\n" + "=" * 70)
    print("SPLIT SUMMARY")
    print("=" * 70)
    for label in ("train", "validation", "test"):
        subset = df[df["split"] == label]
        n = len(subset)
        n_pos = (subset["kev_label"] == 1).sum()
        pct = n_pos / n * 100 if n else 0.0
        print(f"  {label:<11} {n:>7} rows | {n_pos:>4} KEV+ ({pct:.3f}%)")


def print_epss_summary(df):
    print("\n" + "=" * 70)
    print("HISTORICAL EPSS COVERAGE")
    print("=" * 70)
    n_total = len(df)
    n_unavailable = (~df["epss_historical_available"]).sum()
    n_available = df["epss_historical_available"].sum()
    print(f"  epss_historical_available = False (pre-EPSS-launch CVEs): {n_unavailable} "
          f"({n_unavailable / n_total * 100:.2f}%)")
    print(f"  epss_historical_available = True: {n_available} ({n_available / n_total * 100:.2f}%)")

    kev = df[df["kev_label"] == 1]
    kev_unavailable = (~kev["epss_historical_available"]).sum()
    kev_available = kev["epss_historical_available"].sum()
    print(f"\n  KEV+ with epss_historical_available = False: {kev_unavailable} "
          f"({kev_unavailable / len(kev) * 100:.2f}% of {len(kev)} KEV+)")
    print(f"  KEV+ with epss_historical_available = True:  {kev_available} "
          f"({kev_available / len(kev) * 100:.2f}% of {len(kev)} KEV+)")


def main():
    df = build_features()
    print_split_summary(df)
    print_epss_summary(df)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEATURES_OUTPUT_PATH, index=False)
    print(f"\nSaved features to {FEATURES_OUTPUT_PATH}")

    print("\n" + "=" * 70)
    print("FINAL SCHEMA")
    print("=" * 70)
    print(df.dtypes.to_string())


if __name__ == "__main__":
    main()
