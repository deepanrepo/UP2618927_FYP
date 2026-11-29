"""Age-as-artifact diagnostic: KEV-positive rate by vulnerability_age_days
decile, on the train split, overall and for the CVSS >= 9.0 subset.

Persists the numbers quoted in the dissertation (section 6.5)
(previously only terminal output) so they trace back to a file.

Output: results/age_decile_analysis.csv - per subset, 10 decile rows plus one
"all" row. pearson_r is the row-level Pearson correlation between
vulnerability_age_days and the 0/1 kev_label, and is filled on the "all" row
only. Deciles are pd.qcut quantile bins fit separately within each subset.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

FEATURES_PATH = config.PROCESSED_DIR / "features.parquet"
OUT_PATH = config.ROOT_DIR / "results" / "age_decile_analysis.csv"

N_BINS = 10
HIGH_CVSS_THRESHOLD = 9.0


def decile_table(df, subset_name):
    df = df.dropna(subset=["vulnerability_age_days"])
    deciles = pd.qcut(df["vulnerability_age_days"], N_BINS, labels=range(1, N_BINS + 1))
    grouped = df.groupby(deciles, observed=True).agg(
        age_min_days=("vulnerability_age_days", "min"),
        age_max_days=("vulnerability_age_days", "max"),
        age_median_days=("vulnerability_age_days", "median"),
        n=("kev_label", "size"),
        kev_positive=("kev_label", "sum"),
    )
    grouped.index = grouped.index.astype(str)
    grouped.loc["all"] = {
        "age_min_days": df["vulnerability_age_days"].min(),
        "age_max_days": df["vulnerability_age_days"].max(),
        "age_median_days": df["vulnerability_age_days"].median(),
        "n": len(df),
        "kev_positive": df["kev_label"].sum(),
    }
    grouped["kev_rate_pct"] = grouped["kev_positive"] / grouped["n"] * 100
    grouped["pearson_r"] = pd.NA
    grouped.loc["all", "pearson_r"] = df["vulnerability_age_days"].corr(df["kev_label"].astype(float))

    grouped = grouped.rename_axis("decile").reset_index()
    grouped.insert(0, "subset", subset_name)
    return grouped


def main():
    df = pd.read_parquet(FEATURES_PATH, columns=["split", "kev_label", "vulnerability_age_days", "cvss_base_score"])
    train = df[df["split"] == "train"]

    table = pd.concat([
        decile_table(train, "train_all"),
        decile_table(train[train["cvss_base_score"] >= HIGH_CVSS_THRESHOLD], "train_cvss_ge_9"),
    ], ignore_index=True)

    print(table.to_string(index=False))
    table.to_csv(OUT_PATH, index=False)
    print(f"\nSaved {OUT_PATH}")


if __name__ == "__main__":
    main()
