"""Row and KEV-positive counts per CVSS version within each temporal split,
written to a results file so the cvss_version re-analysis finding (training
split: CVSS 3.0 rows have 1 KEV-positive in 41,208, see
train_v3_no_cvss_version.py) can be cited from a file rather than a docstring.

    python src/export_cvss_version_kev.py

Output: results/cvss_version_kev_counts.csv (split, cvss_version, n_rows,
kev_positive, kev_rate_pct); rows with no CVSS v3 score have cvss_version
"none".
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

FEATURES_PATH = config.PROCESSED_DIR / "features.parquet"
OUT_PATH = config.ROOT_DIR / "results" / "cvss_version_kev_counts.csv"
SPLIT_ORDER = ["train", "validation", "test"]


def main():
    df = pd.read_parquet(FEATURES_PATH, columns=["split", "cvss_version", "kev_label"])
    df["cvss_version"] = df["cvss_version"].astype(object).fillna("none")
    out = (df.groupby(["split", "cvss_version"], observed=True)["kev_label"]
             .agg(n_rows="size", kev_positive="sum").reset_index())
    out["split"] = pd.Categorical(out["split"], SPLIT_ORDER, ordered=True)
    out = out.sort_values(["split", "cvss_version"]).reset_index(drop=True)
    out["kev_rate_pct"] = out["kev_positive"] / out["n_rows"] * 100
    out.to_csv(OUT_PATH, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
