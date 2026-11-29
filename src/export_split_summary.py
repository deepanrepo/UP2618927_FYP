"""Row and KEV-positive counts per temporal split of the modelling dataset,
written to a results file so the prototype's overview page and the
notebooks can cite them instead of recounting.

    python src/export_split_summary.py

Output: results/split_summary.csv (split, years, n_rows, kev_positive, kev_rate_pct)
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

FEATURES_PATH = config.PROCESSED_DIR / "features.parquet"
OUT_PATH = config.ROOT_DIR / "results" / "split_summary.csv"
SPLIT_ORDER = ["train", "validation", "test"]


def main():
    df = pd.read_parquet(FEATURES_PATH)
    years = pd.to_datetime(df["published_date"]).dt.year
    rows = []
    for split in SPLIT_ORDER:
        mask = df["split"] == split
        rows.append({
            "split": split,
            "years": f"{years[mask].min()}-{years[mask].max()}",
            "n_rows": int(mask.sum()),
            "kev_positive": int(df.loc[mask, "kev_label"].sum()),
        })
    rows.append({"split": "all", "years": f"{years.min()}-{years.max()}",
                 "n_rows": len(df), "kev_positive": int(df["kev_label"].sum())})
    out = pd.DataFrame(rows)
    out["kev_rate_pct"] = out["kev_positive"] / out["n_rows"] * 100
    out.to_csv(OUT_PATH, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
