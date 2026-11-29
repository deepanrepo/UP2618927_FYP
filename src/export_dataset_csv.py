"""Export the cleaned, labelled modelling dataset (features.parquet) to CSV,
for reviewers who want to open it without a Parquet reader.

Same rows and columns as the Parquet file, in the same order; no filtering,
imputation or re-encoding. Missing values are written as empty fields.
The CSV is gitignored (too large for the repo); re-run this script to
regenerate it:

    python src/export_dataset_csv.py

Output: data/processed/features.csv
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

PARQUET_PATH = config.PROCESSED_DIR / "features.parquet"
CSV_PATH = config.PROCESSED_DIR / "features.csv"


def main():
    df = pd.read_parquet(PARQUET_PATH)
    df.to_csv(CSV_PATH, index=False)

    # Read back and check the shape and column order survived the round trip.
    check = pd.read_csv(CSV_PATH, low_memory=False)
    assert check.shape == df.shape, (check.shape, df.shape)
    assert list(check.columns) == list(df.columns)

    size_mb = CSV_PATH.stat().st_size / 1_000_000
    print(f"rows={len(df):,} columns={df.shape[1]} size={size_mb:.1f} MB -> {CSV_PATH}")


if __name__ == "__main__":
    main()
