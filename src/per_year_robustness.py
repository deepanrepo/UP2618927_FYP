"""Per-year robustness: does the test-split comparison hold in each
publication year? The common cohort of common_cohort_check.py (test CVEs with
both an EPSS and a CVSS score) is split into 2024 and 2025, and each year is
scored against three outcome definitions, as in common_window_check.py:

    main  KEV membership at the 2026.07.24 snapshot
    a365  listed within 365 days of NVD publication; published on or before 2025-07-24
    b365  listed within 365 days after the EPSS scoring date, CVEs listed on or before
          it excluded; scoring date on or before 2025-07-24

For each year and definition: n, positives, PR-AUC for EPSS-only, Logistic
Regression and XGBoost v3, paired stratified bootstrap 95% intervals (the method,
resample count and seed of bootstrap_pr_auc.py) for EPSS minus v3, EPSS minus LR
and LR minus v3, and how many positives each model ranks in the top 1% of that
cohort (a fixed review budget: ceil(1% of n) CVEs, ties broken by CVE id).
Cells with fewer than 20 positives are reported and flagged. Also per year: KEV
positives listed on or before their EPSS scoring date.

Scores are those behind the reported results (all_model_test_scores.py).

    python src/per_year_robustness.py

Output: results/per_year_robustness.csv, results/per_year_bootstrap.csv
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from all_model_test_scores import (DIFFERENCES, N_RESAMPLES, SEED, all_test_scores, load_frame,
                                   paired_bootstrap, verify_against_reported)
from common_cohort_check import common_cohort_mask
from common_window_check import variants

RESULTS = config.ROOT_DIR / "results"
SUMMARY_PATH = RESULTS / "per_year_robustness.csv"
BOOTSTRAP_PATH = RESULTS / "per_year_bootstrap.csv"
MODELS = ["EPSS-only", "Logistic Regression", "XGBoost v3 (grouped CWE)"]
YEARS = (2024, 2025)
MIN_POSITIVES = 20
BUDGET = 0.01


def top_budget_hits(y, score, cve_ids, share=BUDGET):
    """Positives among the top ceil(share * n) rows by score (ties broken by CVE id)."""
    k = math.ceil(share * len(y))
    order = np.lexsort((cve_ids, -score))  # last key is primary: score descending, then CVE id
    return k, int(y[order[:k]].sum())


def main():
    df = load_frame()
    test, scores = all_test_scores(df)
    verify_against_reported(test, scores)
    year = test["published_date"].dt.year.to_numpy()
    cve = test["cve_id"].to_numpy()
    y_main = test["kev_label"].to_numpy()
    common = common_cohort_mask(test)
    windows, _, days_from_scoring = variants(test)
    definitions = {
        "main": ("KEV membership at the 2026.07.24 snapshot", common, y_main),
        "a365": (windows["a365"][0], windows["a365"][1], windows["a365"][2].astype(int)),
        "b365": (windows["b365"][0], windows["b365"][1], windows["b365"][2].astype(int)),
    }

    summary, boot_rows = [], []
    for yr in YEARS:
        for name, (rule, rows, label) in definitions.items():
            sel = rows & (year == yr)
            y = label[sel].astype(int)
            n, pos = int(sel.sum()), int(y.sum())
            flag = "fewer than 20 positives" if pos < MIN_POSITIVES else ""
            row = {"year": yr, "definition": name, "rule": rule, "n": n, "positives": pos, "flag": flag}
            if n == 0 or pos == 0:
                summary.append(row)
                continue
            for m in MODELS:
                s = scores[m][sel]
                k, hits = top_budget_hits(y, s, cve[sel])
                row[f"{m} PR-AUC"] = average_precision_score(y, s)
                row[f"{m} top1pct_hits"] = hits
                row[f"{m} top1pct_share_of_positives"] = hits / pos
            row["top1pct_k"] = k
            summary.append(row)
            for r in paired_bootstrap(y, {m: scores[m][sel] for m in MODELS}, MODELS, DIFFERENCES):
                boot_rows.append({"year": yr, "definition": name, **r, "n": n, "positives": pos, "flag": flag})
            print(f"  {yr} {name}: n={n:,} positives={pos} {flag}")

    pos_all = y_main == 1
    early = (days_from_scoring <= 0).fillna(False).to_numpy() & pos_all
    for yr in YEARS:
        p = pos_all & (year == yr)
        summary.append({"year": yr, "definition": "early_listing",
                        "rule": "test-split KEV positives listed on or before their EPSS scoring date",
                        "n": int(p.sum()), "positives": int((early & (year == yr)).sum()),
                        "flag": "", "share": (early & (year == yr)).sum() / p.sum()})

    out = pd.DataFrame(summary)
    for col in ["top1pct_k"] + [f"{m} top1pct_hits" for m in MODELS]:
        out[col] = out[col].astype("Int64")
    out["kev_snapshot"] = "2026.07.24"
    out.to_csv(SUMMARY_PATH, index=False)
    boot = pd.DataFrame(boot_rows)
    boot["n_resamples"], boot["seed"] = N_RESAMPLES, SEED
    boot.to_csv(BOOTSTRAP_PATH, index=False)

    pd.set_option("display.width", 250)
    cols = ["year", "definition", "n", "positives", "flag"] + [f"{m} PR-AUC" for m in MODELS] + \
           ["top1pct_k"] + [f"{m} top1pct_hits" for m in MODELS]
    print(out[out["definition"] != "early_listing"][cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(out[out["definition"] == "early_listing"][["year", "n", "positives", "share"]].to_string(index=False))
    print(boot[boot["type"] == "paired difference"][["year", "definition", "quantity", "pr_auc", "ci_lower_95",
          "ci_upper_95", "excludes_zero", "flag"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"saved {SUMMARY_PATH}\nsaved {BOOTSTRAP_PATH}")


if __name__ == "__main__":
    main()
