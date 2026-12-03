"""Common-cohort robustness check: every model in the full comparison table
(Table 5.1) scored on exactly the same test-split CVEs.

In the original analysis EPSS-only and CVSS-only drop CVEs with no score
(531 and 3,538 test rows), while every other model scores all 88,119. Here the
cohort is the test-split CVEs with both an EPSS and a CVSS score, so every
model is evaluated on identical rows. Scores are those behind the reported
results (all_model_test_scores.py; nothing is tuned and no saved model changes).

Reported per model: n, KEV positives, PR-AUC and ROC-AUC, original analysis
next to the common cohort. Paired stratified bootstrap (the method, resample
count and seed of bootstrap_pr_auc.py) on the common cohort, with 95% intervals
for every model and for EPSS-only minus XGBoost v3, EPSS-only minus Logistic
Regression and Logistic Regression minus XGBoost v3; the original intervals
from results/bootstrap_pr_auc.csv are shown alongside where they exist.
Precision at matched recall as in export_dissertation_numbers.py: XGBoost v3
at its validation-chosen F2-optimal threshold, EPSS-only at the point of its PR
curve whose recall is closest to that.

The excluded rows are checked to be KEV-negative in the dataset label and,
when the raw catalogue is present, absent from the KEV catalogue file itself.

    python src/common_cohort_check.py

Output: results/common_cohort_comparison.csv, results/common_cohort_bootstrap.csv
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from all_model_test_scores import (MODELS, N_RESAMPLES, SEED, all_test_scores, load_frame, metrics,
                                   paired_bootstrap, verify_against_reported)

RESULTS = config.ROOT_DIR / "results"
COMPARISON_PATH = RESULTS / "common_cohort_comparison.csv"
BOOTSTRAP_PATH = RESULTS / "common_cohort_bootstrap.csv"
KEV_FILE = config.KEV_RAW_DIR / "known_exploited_vulnerabilities.json"
V3, EPSS = "XGBoost v3 (grouped CWE)", "EPSS-only"
# Labels used in results/bootstrap_pr_auc.csv for the same quantities.
ORIGINAL_BOOTSTRAP_NAMES = {
    "EPSS-only": "EPSS-only", "Logistic Regression": "Logistic Regression", V3: "XGBoost v3",
    "Scoring algorithm v2 (revised)": "Scoring v2", "CVSS-only": "CVSS-only",
    f"EPSS-only minus {V3}": "EPSS-only minus XGBoost v3",
    "EPSS-only minus Logistic Regression": "EPSS-only minus Logistic Regression",
    f"Logistic Regression minus {V3}": "Logistic Regression minus XGBoost v3",
}


def common_cohort_mask(test):
    return (test["epss_score"].notna() & test["cvss_base_score"].notna()).to_numpy()


def matched_recall(y, v3_score, epss_score, v3_threshold):
    pred = v3_score >= v3_threshold
    v3_recall = (pred & (y == 1)).sum() / (y == 1).sum()
    v3_precision = (pred & (y == 1)).sum() / pred.sum()
    p, r, t = precision_recall_curve(y, epss_score)
    i = int(np.argmin(np.abs(r[:-1] - v3_recall)))
    return {V3: (v3_threshold, v3_recall, v3_precision), EPSS: (float(t[i]), float(r[i]), float(p[i]))}


def main():
    df = load_frame()
    test, scores = all_test_scores(df)
    original = verify_against_reported(test, scores)
    y_all = test["kev_label"].to_numpy()

    keep = common_cohort_mask(test)
    excluded = test.loc[~keep]
    y = y_all[keep]
    cohort = {label: s[keep] for label, s in scores.items()}
    print(f"test rows {len(test):,}; common cohort {keep.sum():,}; excluded {len(excluded):,} "
          f"(no EPSS {test['epss_score'].isna().sum():,}, no CVSS {test['cvss_base_score'].isna().sum():,}, "
          f"neither {(test['epss_score'].isna() & test['cvss_base_score'].isna()).sum():,})")
    assert y.sum() == y_all.sum(), "a KEV positive was dropped from the common cohort"
    assert excluded["kev_label"].sum() == 0
    kev_check = "raw catalogue not present"
    if KEV_FILE.exists():
        cat = json.loads(KEV_FILE.read_text(encoding="utf-8"))
        listed = {v["cveID"] for v in cat["vulnerabilities"]}
        hits = excluded["cve_id"].isin(listed).sum()
        assert hits == 0
        kev_check = (f"0 of {len(excluded):,} excluded CVEs in KEV catalogue {cat['catalogVersion']} "
                     f"({cat['count']:,} entries)")
    print("excluded rows:", kev_check)

    # Matched recall: original values from the results file, recomputed on the cohort.
    thr = pd.read_csv(RESULTS / "threshold_analysis.csv").set_index("split").loc["test", "threshold"]
    orig_mr = pd.read_csv(RESULTS / "matched_recall_comparison.csv")
    orig_mr = {V3: orig_mr.iloc[0], EPSS: orig_mr.iloc[1]}
    mr = matched_recall(y, cohort[V3], cohort[EPSS], thr)

    rows = []
    for label, _ in MODELS:
        o, c = original[label], metrics(y, cohort[label])
        row = {"model": label,
               "original_n": o["n"], "original_positives": o["positives"],
               "original_pr_auc": o["pr_auc"], "original_roc_auc": o["roc_auc"],
               "common_n": c["n"], "common_positives": c["positives"],
               "common_pr_auc": c["pr_auc"], "common_roc_auc": c["roc_auc"],
               "pr_auc_change": c["pr_auc"] - o["pr_auc"], "roc_auc_change": c["roc_auc"] - o["roc_auc"]}
        if label in mr:
            ot = orig_mr[label]
            row.update({"original_matched_threshold": ot["threshold"], "original_matched_recall": ot["recall"],
                        "original_matched_precision": ot["precision"],
                        "common_matched_threshold": mr[label][0], "common_matched_recall": mr[label][1],
                        "common_matched_precision": mr[label][2]})
        rows.append(row)
    comp = pd.DataFrame(rows)
    comp["common_cohort_rule"] = "test split, epss_score and cvss_base_score both present"
    comp["excluded_rows"] = len(excluded)
    comp["excluded_rows_check"] = kev_check
    comp.to_csv(COMPARISON_PATH, index=False)

    boot = pd.DataFrame(paired_bootstrap(y, cohort))
    ref = pd.read_csv(RESULTS / "bootstrap_pr_auc.csv").set_index("quantity")
    for col_new, col_old in (("original_pr_auc", "point_estimate"), ("original_ci_lower_95", "ci_lower_95"),
                             ("original_ci_upper_95", "ci_upper_95"), ("original_excludes_zero", "excludes_zero")):
        boot[col_new] = [ref.loc[ORIGINAL_BOOTSTRAP_NAMES[q], col_old] if q in ORIGINAL_BOOTSTRAP_NAMES else ""
                         for q in boot["quantity"]]
    boot["n_resamples"], boot["seed"] = N_RESAMPLES, SEED
    boot["cohort_n"], boot["cohort_positives"] = int(len(y)), int(y.sum())
    boot.to_csv(BOOTSTRAP_PATH, index=False)

    pd.set_option("display.width", 220)
    print(comp[["model", "original_n", "original_pr_auc", "original_roc_auc", "common_n", "common_pr_auc",
                "common_roc_auc", "pr_auc_change"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(comp.loc[comp["model"].isin([V3, EPSS]), ["model", "original_matched_recall", "original_matched_precision",
          "common_matched_threshold", "common_matched_recall", "common_matched_precision"]]
          .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(boot[["quantity", "pr_auc", "ci_lower_95", "ci_upper_95", "excludes_zero", "original_ci_lower_95",
                "original_ci_upper_95"]].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"saved {COMPARISON_PATH}\nsaved {BOOTSTRAP_PATH}")


if __name__ == "__main__":
    main()
