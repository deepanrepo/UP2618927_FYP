"""Common-window robustness check: the models of the full comparison table
scored against KEV outcomes observed over the same length of time for every
CVE, on rows of the common cohort (test split, EPSS and CVSS both present; see
common_cohort_check.py). The scores are unchanged (all_model_test_scores.py);
only the outcome and the cohort change. KEV snapshot: catalogue 2026.07.24.

Variants (every model is scored on the same rows within a variant):
  a365  Retrospective outcome window. Positive = listed in KEV within 365 days
        of NVD publication (a listing dated before publication counts).
        Cohort: published on or before 2025-07-24, so every CVE has 365 days of
        follow-up before the snapshot.
  a180  As a365 with 180 days; cohort: published on or before 2026-01-25
        (snapshot minus 180 days), which is the whole common cohort.
  b365  Forward-looking window. Scoring date = the CVE's EPSS lookup date (the
        monthly EPSS snapshot its feature was taken from). CVEs already listed
        on or before their scoring date are excluded. Positive = listed after
        the scoring date and within 365 days of it. Cohort: scoring date on or
        before 2025-07-24.
Each variant also reports, on its own rows, PR-AUC with the original label
(listed in the 2026.07.24 snapshot), so the effect of the cohort and of the
label can be told apart. The paired bootstrap is the method, resample count and
seed of bootstrap_pr_auc.py, on each variant's rows and label. Separately: how
many KEV positives in the test split were listed on or before their EPSS
scoring date (and on or before NVD publication).

    python src/common_window_check.py

Output: results/common_window_comparison.csv, results/common_window_bootstrap.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from all_model_test_scores import (MODELS, N_RESAMPLES, SEED, all_test_scores, load_frame, metrics,
                                   paired_bootstrap, verify_against_reported)
from common_cohort_check import common_cohort_mask

RESULTS = config.ROOT_DIR / "results"
COMPARISON_PATH = RESULTS / "common_window_comparison.csv"
BOOTSTRAP_PATH = RESULTS / "common_window_bootstrap.csv"
SNAPSHOT = pd.Timestamp("2026-07-24")  # KEV catalogue 2026.07.24


def variants(test):
    pub = test["published_date"].dt.normalize()
    scoring = test["epss_lookup_date"].dt.normalize()
    kev = pd.to_datetime(test["kev_date_added"])
    assert kev.max() <= SNAPSHOT, "a KEV listing is dated after the snapshot"
    assert (kev.notna() == (test["kev_label"] == 1)).all()
    common = common_cohort_mask(test)
    days_from_pub = (kev - pub).dt.days
    days_from_scoring = (kev - scoring).dt.days
    out = {}
    for w in (365, 180):
        rows = common & (pub <= SNAPSHOT - pd.Timedelta(days=w)).to_numpy()
        label = (days_from_pub <= w).fillna(False).to_numpy()
        out[f"a{w}"] = (f"retrospective: listed within {w} days of NVD publication; "
                        f"published on or before {(SNAPSHOT - pd.Timedelta(days=w)).date()}", rows, label)
    rows = (common & (scoring <= SNAPSHOT - pd.Timedelta(days=365)).to_numpy()
            & ~(days_from_scoring <= 0).fillna(False).to_numpy())
    label = ((days_from_scoring > 0) & (days_from_scoring <= 365)).fillna(False).to_numpy()
    out["b365"] = ("forward-looking: listed within 365 days after the EPSS scoring date; scoring date on or "
                   "before 2025-07-24; CVEs listed on or before their scoring date excluded", rows, label)
    return out, days_from_pub, days_from_scoring


def main():
    df = load_frame()
    test, scores = all_test_scores(df)
    verify_against_reported(test, scores)
    y_orig = test["kev_label"].to_numpy()
    defs, days_from_pub, days_from_scoring = variants(test)

    comp_rows, boot_rows = [], []
    for name, (rule, rows, label) in defs.items():
        y = label[rows].astype(int)
        print(f"\n{name}: {rule}\n  cohort {rows.sum():,} CVEs, positives {y.sum()} "
              f"(original label on the same rows: {y_orig[rows].sum()})")
        for model, _ in MODELS:
            s = scores[model][rows]
            m, mo = metrics(y, s), metrics(y_orig[rows], s)
            comp_rows.append({"variant": name, "rule": rule, "model": model, "n": m["n"],
                              "positives": m["positives"], "pr_auc": m["pr_auc"], "roc_auc": m["roc_auc"],
                              "original_label_positives_same_rows": mo["positives"],
                              "original_label_pr_auc_same_rows": mo["pr_auc"],
                              "original_label_roc_auc_same_rows": mo["roc_auc"]})
        for r in paired_bootstrap(y, {m: scores[m][rows] for m, _ in MODELS}):
            boot_rows.append({"variant": name, **r, "cohort_n": int(rows.sum()), "cohort_positives": int(y.sum())})
        print(f"  bootstrap done")

    # KEV positives listed on or before their EPSS scoring date (whole test split).
    pos = y_orig == 1
    early_scoring = int(((days_from_scoring <= 0) & pos).sum())
    early_pub = int(((days_from_pub <= 0) & pos).sum())
    for rule, count in (("test-split KEV positives listed on or before their EPSS scoring date", early_scoring),
                        ("test-split KEV positives listed on or before NVD publication", early_pub)):
        comp_rows.append({"variant": "early_listing", "rule": rule, "model": "", "n": int(pos.sum()),
                          "positives": count, "share": count / pos.sum()})
    print(f"\nKEV positives listed on or before EPSS scoring date: {early_scoring} of {pos.sum()} "
          f"({early_scoring / pos.sum():.1%}); on or before NVD publication: {early_pub}")

    comp = pd.DataFrame(comp_rows)
    comp["kev_snapshot"] = "2026.07.24"
    comp.to_csv(COMPARISON_PATH, index=False)
    boot = pd.DataFrame(boot_rows)
    boot["n_resamples"], boot["seed"] = N_RESAMPLES, SEED
    boot.to_csv(BOOTSTRAP_PATH, index=False)

    pd.set_option("display.width", 220)
    for name in defs:
        c = comp[comp["variant"] == name]
        print(f"\n{name}\n" + c[["model", "n", "positives", "pr_auc", "roc_auc", "original_label_pr_auc_same_rows"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        b = boot[(boot["variant"] == name) & (boot["type"] == "paired difference")]
        print(b[["quantity", "pr_auc", "ci_lower_95", "ci_upper_95", "excludes_zero"]]
              .to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"saved {COMPARISON_PATH}\nsaved {BOOTSTRAP_PATH}")


if __name__ == "__main__":
    main()
