"""95% bootstrap confidence intervals for test PR-AUC (average precision) for
five models, and for three paired differences between them.

Scores come from existing project code (export_evaluation_curves.test_scores):
EPSS-only and CVSS-only use the raw column, XGBoost v3 the saved model,
scoring v2 compute_risk_score(WEIGHTS_V2), and Logistic Regression is refit
exactly as in train_sklearn_baselines.py.

Method: 1,000 resamples of the 88,119 test rows, drawn with replacement
separately within KEV-positive and KEV-negative rows (so every resample keeps
the test split's class counts), seed 42. Every model is scored on the same
resampled rows, so the differences are paired. EPSS-only and CVSS-only drop
rows with a missing score inside each resample, as their reported PR-AUC does
(train_baselines_and_model.evaluate_baseline). Intervals are the 2.5th and
97.5th percentiles of the 1,000 resampled values. Each point estimate is
checked against results/baseline_comparison.csv.

    python src/bootstrap_pr_auc.py

Output: results/bootstrap_pr_auc.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from export_evaluation_curves import test_scores
from train_baselines_and_model import RESULTS_PATH, load_data
from train_v3_grouped_cwe import add_grouped_cwe

OUT_PATH = config.ROOT_DIR / "results" / "bootstrap_pr_auc.csv"
N_RESAMPLES = 1000
SEED = 42

# (label, row in results/baseline_comparison.csv)
MODELS = [
    ("EPSS-only", "EPSS-only"),
    ("Logistic Regression", "Logistic Regression"),
    ("XGBoost v3", "XGBoost multi-factor (v3 grouped-CWE)"),
    ("Scoring v2", "Multi-factor scoring algorithm (v2 evidence-informed)"),
    ("CVSS-only", "CVSS-only"),
]
DIFFERENCES = [
    ("EPSS-only", "XGBoost v3"),
    ("EPSS-only", "Logistic Regression"),
    ("Logistic Regression", "XGBoost v3"),
]


def full_length_scores(df):
    """y and one score array per model, all aligned to the test rows; NaN
    where a baseline has no score."""
    test = df[df["split"] == "test"]
    y = test["kev_label"].to_numpy()
    computed = test_scores(df)
    scores = {"EPSS-only": test["epss_score"].to_numpy(dtype=float),
              "CVSS-only": test["cvss_base_score"].to_numpy(dtype=float)}
    for label, key in MODELS:
        if label in scores:
            continue
        y_model, s = computed[key]
        assert len(s) == len(y) and np.array_equal(y_model, y), key
        scores[label] = np.asarray(s, dtype=float)
    return y, scores


def pr_auc(y, s):
    keep = ~np.isnan(s)
    return average_precision_score(y[keep], s[keep])


def main():
    df = add_grouped_cwe(load_data())
    reported = pd.read_csv(RESULTS_PATH).query("split == 'test'").set_index("model")["pr_auc"]
    y, scores = full_length_scores(df)

    point = {label: pr_auc(y, scores[label]) for label, _ in MODELS}
    for label, key in MODELS:
        print(f"  {label:<20} PR-AUC {point[label]:.6f}  reported {reported[key]:.6f}")
        assert abs(point[label] - reported[key]) < 1e-9, label

    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = {label: np.empty(N_RESAMPLES) for label, _ in MODELS}
    for b in range(N_RESAMPLES):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        yb = y[idx]
        for label, _ in MODELS:
            boot[label][b] = pr_auc(yb, scores[label][idx])
        if (b + 1) % 100 == 0:
            print(f"  resample {b + 1}/{N_RESAMPLES}")

    rows = []
    for label, key in MODELS:
        lo, hi = np.percentile(boot[label], [2.5, 97.5])
        rows.append({"quantity": label, "type": "model", "point_estimate": point[label],
                     "ci_lower_95": lo, "ci_upper_95": hi, "excludes_zero": "",
                     "source_of_point_estimate": f"baseline_comparison.csv: {key}"})
    for a, b in DIFFERENCES:
        diff = boot[a] - boot[b]
        lo, hi = np.percentile(diff, [2.5, 97.5])
        rows.append({"quantity": f"{a} minus {b}", "type": "paired difference",
                     "point_estimate": point[a] - point[b], "ci_lower_95": lo, "ci_upper_95": hi,
                     "excludes_zero": bool(lo > 0 or hi < 0),
                     "source_of_point_estimate": "difference of the two model rows above"})
    out = pd.DataFrame(rows)
    out["n_resamples"] = N_RESAMPLES
    out["seed"] = SEED
    out["n_test_rows"] = len(y)
    out["n_test_kev_positive"] = int(y.sum())
    out.to_csv(OUT_PATH, index=False)
    print(out[["quantity", "point_estimate", "ci_lower_95", "ci_upper_95", "excludes_zero"]]
          .to_string(index=False))
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
