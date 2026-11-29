"""ROC and precision-recall curve points on the test split for the five models
on the prototype's Evaluation page, so the page draws curves from a results
file rather than recomputing them per request.

Scores come from existing project code only:
    EPSS-only, CVSS-only      the raw column, rows with a missing score dropped
                              (as train_baselines_and_model.evaluate_baseline)
    XGBoost v3                the saved model, models/xgboost_v3_grouped_cwe.model
    Scoring algorithm v2      scoring_algorithm.compute_risk_score(WEIGHTS_V2)
    Logistic Regression       no saved model exists, so it is refit exactly as
                              train_sklearn_baselines.py does (same matrix,
                              scaler, settings and seed)

The PR curve keeps only the points where recall changes (plus the end
points); average precision depends on nothing else, so the stored curve's
area equals sklearn's average_precision_score. The ROC curve uses
roc_curve(drop_intermediate=True), whose trapezoid area equals roc_auc_score.
Each model's areas, computed from the stored points, are written next to the
values in results/baseline_comparison.csv; the script fails if any pair
differs at 4 decimal places.

    python src/export_evaluation_curves.py

Output: results/evaluation_curves.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from scoring_algorithm import WEIGHTS_V2, compute_risk_score
from train_baselines_and_model import RESULTS_PATH, load_data
from train_sklearn_baselines import RANDOM_SEED, build_sklearn_matrix, split_xy
from train_v3_grouped_cwe import V3_MODEL_PATH, add_grouped_cwe, prepare_xy_v3

OUT_PATH = config.ROOT_DIR / "results" / "evaluation_curves.json"

# (row in results/baseline_comparison.csv, label on the page)
MODELS = [
    ("EPSS-only", "EPSS-only"),
    ("Logistic Regression", "Logistic Regression"),
    ("XGBoost multi-factor (v3 grouped-CWE)", "XGBoost v3"),
    ("Multi-factor scoring algorithm (v2 evidence-informed)", "Scoring algorithm v2"),
    ("CVSS-only", "CVSS-only"),
]


def test_scores(df):
    """{model: (y_true, score)} on the test split."""
    test = df[df["split"] == "test"]
    scores = {}
    for name, col in (("EPSS-only", "epss_score"), ("CVSS-only", "cvss_base_score")):
        sub = test[[col, "kev_label"]].dropna(subset=[col])
        scores[name] = (sub["kev_label"].to_numpy(), sub[col].to_numpy())

    v3 = xgb.XGBClassifier()
    v3.load_model(str(V3_MODEL_PATH))
    X, y = prepare_xy_v3(df, "test")
    scores["XGBoost multi-factor (v3 grouped-CWE)"] = (y.to_numpy(), v3.predict_proba(X)[:, 1])

    risk = compute_risk_score(df, weights=WEIGHTS_V2)
    scores["Multi-factor scoring algorithm (v2 evidence-informed)"] = (
        test["kev_label"].to_numpy(), risk.loc[test.index].to_numpy())

    X_raw, train_mask = build_sklearn_matrix(df)
    scaler = StandardScaler().fit(X_raw.loc[train_mask])
    X_scaled = pd.DataFrame(scaler.transform(X_raw), columns=X_raw.columns, index=X_raw.index)
    X_train, y_train = split_xy(X_scaled, df, train_mask, "train")
    lr = LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_SEED)
    lr.fit(X_train, y_train)
    X_test, y_test = split_xy(X_scaled, df, train_mask, "test")
    scores["Logistic Regression"] = (y_test.to_numpy(), lr.predict_proba(X_test)[:, 1])
    return scores


def pr_points(y, s):
    precision, recall, _ = precision_recall_curve(y, s)
    # Recall runs from 1 down to 0. Average precision takes, for each recall
    # step, the precision at the last point before recall drops, so keep that
    # point of every run of equal recall (and the first point, for the plot).
    keep = np.r_[recall[:-1] != recall[1:], True]
    keep[0] = True
    return recall[keep], precision[keep]


def pr_area(recall, precision):
    """Average precision from curve points: sum of (R_n - R_{n-1}) * P_n."""
    return float(-np.sum(np.diff(recall) * precision[:-1]))


def roc_area(fpr, tpr):
    return float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def main():
    df = add_grouped_cwe(load_data())
    reported = pd.read_csv(RESULTS_PATH).query("split == 'test'").set_index("model")
    scores = test_scores(df)

    out = {"split": "test", "source_of_reported_auc": "results/baseline_comparison.csv", "models": []}
    for key, label in MODELS:
        y, s = scores[key]
        fpr, tpr, _ = roc_curve(y, s, drop_intermediate=True)
        recall, precision = pr_points(y, s)
        roc_auc, pr_auc = roc_area(fpr, tpr), pr_area(recall, precision)
        rep_roc, rep_pr = float(reported.loc[key, "roc_auc"]), float(reported.loc[key, "pr_auc"])
        print(f"  {label:<22} n={len(y):>6}  ROC-AUC curve {roc_auc:.6f} reported {rep_roc:.6f} | "
              f"PR-AUC curve {pr_auc:.6f} reported {rep_pr:.6f} | points roc {len(fpr)} pr {len(recall)}")
        assert round(roc_auc, 4) == round(rep_roc, 4) and round(pr_auc, 4) == round(rep_pr, 4), key
        out["models"].append({
            "key": key, "label": label, "n_rows": int(len(y)), "kev_positive": int(y.sum()),
            "roc_auc_from_curve": roc_auc, "pr_auc_from_curve": pr_auc,
            "roc_auc_reported": rep_roc, "pr_auc_reported": rep_pr,
            "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "pr": {"recall": recall.tolist(), "precision": precision.tolist()},
        })

    OUT_PATH.write_text(json.dumps(out), encoding="utf-8")
    print(f"saved {OUT_PATH} ({OUT_PATH.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
