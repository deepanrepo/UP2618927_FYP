"""Compute and persist the analyses referenced in the dissertation results
summary that previously only existed as terminal output (F2-optimal
threshold metrics, the EPSS-only matched-recall comparison, and the SHAP
named-CVE / top-test-positive driver values), so
the dissertation can cite numbers pulled from a
committed file rather than transcribed from memory.

Output:
    results/threshold_analysis.csv
    results/matched_recall_comparison.csv
    results/shap_validation_numbers.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.metrics import (
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import load_data
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH, add_grouped_cwe

RESULTS_DIR = config.ROOT_DIR / "results"

NAMED_NO_EPSS_CVES = ["CVE-2017-0144", "CVE-2020-1472", "CVE-2019-0708"]
NAMED_WITH_EPSS_CVES = ["CVE-2021-44228", "CVE-2021-34527"]
CVE_LABELS = {
    "CVE-2017-0144": "EternalBlue",
    "CVE-2020-1472": "Zerologon",
    "CVE-2019-0708": "BlueKeep",
    "CVE-2021-44228": "Log4Shell",
    "CVE-2021-34527": "PrintNightmare",
}


def f_beta(precision, recall, beta=2.0):
    denom = (beta ** 2) * precision + recall
    return np.where(denom == 0, 0.0, (1 + beta ** 2) * precision * recall / denom)


def metrics_at_threshold(y_true, proba, threshold):
    preds = (proba >= threshold).astype(int)
    p = precision_score(y_true, preds, zero_division=0)
    r = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    f2 = f_beta(np.array(p), np.array(r), beta=2.0).item()
    return p, r, f1, f2


def main():
    model = xgb.XGBClassifier()
    model.load_model(str(V3_MODEL_PATH))
    df = load_data()
    df = add_grouped_cwe(df)

    X_val = df[df["split"] == "validation"][MODEL_FEATURES_V3]
    y_val = df[df["split"] == "validation"]["kev_label"]
    X_test = df[df["split"] == "test"][MODEL_FEATURES_V3]
    y_test = df[df["split"] == "test"]["kev_label"]

    proba_val = model.predict_proba(X_val)[:, 1]
    proba_test = model.predict_proba(X_test)[:, 1]

    # --- 1. F2-optimal threshold ------------------------------------------------
    precisions, recalls, thresholds = precision_recall_curve(y_val, proba_val)
    f2_scores = f_beta(precisions[:-1], recalls[:-1], beta=2.0)
    best_idx = np.argmax(f2_scores)
    best_threshold = float(thresholds[best_idx])

    rows = []
    for split_label, y_true, proba in (("validation", y_val, proba_val), ("test", y_test, proba_test)):
        p, r, f1, f2 = metrics_at_threshold(y_true, proba, best_threshold)
        rows.append({"split": split_label, "threshold": best_threshold, "precision": p, "recall": r, "f1": f1, "f2": f2})
    threshold_df = pd.DataFrame(rows)
    threshold_path = RESULTS_DIR / "threshold_analysis.csv"
    threshold_df.to_csv(threshold_path, index=False)
    print(f"saved {threshold_path}")
    print(threshold_df.to_string(index=False))

    # --- 2. Matched-recall comparison (test split) -------------------------------
    test_df = df[df["split"] == "test"]
    v3_recall = threshold_df.loc[threshold_df["split"] == "test", "recall"].iloc[0]
    v3_precision = threshold_df.loc[threshold_df["split"] == "test", "precision"].iloc[0]

    epss_sub = test_df[["epss_score", "kev_label"]].dropna(subset=["epss_score"])
    p_curve, r_curve, t_curve = precision_recall_curve(epss_sub["kev_label"], epss_sub["epss_score"])
    diffs = np.abs(r_curve[:-1] - v3_recall)
    best_idx2 = int(np.argmin(diffs))
    epss_precision = float(p_curve[best_idx2])
    epss_recall = float(r_curve[best_idx2])
    epss_threshold = float(t_curve[best_idx2])

    matched_df = pd.DataFrame([
        {"model": "XGBoost v3 (F2-optimal threshold)", "threshold": best_threshold, "recall": v3_recall, "precision": v3_precision},
        {"model": "EPSS-only (matched to v3 recall)", "threshold": epss_threshold, "recall": epss_recall, "precision": epss_precision},
    ])
    matched_df["precision_ratio_vs_v3"] = matched_df["precision"] / v3_precision
    matched_path = RESULTS_DIR / "matched_recall_comparison.csv"
    matched_df.to_csv(matched_path, index=False)
    print(f"\nsaved {matched_path}")
    print(matched_df.to_string(index=False))

    # --- 3. SHAP driver values for named + top-test-positive CVEs ----------------
    explainer = shap.TreeExplainer(model)
    shap_rows = []

    for cve_id in NAMED_NO_EPSS_CVES + NAMED_WITH_EPSS_CVES:
        row = df[df["cve_id"] == cve_id]
        if row.empty:
            continue
        X_row = row[MODEL_FEATURES_V3]
        proba = float(model.predict_proba(X_row)[0, 1])
        sv = explainer(X_row)
        vals = sv.values[0]
        order = sorted(range(len(vals)), key=lambda i: abs(vals[i]), reverse=True)[:5]
        for rank, i in enumerate(order, start=1):
            shap_rows.append({
                "group": "named_train_split", "cve_id": cve_id, "common_name": CVE_LABELS.get(cve_id, ""),
                "predicted_proba": proba, "kev_label": int(row["kev_label"].iloc[0]),
                "driver_rank": rank, "feature": MODEL_FEATURES_V3[i], "shap_value": round(float(vals[i]), 4),
            })

    test_pos = df[(df["split"] == "test") & (df["kev_label"] == 1)]
    X_test_pos = test_pos[MODEL_FEATURES_V3]
    proba_test_pos = model.predict_proba(X_test_pos)[:, 1]
    test_pos = test_pos.assign(predicted_proba=proba_test_pos)
    top3 = test_pos.sort_values("predicted_proba", ascending=False).head(3)

    for _, row in top3.iterrows():
        cve_id = row["cve_id"]
        X_row = row[MODEL_FEATURES_V3].to_frame().T.astype(X_test_pos.dtypes.to_dict())
        proba = float(row["predicted_proba"])
        sv = explainer(X_row)
        vals = sv.values[0]
        order = sorted(range(len(vals)), key=lambda i: abs(vals[i]), reverse=True)[:5]
        for rank, i in enumerate(order, start=1):
            shap_rows.append({
                "group": "test_top3_true_positive", "cve_id": cve_id, "common_name": "",
                "predicted_proba": proba, "kev_label": 1,
                "driver_rank": rank, "feature": MODEL_FEATURES_V3[i], "shap_value": round(float(vals[i]), 4),
            })

    shap_df = pd.DataFrame(shap_rows)
    shap_path = RESULTS_DIR / "shap_validation_numbers.csv"
    shap_df.to_csv(shap_path, index=False)
    print(f"\nsaved {shap_path}")


if __name__ == "__main__":
    main()
