"""Find the F2-optimal decision threshold (recall weighted 2x precision - missing
a real exploited vulnerability is worse than a false alarm) on the validation
split's precision-recall curve, using the current best model (v3, grouped-CWE),
then report precision/recall/F1/F2 at that threshold on both validation and test.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import load_data, prepare_xy
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH, add_grouped_cwe


def f_beta(precision, recall, beta=2.0):
    denom = (beta ** 2) * precision + recall
    return np.where(denom == 0, 0.0, (1 + beta ** 2) * precision * recall / denom)


def metrics_at_threshold(y_true, proba, threshold):
    preds = (proba >= threshold).astype(int)
    p = precision_score(y_true, preds, zero_division=0)
    r = recall_score(y_true, preds, zero_division=0)
    f1 = f1_score(y_true, preds, zero_division=0)
    f2 = f_beta(np.array(p), np.array(r), beta=2.0).item()
    return {"precision": p, "recall": r, "f1": f1, "f2": f2}


def main():
    print(f"Loading v3 model from {V3_MODEL_PATH} ...")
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

    precisions, recalls, thresholds = precision_recall_curve(y_val, proba_val)
    # precision_recall_curve returns len(thresholds) = len(precisions) - 1
    f2_scores = f_beta(precisions[:-1], recalls[:-1], beta=2.0)
    best_idx = np.argmax(f2_scores)
    best_threshold = thresholds[best_idx]

    print(f"\nF2-optimal threshold (from validation PR curve): {best_threshold:.6f}")
    print(f"  (validation precision={precisions[best_idx]:.4f}, recall={recalls[best_idx]:.4f}, "
          f"F2={f2_scores[best_idx]:.4f} at this exact curve point)")

    print("\n" + "=" * 70)
    print(f"METRICS AT F2-OPTIMAL THRESHOLD ({best_threshold:.6f})")
    print("=" * 70)
    for split_label, y_true, proba in (("validation", y_val, proba_val), ("test", y_test, proba_test)):
        m = metrics_at_threshold(y_true, proba, best_threshold)
        print(f"  {split_label:<10} | precision={m['precision']:.4f} recall={m['recall']:.4f} "
              f"F1={m['f1']:.4f} F2={m['f2']:.4f}")

    # For comparison, also show what 0.5 gave (degenerate, all-zero).
    print("\nFor reference, at threshold=0.5 (the default used earlier):")
    for split_label, y_true, proba in (("validation", y_val, proba_val), ("test", y_test, proba_test)):
        m = metrics_at_threshold(y_true, proba, 0.5)
        print(f"  {split_label:<10} | precision={m['precision']:.4f} recall={m['recall']:.4f} "
              f"F1={m['f1']:.4f} F2={m['f2']:.4f}")


if __name__ == "__main__":
    main()
