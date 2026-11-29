"""Re-run Random Forest with class_weight='balanced'.

The original Random Forest baseline (train_sklearn_baselines.py) used
class_weight=None to match XGBoost v3's winning scale_pos_weight=1.0 (no
reweighting) for a like-for-like comparison. But RF doesn't handle imbalance
the way XGBoost's boosting does - each tree in a random forest is grown
independently on a bootstrap sample and votes are simply averaged, so without
reweighting, minority-class signal can get lost in individual trees long
before the ensemble ever sees it. class_weight='balanced' reweights samples
inversely proportional to class frequency during each tree's split-finding,
which is RF's native mechanism for imbalance - so this is a fairer test of
RF's ceiling than reusing XGBoost's setting. Kept as a SEPARATE row from the
original class_weight=None RF result, not a replacement.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import RESULTS_PATH, load_data
from train_sklearn_baselines import build_sklearn_matrix, evaluate, split_xy
from train_v3_grouped_cwe import add_grouped_cwe
from mlflow_utils import log_run

RANDOM_SEED = 42


def main():
    print("Loading features and building grouped cwe_id ...")
    df = load_data()
    df = add_grouped_cwe(df)

    print("Building imputed/encoded feature matrix ...")
    X_raw, train_mask = build_sklearn_matrix(df)

    X_train, y_train = split_xy(X_raw, df, train_mask, "train")

    print("\n" + "=" * 70)
    print("RANDOM FOREST (class_weight='balanced')")
    print("=" * 70)
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    new_rows = []
    mlflow_metrics = {}
    for split_label in ("validation", "test"):
        X_split, y_split = split_xy(X_raw, df, train_mask, split_label)
        metrics = evaluate(rf, X_split, y_split)
        print(f"  {split_label:<10} | ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f}")
        new_rows.append({
            "model": "Random Forest (class_weight=balanced)",
            "split": split_label,
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "precision@0.5": np.nan,
            "recall@0.5": np.nan,
            "f1@0.5": np.nan,
            "n_rows": metrics["n_rows"],
        })
        mlflow_metrics[f"{split_label}_roc_auc"] = metrics["roc_auc"]
        mlflow_metrics[f"{split_label}_pr_auc"] = metrics["pr_auc"]

    existing = pd.read_csv(RESULTS_PATH)
    updated = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    updated = updated.sort_values(["split", "model"]).reset_index(drop=True)

    print("\n" + "=" * 70)
    print("UPDATED COMPARISON TABLE")
    print("=" * 70)
    print(updated.to_string(index=False))

    updated.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved updated comparison table to {RESULTS_PATH}")

    log_run(
        run_name="Random Forest (class_weight=balanced)",
        params={"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "class_weight": "balanced"},
        metrics=mlflow_metrics,
        tags={"model_family": "sklearn"},
    )


if __name__ == "__main__":
    main()
