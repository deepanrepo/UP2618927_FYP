"""Logistic Regression and Random Forest baselines, on the same features,
temporal split, and imbalance-handling approach as XGBoost v3 (grouped CWE).

"Same scale_pos_weight approach as v3": v3's hyperparameter search found
scale_pos_weight=1.0 (i.e. no reweighting) to be PR-AUC-optimal on the
validation split - so for a fair like-for-like comparison, both baselines
here also use no class reweighting (class_weight=None), matching what v3
actually ended up using rather than a generic "balanced" default.

Feature handling - this differs from XGBoost's native handling, and is
necessary because neither LogisticRegression nor RandomForestClassifier in
scikit-learn accept NaN or raw categorical strings as input:
    - Categorical features (cvss_version, attack_vector, ..., cwe_id_grouped,
      system_criticality, internet_exposure, firewall_depth): one-hot encoded
      with dummy_na=True, so a missing category becomes its own explicit
      "is missing" indicator column rather than being imputed to some other
      category or dropped.
    - Numeric features (cvss_base_score, cvss_exploitability_score,
      cvss_impact_score, epss_score, epss_percentile, vulnerability_age_days):
      median-imputed (median computed on the TRAIN split only, applied to
      validation/test - no leakage), WITH an accompanying "*_was_missing"
      0/1 indicator column added for each, so the fact that a value was
      missing remains visible to the model as its own signal rather than
      being silently absorbed into the median.
    - Logistic Regression additionally gets StandardScaler-scaled input
      (fit on train only); Random Forest uses the same imputed/encoded
      matrix unscaled, since tree splits are scale-invariant.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import NUMERIC_FEATURES, RESULTS_PATH, load_data
from train_v3_grouped_cwe import CATEGORICAL_FEATURES, add_grouped_cwe
from mlflow_utils import log_run

RANDOM_SEED = 42

CATEGORICAL_FEATURES_V3 = [
    "cwe_id_grouped" if c == "cwe_id" else c for c in CATEGORICAL_FEATURES
]


def build_sklearn_matrix(df):
    """Impute (train-fit) + one-hot encode into a single numeric matrix.
    Returns (X_raw, train_mask) - X_raw is unscaled/imputed/encoded."""
    train_mask = (df["split"] == "train").to_numpy()

    numeric = df[NUMERIC_FEATURES].copy()
    was_missing = numeric.isna().astype(int).add_suffix("_was_missing")
    train_medians = numeric.loc[train_mask].median()
    numeric_imputed = numeric.fillna(train_medians)

    categorical = df[CATEGORICAL_FEATURES_V3].astype(object)
    dummies = pd.get_dummies(categorical, dummy_na=True)

    X_raw = pd.concat([numeric_imputed, was_missing, dummies], axis=1)
    return X_raw, train_mask


def split_xy(X, df, train_mask, split_label):
    if split_label == "train":
        mask = train_mask
    else:
        mask = (df["split"] == split_label).to_numpy()
    return X.loc[mask], df.loc[mask, "kev_label"]


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "n_rows": len(y),
    }


def main():
    print("Loading features and building grouped cwe_id ...")
    df = load_data()
    df = add_grouped_cwe(df)

    print("Building imputed/encoded feature matrix (for LR + RF) ...")
    X_raw, train_mask = build_sklearn_matrix(df)
    print(f"  matrix shape: {X_raw.shape} ({X_raw.shape[1]} columns after encoding)")

    scaler = StandardScaler().fit(X_raw.loc[train_mask])
    X_scaled = pd.DataFrame(scaler.transform(X_raw), columns=X_raw.columns, index=X_raw.index)

    X_train_raw, y_train = split_xy(X_raw, df, train_mask, "train")
    X_train_scaled, _ = split_xy(X_scaled, df, train_mask, "train")

    print("\n" + "=" * 70)
    print("LOGISTIC REGRESSION")
    print("=" * 70)
    lr = LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_SEED)
    lr.fit(X_train_scaled, y_train)

    print("\n" + "=" * 70)
    print("RANDOM FOREST")
    print("=" * 70)
    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        class_weight=None,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    rf.fit(X_train_raw, y_train)

    new_rows = []
    mlflow_metrics = {"Logistic Regression": {}, "Random Forest": {}}
    for name, model, X_full in (("Logistic Regression", lr, X_scaled), ("Random Forest", rf, X_raw)):
        for split_label in ("validation", "test"):
            X_split, y_split = split_xy(X_full, df, train_mask, split_label)
            metrics = evaluate(model, X_split, y_split)
            print(
                f"  {name:<20} | {split_label:<10} | ROC-AUC={metrics['roc_auc']:.4f} "
                f"PR-AUC={metrics['pr_auc']:.4f}"
            )
            new_rows.append({
                "model": name,
                "split": split_label,
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "precision@0.5": np.nan,
                "recall@0.5": np.nan,
                "f1@0.5": np.nan,
                "n_rows": metrics["n_rows"],
            })
            mlflow_metrics[name][f"{split_label}_roc_auc"] = metrics["roc_auc"]
            mlflow_metrics[name][f"{split_label}_pr_auc"] = metrics["pr_auc"]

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
        run_name="Logistic Regression",
        params={"max_iter": 2000, "class_weight": None,
                "feature_encoding": "one-hot (dummy_na) categoricals + median-impute-with-missing-indicator numeric + StandardScaler"},
        metrics=mlflow_metrics["Logistic Regression"],
        tags={"model_family": "sklearn"},
    )
    log_run(
        run_name="Random Forest",
        params={"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "class_weight": None},
        metrics=mlflow_metrics["Random Forest"],
        tags={"model_family": "sklearn"},
    )


if __name__ == "__main__":
    main()
