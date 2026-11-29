"""Train/evaluate baselines and the multi-factor XGBoost model on features.parquet.

Baselines (no training, just rank the existing column as a risk score):
    - CVSS-only:  cvss_base_score
    - EPSS-only:  epss_score
Both are scored with ROC-AUC / PR-AUC against kev_label on validation and test.

Full model: XGBoost trained on CVSS subscores + cvss_version + cwe_id + EPSS +
vulnerability age + the three simulated contextual factors.

Resampling note: SMOTE was considered for the training split but dropped.
SMOTE's k-NN interpolation requires fully numeric, non-missing input, and
64% of the training split's KEV-positive rows have NaN EPSS (pre-2021 CVEs,
predating EPSS's launch - see the historical-EPSS leakage fix). Imputing to
make SMOTE work would contradict the pipeline's no-imputation policy, so
class imbalance is instead handled via XGBoost's native scale_pos_weight,
which needs no changes to the data at all. Validation and test are never
resampled or reweighted - they reflect true class balance.

Categorical encoding: XGBoost's native categorical support is used
(tree_method="hist", enable_categorical=True) rather than one-hot/ordinal
encoding. cwe_id alone has ~200+ distinct categories; one-hot encoding it
would blow up dimensionality for no benefit, since tree-based native
categorical splits handle high-cardinality categoricals directly. Categorical
columns are already stored as pandas `category` dtype in features.parquet.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from mlflow_utils import log_run

RANDOM_SEED = 42
FEATURES_PATH = config.PROCESSED_DIR / "features.parquet"
MODEL_PATH = config.ROOT_DIR / "models" / "xgboost_v1.model"
RESULTS_PATH = config.ROOT_DIR / "results" / "baseline_comparison.csv"
DECISION_THRESHOLD = 0.5

TARGET_COL = "kev_label"

# "All CVSS subscores" is interpreted as every CVSS metric field except
# cvss_base_severity, which is dropped as a redundant categorical restatement
# of cvss_base_score (near-perfectly correlated, adds no information).
NUMERIC_FEATURES = [
    "cvss_base_score",
    "cvss_exploitability_score",
    "cvss_impact_score",
    "epss_score",
    "epss_percentile",
    "vulnerability_age_days",
]
CATEGORICAL_FEATURES = [
    "cvss_version",
    "attack_vector",
    "attack_complexity",
    "privileges_required",
    "user_interaction",
    "scope",
    "confidentiality_impact",
    "integrity_impact",
    "availability_impact",
    "cwe_id",
    "system_criticality",
    "internet_exposure",
    "firewall_depth",
]
MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def load_data():
    df = pd.read_parquet(FEATURES_PATH)
    for col in CATEGORICAL_FEATURES:
        if df[col].dtype.name != "category":
            df[col] = df[col].astype("category")
    return df


def prepare_xy(df, split_label):
    sub = df[df["split"] == split_label]
    X = sub[MODEL_FEATURES]
    y = sub[TARGET_COL]
    return X, y


# --- Baselines -----------------------------------------------------------------

def evaluate_baseline(df, score_col, split_label):
    sub = df[df["split"] == split_label][[score_col, TARGET_COL]].dropna(subset=[score_col])
    n_dropped = (df["split"] == split_label).sum() - len(sub)

    roc_auc = roc_auc_score(sub[TARGET_COL], sub[score_col])
    pr_auc = average_precision_score(sub[TARGET_COL], sub[score_col])

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "n_rows": len(sub),
        "n_dropped_missing": n_dropped,
    }


def run_baselines(df):
    results = {}
    for name, col in (("CVSS-only", "cvss_base_score"), ("EPSS-only", "epss_score")):
        for split_label in ("validation", "test"):
            metrics = evaluate_baseline(df, col, split_label)
            results[(name, split_label)] = metrics
            note = f" ({metrics['n_dropped_missing']} rows dropped, missing {col})" if metrics["n_dropped_missing"] else ""
            print(
                f"  {name:<10} | {split_label:<10} | ROC-AUC={metrics['roc_auc']:.4f} "
                f"PR-AUC={metrics['pr_auc']:.4f}{note}"
            )
    return results


# --- XGBoost multi-factor model -------------------------------------------------

def train_xgboost(df):
    X_train, y_train = prepare_xy(df, "train")

    n_pos = int(y_train.sum())
    n_neg = int((y_train == 0).sum())
    scale_pos_weight = n_neg / n_pos
    print(f"  train rows: {len(y_train)} ({n_pos} positive, {n_neg} negative)")
    print(f"  scale_pos_weight = {n_neg}/{n_pos} = {scale_pos_weight:.2f}")

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=1,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=True,
        scale_pos_weight=scale_pos_weight,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, df, split_label):
    X, y = prepare_xy(df, split_label)
    proba = model.predict_proba(X)[:, 1]
    preds = (proba >= DECISION_THRESHOLD).astype(int)

    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "precision": precision_score(y, preds, zero_division=0),
        "recall": recall_score(y, preds, zero_division=0),
        "f1": f1_score(y, preds, zero_division=0),
        "n_rows": len(y),
    }


def build_comparison_table(baseline_results, model_results):
    rows = []
    for (name, split_label), m in baseline_results.items():
        rows.append({
            "model": name,
            "split": split_label,
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "precision@0.5": np.nan,
            "recall@0.5": np.nan,
            "f1@0.5": np.nan,
            "n_rows": m["n_rows"],
        })
    for split_label, m in model_results.items():
        rows.append({
            "model": "XGBoost multi-factor",
            "split": split_label,
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "precision@0.5": m["precision"],
            "recall@0.5": m["recall"],
            "f1@0.5": m["f1"],
            "n_rows": m["n_rows"],
        })
    table = pd.DataFrame(rows)
    table = table.sort_values(["split", "model"]).reset_index(drop=True)
    return table


def main():
    print(f"Loading {FEATURES_PATH} ...")
    df = load_data()
    print(f"  rows: {len(df)}")

    print("\n" + "=" * 70)
    print("BASELINES (CVSS-only, EPSS-only)")
    print("=" * 70)
    baseline_results = run_baselines(df)

    print("\n" + "=" * 70)
    print("XGBOOST MULTI-FACTOR MODEL")
    print("=" * 70)
    print(f"  features ({len(MODEL_FEATURES)}): {MODEL_FEATURES}")
    model = train_xgboost(df)

    model_results = {}
    for split_label in ("validation", "test"):
        metrics = evaluate_model(model, df, split_label)
        model_results[split_label] = metrics
        print(
            f"  {split_label:<10} | ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}"
        )

    comparison = build_comparison_table(baseline_results, model_results)

    print("\n" + "=" * 70)
    print("COMPARISON TABLE")
    print("=" * 70)
    print(comparison.to_string(index=False))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"\nSaved model to {MODEL_PATH}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(RESULTS_PATH, index=False)
    print(f"Saved comparison table to {RESULTS_PATH}")

    for name, col in (("CVSS-only", "cvss_base_score"), ("EPSS-only", "epss_score")):
        log_run(
            run_name=name,
            params={"type": "heuristic baseline, no training", "score_col": col},
            metrics={
                f"{split}_{metric}": baseline_results[(name, split)][metric]
                for split in ("validation", "test") for metric in ("roc_auc", "pr_auc")
            },
            tags={"model_family": "baseline"},
        )

    y_train = prepare_xy(df, "train")[1]
    scale_pos_weight = (y_train == 0).sum() / y_train.sum()
    log_run(
        run_name="XGBoost multi-factor",
        params={
            "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.8,
            "colsample_bytree": 0.8, "min_child_weight": 1, "scale_pos_weight": scale_pos_weight,
            "tree_method": "hist", "enable_categorical": True, "cwe_encoding": "native (ungrouped)",
        },
        metrics={
            **{f"{split}_{m}": model_results[split][m] for split in ("validation", "test") for m in ("roc_auc", "pr_auc")},
            **{f"{split}_{m}_at_0.5": model_results[split][m2] for split in ("validation", "test")
               for m, m2 in (("precision", "precision"), ("recall", "recall"), ("f1", "f1"))},
        },
        tags={"model_family": "xgboost", "version": "v1"},
    )


if __name__ == "__main__":
    main()
