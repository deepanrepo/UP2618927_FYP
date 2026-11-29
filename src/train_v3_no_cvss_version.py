"""v3 without cvss_version: same tuned hyperparameters, same seed, same
grouped-CWE encoding as train_v3_grouped_cwe.py, with cvss_version removed.

Motivation (leakage check): NVD data is fetched as it stands today, not as it
stood at publication. Older CVEs that NVD later re-analysed - which KEV
addition tends to trigger - carry a CVSS 3.1 vector even when published before
CVSS 3.1 existed (June 2019). In the train split, CVSS 3.0 rows have 1 KEV+ in
41,208 while 3.1 rows have 834 in 77,013, so cvss_version may act as a proxy
for "re-analysed after the fact" rather than a property knowable at publish
time.

Writes new outputs only - never overwrites the v3 model or
results/baseline_comparison.csv:
    models/xgboost_v3_no_cvss_version.model
    results/v3_comparison_no_cvss_version.csv  (current v3, re-scored from its
        saved model, next to the retrained variant)
"""

import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import load_data
from train_v3_grouped_cwe import (
    MODEL_FEATURES_V3,
    RANDOM_SEED,
    TUNED_PARAMS,
    V3_MODEL_PATH,
    add_grouped_cwe,
)
from mlflow_utils import log_run

DROPPED_FEATURE = "cvss_version"
FEATURES_NO_CVSS_VERSION = [f for f in MODEL_FEATURES_V3 if f != DROPPED_FEATURE]

MODEL_PATH = config.ROOT_DIR / "models" / "xgboost_v3_no_cvss_version.model"
RESULTS_PATH = config.ROOT_DIR / "results" / "v3_comparison_no_cvss_version.csv"


def evaluate(model, df, features, split_label):
    sub = df[df["split"] == split_label]
    y = sub["kev_label"]
    proba = model.predict_proba(sub[features])[:, 1]
    preds = (proba >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "precision@0.5": precision_score(y, preds, zero_division=0),
        "recall@0.5": recall_score(y, preds, zero_division=0),
        "f1@0.5": f1_score(y, preds, zero_division=0),
        "n_rows": len(y),
    }


def main():
    assert DROPPED_FEATURE in MODEL_FEATURES_V3
    assert len(MODEL_FEATURES_V3) == 19 and len(FEATURES_NO_CVSS_VERSION) == 18

    print("Loading features and building grouped cwe_id ...")
    df = load_data()
    df = add_grouped_cwe(df)

    print(f"\nRe-scoring current v3 from {V3_MODEL_PATH} ...")
    v3 = xgb.XGBClassifier()
    v3.load_model(str(V3_MODEL_PATH))

    train = df[df["split"] == "train"]
    print(f"Training v3 without {DROPPED_FEATURE} ({len(FEATURES_NO_CVSS_VERSION)} features): {TUNED_PARAMS}")
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=True,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        **TUNED_PARAMS,
    )
    model.fit(train[FEATURES_NO_CVSS_VERSION], train["kev_label"])

    rows = []
    results = {}
    for name, m, features in (
        ("XGBoost v3 (tuned + grouped-CWE)", v3, MODEL_FEATURES_V3),
        ("XGBoost v3 without cvss_version", model, FEATURES_NO_CVSS_VERSION),
    ):
        for split_label in ("validation", "test"):
            metrics = evaluate(m, df, features, split_label)
            results[(name, split_label)] = metrics
            rows.append({"model": name, "split": split_label, "n_features": len(features), **metrics})
            print(f"  {name:<34} | {split_label:<10} | ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"\nSaved model to {MODEL_PATH}")

    pd.DataFrame(rows).to_csv(RESULTS_PATH, index=False)
    print(f"Saved comparison to {RESULTS_PATH}")

    new = "XGBoost v3 without cvss_version"
    log_run(
        run_name=new,
        params={
            **TUNED_PARAMS,
            "tree_method": "hist", "enable_categorical": True, "random_state": RANDOM_SEED,
            "dropped_feature": DROPPED_FEATURE, "n_features": len(FEATURES_NO_CVSS_VERSION),
        },
        metrics={
            f"{s}_{k}": results[(new, s)][k]
            for s in ("validation", "test") for k in ("roc_auc", "pr_auc")
        },
        tags={"model_family": "xgboost", "version": "v3_no_cvss_version", "purpose": "leakage check"},
    )


if __name__ == "__main__":
    main()
