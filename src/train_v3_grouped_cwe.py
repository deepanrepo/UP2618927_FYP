"""v3: same tuned hyperparameters as v2, but with cwe_id's long tail grouped.

cwe_id has ~530 distinct real CWE codes in the training split, most occurring
only a handful of times. v1's SHAP check showed cwe_id dominating feature
importance by ~2.4x over the next feature - a plausible sign of the tree
overfitting on sparse per-category patterns in that long tail. v2's tuning
(shallower trees, higher min_child_weight, lower learning rate) already
substantially reduced this (v2's SHAP check: cwe_id #2, in a near-tie with
the top cluster, not a runaway leader), but the grouping is still applied
here as requested, to see if it helps further.

Grouping rule, fit on the TRAIN split only (to avoid leaking val/test
category-frequency information into the encoding):
    - The 20 most frequent real CWE-xxx codes in train keep their own code.
    - Every other real CWE-xxx code collapses into "CWE_Other_Grouped".
    - The three existing "no real category" states - true NaN,
      NVD-CWE-noinfo, NVD-CWE-Other - are left untouched and distinct from
      CWE_Other_Grouped and from each other. These mean different things
      (no weakness recorded at all / NVD explicitly couldn't classify it /
      NVD explicitly filed it as "other") and collapsing them together would
      throw away that distinction.
"""

import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    RESULTS_PATH,
    evaluate_model,
    load_data,
)
from mlflow_utils import log_run

TOP_N_CWE = 20
SENTINEL_CWE_VALUES = {"NVD-CWE-noinfo", "NVD-CWE-Other"}
OTHER_GROUPED_LABEL = "CWE_Other_Grouped"

# Exact values reported by v2's RandomizedSearchCV best_params_.
TUNED_PARAMS = {
    "scale_pos_weight": 1.0,
    "max_depth": 5,
    "learning_rate": 0.02347061968879934,
    "min_child_weight": 7,
    "n_estimators": 120,
    "subsample": 0.6260206371941118,
}

RANDOM_SEED = 42
V3_MODEL_PATH = config.ROOT_DIR / "models" / "xgboost_v3_grouped_cwe.model"

MODEL_FEATURES_V3 = NUMERIC_FEATURES + [
    "cwe_id_grouped" if c == "cwe_id" else c for c in CATEGORICAL_FEATURES
]


def add_grouped_cwe(df):
    train_cwe = df.loc[df["split"] == "train", "cwe_id"].astype(str)
    real_codes = train_cwe[~train_cwe.isin(SENTINEL_CWE_VALUES | {"nan"})]
    top_codes = set(real_codes.value_counts().head(TOP_N_CWE).index)

    def group(val):
        if pd.isna(val):
            return val  # keep true NaN as NaN
        if val in SENTINEL_CWE_VALUES:
            return val  # keep NVD-CWE-noinfo / NVD-CWE-Other distinct
        if val in top_codes:
            return val  # keep top-N codes as-is
        return OTHER_GROUPED_LABEL

    df = df.copy()
    df["cwe_id_grouped"] = df["cwe_id"].map(group).astype("category")

    print(f"  top {TOP_N_CWE} CWE codes kept (train-fit): {sorted(top_codes)}")
    n_collapsed = (df["cwe_id_grouped"] == OTHER_GROUPED_LABEL).sum()
    print(f"  rows collapsed into {OTHER_GROUPED_LABEL}: {n_collapsed} of {len(df)}")

    return df


def prepare_xy_v3(df, split_label):
    sub = df[df["split"] == split_label]
    return sub[MODEL_FEATURES_V3], sub["kev_label"]


def main():
    print("Loading features and building grouped cwe_id ...")
    df = load_data()
    df = add_grouped_cwe(df)

    X_train, y_train = prepare_xy_v3(df, "train")
    print(f"\nTraining v3 with v2's tuned hyperparameters: {TUNED_PARAMS}")
    model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=True,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        **TUNED_PARAMS,
    )
    model.fit(X_train, y_train)

    model_results = {}
    for split_label in ("validation", "test"):
        X, y = prepare_xy_v3(df, split_label)
        proba = model.predict_proba(X)[:, 1]
        preds = (proba >= 0.5).astype(int)
        from sklearn.metrics import (
            average_precision_score, f1_score, precision_score, recall_score, roc_auc_score,
        )
        metrics = {
            "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),
            "precision": precision_score(y, preds, zero_division=0),
            "recall": recall_score(y, preds, zero_division=0),
            "f1": f1_score(y, preds, zero_division=0),
            "n_rows": len(y),
        }
        model_results[split_label] = metrics
        print(
            f"  {split_label:<10} | ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}"
        )

    V3_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(V3_MODEL_PATH))
    print(f"\nSaved v3 model to {V3_MODEL_PATH}")

    existing = pd.read_csv(RESULTS_PATH)
    new_rows = []
    for split_label, m in model_results.items():
        new_rows.append({
            "model": "XGBoost multi-factor (v3 grouped-CWE)",
            "split": split_label,
            "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"],
            "precision@0.5": m["precision"],
            "recall@0.5": m["recall"],
            "f1@0.5": m["f1"],
            "n_rows": m["n_rows"],
        })
    updated = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    updated = updated.sort_values(["split", "model"]).reset_index(drop=True)
    print("\n" + updated.to_string(index=False))
    updated.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved updated comparison table to {RESULTS_PATH}")

    log_run(
        run_name="XGBoost multi-factor (v3 grouped-CWE)",
        params={
            **TUNED_PARAMS,
            "tree_method": "hist", "enable_categorical": True,
            "cwe_encoding": f"grouped: top {TOP_N_CWE} codes + {OTHER_GROUPED_LABEL} (train-fit)",
        },
        metrics={
            **{f"{s}_{m}": model_results[s][m] for s in ("validation", "test") for m in ("roc_auc", "pr_auc")},
            **{f"{s}_{m}_at_0.5": model_results[s][m] for s in ("validation", "test") for m in ("precision", "recall", "f1")},
        },
        tags={"model_family": "xgboost", "version": "v3"},
    )


if __name__ == "__main__":
    main()
