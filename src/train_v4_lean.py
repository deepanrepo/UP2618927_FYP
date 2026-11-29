"""v4: a leaner XGBoost model using only the features the v3 feature-group
ablation showed contribute positively to validation PR-AUC - EPSS
(score, percentile) and vulnerability_age_days. All other groups (the 12
CVSS-derived features, CWE, the 3 simulated contextual factors) were shown
to be neutral-to-actively-harmful when removed individually from v3, so
this candidate drops them entirely rather than partially.

v4b: since the project spec names CVSS as one of six required factors, a
second variant adds back exactly one CVSS summary feature - cvss_base_score
- to the v4 feature set, to see whether a single representative CVSS field
behaves differently from the full 12-feature CVSS block (which hurt v3).

Hyperparameters: REUSED from v2/v3's tuned search rather than re-running
RandomizedSearchCV for this smaller feature set. Rationale (a scope/time
decision, not a claim that this is optimal): the search space (max_depth,
learning_rate, n_estimators, min_child_weight, subsample, scale_pos_weight)
targets model capacity and regularisation, not feature count directly, and
v3's winning params (shallow trees, low learning rate, moderate
min_child_weight) already lean toward a conservative, less overfitting-prone
model - a reasonable starting point for an even smaller feature set. This is
flagged as a known limitation: a dedicated re-search for v4/v4b might find a
better configuration (e.g. fewer estimators, since there is far less signal
to spread across), and is a natural next step if v4/v4b look promising here.
"""

import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import RESULTS_PATH, load_data
from train_v3_grouped_cwe import RANDOM_SEED, TUNED_PARAMS, add_grouped_cwe
from mlflow_utils import log_run

V4_MODEL_PATH = config.ROOT_DIR / "models" / "xgboost_v4_lean.model"
V4B_MODEL_PATH = config.ROOT_DIR / "models" / "xgboost_v4b_lean_plus_cvss.model"

V4_FEATURES = ["epss_score", "epss_percentile", "vulnerability_age_days"]
V4B_FEATURES = V4_FEATURES + ["cvss_base_score"]


def prepare_xy(df, split_label, features):
    sub = df[df["split"] == split_label]
    return sub[features], sub["kev_label"]


def train_and_evaluate(df, features, model_path):
    X_train, y_train = prepare_xy(df, "train", features)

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

    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))

    results = {}
    for split_label in ("validation", "test"):
        X, y = prepare_xy(df, split_label, features)
        proba = model.predict_proba(X)[:, 1]
        results[split_label] = {
            "roc_auc": roc_auc_score(y, proba),
            "pr_auc": average_precision_score(y, proba),
            "n_rows": len(y),
        }
    return model, results


def main():
    print("Loading features ...")
    df = load_data()
    df = add_grouped_cwe(df)  # unused by v4/v4b but keeps df schema consistent

    print(f"\nv4 features: {V4_FEATURES}")
    print(f"Hyperparameters (reused from v3): {TUNED_PARAMS}")
    _, v4_results = train_and_evaluate(df, V4_FEATURES, V4_MODEL_PATH)
    for split_label, m in v4_results.items():
        print(f"  v4  {split_label:<10} | ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f}")

    print(f"\nv4b features: {V4B_FEATURES}")
    _, v4b_results = train_and_evaluate(df, V4B_FEATURES, V4B_MODEL_PATH)
    for split_label, m in v4b_results.items():
        print(f"  v4b {split_label:<10} | ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f}")

    new_rows = []
    for name, results in (
        ("XGBoost v4 (EPSS + age only)", v4_results),
        ("XGBoost v4b (EPSS + age + cvss_base_score)", v4b_results),
    ):
        for split_label, m in results.items():
            new_rows.append({
                "model": name,
                "split": split_label,
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "precision@0.5": None,
                "recall@0.5": None,
                "f1@0.5": None,
                "n_rows": m["n_rows"],
            })

    existing = pd.read_csv(RESULTS_PATH)
    updated = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True)
    updated = updated.drop_duplicates(subset=["model", "split"], keep="last")
    updated = updated.sort_values(["split", "model"]).reset_index(drop=True)

    print("\n" + "=" * 70)
    print("UPDATED COMPARISON TABLE")
    print("=" * 70)
    print(updated.to_string(index=False))

    updated.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved updated comparison table to {RESULTS_PATH}")

    log_run(
        run_name="XGBoost v4 (EPSS + age only)",
        params={**TUNED_PARAMS, "features": V4_FEATURES,
                "hyperparam_source": "reused from v2/v3 tuned search, not re-searched"},
        metrics={f"{s}_{m}": v4_results[s][m] for s in ("validation", "test") for m in ("roc_auc", "pr_auc")},
        tags={"model_family": "xgboost", "version": "v4"},
    )
    log_run(
        run_name="XGBoost v4b (EPSS + age + cvss_base_score)",
        params={**TUNED_PARAMS, "features": V4B_FEATURES,
                "hyperparam_source": "reused from v2/v3 tuned search, not re-searched"},
        metrics={f"{s}_{m}": v4b_results[s][m] for s in ("validation", "test") for m in ("roc_auc", "pr_auc")},
        tags={"model_family": "xgboost", "version": "v4b"},
    )


if __name__ == "__main__":
    main()
