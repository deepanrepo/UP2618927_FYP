"""Feature-group ablation for XGBoost v3 (grouped-CWE), mirroring the
scoring-algorithm ablation methodology (evaluate_scoring_algorithm.py) but
applied to the classifier's full ~19-feature set.

The 19 features are grouped into 5 logical clusters. For each cluster, v3 is
retrained (same tuned hyperparameters as v2/v3) with that cluster's features
REMOVED, and validation PR-AUC is compared against the full model's.
"""

import sys
from pathlib import Path

import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import load_data
from train_v3_grouped_cwe import MODEL_FEATURES_V3, RANDOM_SEED, TUNED_PARAMS, add_grouped_cwe
from mlflow_utils import log_run

FEATURE_GROUPS = {
    "CVSS-derived (score, subscores, version, vector metrics)": [
        "cvss_base_score", "cvss_exploitability_score", "cvss_impact_score", "cvss_version",
        "attack_vector", "attack_complexity", "privileges_required", "user_interaction",
        "scope", "confidentiality_impact", "integrity_impact", "availability_impact",
    ],
    "EPSS (score, percentile)": ["epss_score", "epss_percentile"],
    "CWE category (grouped)": ["cwe_id_grouped"],
    "Vulnerability age": ["vulnerability_age_days"],
    "Simulated contextual factors (criticality, exposure, firewall)": [
        "system_criticality", "internet_exposure", "firewall_depth",
    ],
}

RESULTS_PATH = config.ROOT_DIR / "results" / "xgboost_v3_feature_ablation.csv"


def prepare_xy(df, split_label, features):
    sub = df[df["split"] == split_label]
    return sub[features], sub["kev_label"]


def train_and_evaluate(df, features):
    X_train, y_train = prepare_xy(df, "train", features)
    X_val, y_val = prepare_xy(df, "validation", features)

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

    proba = model.predict_proba(X_val)[:, 1]
    return {
        "roc_auc": roc_auc_score(y_val, proba),
        "pr_auc": average_precision_score(y_val, proba),
    }


def main():
    print("Loading features and building grouped cwe_id ...")
    df = load_data()
    df = add_grouped_cwe(df)

    print(f"\nFull model ({len(MODEL_FEATURES_V3)} features) - baseline ...")
    full_metrics = train_and_evaluate(df, MODEL_FEATURES_V3)
    print(f"  full model validation PR-AUC={full_metrics['pr_auc']:.4f} ROC-AUC={full_metrics['roc_auc']:.4f}")

    rows = [{
        "group_removed": "(none - full model)",
        "n_features_removed": 0,
        "n_features_remaining": len(MODEL_FEATURES_V3),
        "val_roc_auc": full_metrics["roc_auc"],
        "val_pr_auc": full_metrics["pr_auc"],
        "pr_auc_drop": 0.0,
    }]

    print("\n" + "=" * 70)
    print("FEATURE-GROUP ABLATION (validation PR-AUC)")
    print("=" * 70)
    for group_name, group_features in FEATURE_GROUPS.items():
        remaining = [f for f in MODEL_FEATURES_V3 if f not in group_features]
        metrics = train_and_evaluate(df, remaining)
        drop = full_metrics["pr_auc"] - metrics["pr_auc"]
        print(f"  remove {group_name:<60} -> PR-AUC={metrics['pr_auc']:.4f}  drop={drop:+.4f}")
        rows.append({
            "group_removed": group_name,
            "n_features_removed": len(group_features),
            "n_features_remaining": len(remaining),
            "val_roc_auc": metrics["roc_auc"],
            "val_pr_auc": metrics["pr_auc"],
            "pr_auc_drop": drop,
        })

        log_run(
            run_name=f"XGBoost v3 ablation: remove {group_name}",
            params={**TUNED_PARAMS, "features_removed": group_features, "n_features_remaining": len(remaining)},
            metrics={"validation_roc_auc": metrics["roc_auc"], "validation_pr_auc": metrics["pr_auc"],
                     "pr_auc_drop_vs_full": drop},
            tags={"model_family": "xgboost", "version": "v3-ablation"},
        )

    results_df = pd.DataFrame(rows).sort_values("pr_auc_drop", ascending=False)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULTS_PATH, index=False)

    print("\n" + "=" * 70)
    print("RESULTS TABLE")
    print("=" * 70)
    print(results_df.to_string(index=False))
    print(f"\nSaved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
