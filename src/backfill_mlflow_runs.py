"""Backfill MLflow runs for training already completed before tracking was
wired up. Metrics come from results/baseline_comparison.csv (already
computed, not re-run); hyperparameters are transcribed from the scripts that
actually produced each result, matching what was really used.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from mlflow_utils import log_run
from scoring_algorithm import WEIGHTS as SCORING_WEIGHTS_V1
from scoring_algorithm import WEIGHTS_V2 as SCORING_WEIGHTS_V2

RESULTS_PATH = config.ROOT_DIR / "results" / "baseline_comparison.csv"

# Hyperparameters as actually used in each training script - not re-derived.
PARAMS_BY_MODEL = {
    "CVSS-only": {"type": "heuristic baseline, no training", "score_col": "cvss_base_score"},
    "EPSS-only": {"type": "heuristic baseline, no training", "score_col": "epss_score"},
    "Logistic Regression": {
        "max_iter": 2000, "class_weight": None,
        "feature_encoding": "one-hot (dummy_na) categoricals + median-impute-with-missing-indicator numeric + StandardScaler",
    },
    "Random Forest": {
        "n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "class_weight": None,
    },
    "Random Forest (class_weight=balanced)": {
        "n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "class_weight": "balanced",
    },
    "XGBoost multi-factor": {  # v1
        "n_estimators": 300, "max_depth": 6, "learning_rate": 0.1, "subsample": 0.8,
        "colsample_bytree": 0.8, "min_child_weight": 1, "scale_pos_weight": 140.8575,
        "tree_method": "hist", "enable_categorical": True, "cwe_encoding": "native (ungrouped)",
    },
    "XGBoost multi-factor (v2 tuned)": {
        "learning_rate": 0.02347061968879934, "max_depth": 5, "min_child_weight": 7,
        "n_estimators": 120, "scale_pos_weight": 1.0, "subsample": 0.6260206371941118,
        "tree_method": "hist", "enable_categorical": True, "cwe_encoding": "native (ungrouped)",
        "tuning": "RandomizedSearchCV, 40 candidates, PredefinedSplit(train/val), scoring=average_precision",
    },
    "XGBoost multi-factor (v3 grouped-CWE)": {
        "learning_rate": 0.02347061968879934, "max_depth": 5, "min_child_weight": 7,
        "n_estimators": 120, "scale_pos_weight": 1.0, "subsample": 0.6260206371941118,
        "tree_method": "hist", "enable_categorical": True,
        "cwe_encoding": "grouped: top 20 codes + CWE_Other_Grouped (train-fit)",
    },
    "Multi-factor scoring algorithm": {"weights": SCORING_WEIGHTS_V1, "type": "hand-weighted formula, no training"},
    "Multi-factor scoring algorithm (v2 evidence-informed)": {
        "weights": SCORING_WEIGHTS_V2, "type": "hand-weighted formula, no training",
        "revision_basis": "ablation study on v1 weights (results/scoring_algorithm_ablation.csv)",
    },
}

TAGS_BY_MODEL = {
    "CVSS-only": {"model_family": "baseline"},
    "EPSS-only": {"model_family": "baseline"},
    "Logistic Regression": {"model_family": "sklearn"},
    "Random Forest": {"model_family": "sklearn"},
    "Random Forest (class_weight=balanced)": {"model_family": "sklearn"},
    "XGBoost multi-factor": {"model_family": "xgboost", "version": "v1"},
    "XGBoost multi-factor (v2 tuned)": {"model_family": "xgboost", "version": "v2"},
    "XGBoost multi-factor (v3 grouped-CWE)": {"model_family": "xgboost", "version": "v3"},
    "Multi-factor scoring algorithm": {"model_family": "scoring_algorithm", "version": "v1"},
    "Multi-factor scoring algorithm (v2 evidence-informed)": {"model_family": "scoring_algorithm", "version": "v2"},
}


def main():
    df = pd.read_csv(RESULTS_PATH)

    for model_name in df["model"].unique():
        sub = df[df["model"] == model_name]
        metrics = {}
        for _, row in sub.iterrows():
            split = row["split"]
            metrics[f"{split}_roc_auc"] = row["roc_auc"]
            metrics[f"{split}_pr_auc"] = row["pr_auc"]
            if pd.notna(row.get("precision@0.5")):
                metrics[f"{split}_precision_at_0.5"] = row["precision@0.5"]
                metrics[f"{split}_recall_at_0.5"] = row["recall@0.5"]
                metrics[f"{split}_f1_at_0.5"] = row["f1@0.5"]

        params = PARAMS_BY_MODEL.get(model_name, {})
        tags = dict(TAGS_BY_MODEL.get(model_name, {}))
        tags["backfilled"] = "true"

        log_run(run_name=model_name, params=params, metrics=metrics, tags=tags)

    print(f"\nBackfilled {df['model'].nunique()} runs into experiment "
          f"'{config.MLFLOW_EXPERIMENT_NAME}' at {config.MLFLOW_TRACKING_URI}")


if __name__ == "__main__":
    main()
