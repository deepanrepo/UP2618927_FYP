"""Hyperparameter search for the XGBoost multi-factor model, optimizing PR-AUC
on the validation split (not accuracy, not ROC-AUC alone - the KEV positive
class is ~0.5-0.7% of rows, so PR-AUC is the metric that actually reflects
performance on the class we care about).

Search protocol: candidates are scored by fitting on the TRAIN split only and
evaluating on the VALIDATION split only (a single held-out split, not k-fold
CV) via sklearn's PredefinedSplit + RandomizedSearchCV(refit=False). This
avoids two failure modes: (a) k-fold CV on the training data alone would
optimize for a different, easier distribution than the actual val/test split
boundary this project's temporal design relies on; (b) letting
RandomizedSearchCV's default refit=True refit the "best" estimator on
train+validation combined would leak validation data into the final model.
The final model below is explicitly refit on train-only using the best
params found.

Nested-parallelism note: XGBoost's own multithreading and sklearn's
RandomizedSearchCV joblib parallelism must not both be set to -1 at once, or
each of the N outer workers spawns its own full-core-count XGBoost threads
and the machine oversubscribes and hangs/thrashes. Here: n_jobs=1 on the
XGBClassifier estimator, n_jobs=-1 on the outer RandomizedSearchCV.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.stats import randint, uniform
from sklearn.metrics import average_precision_score
from sklearn.model_selection import PredefinedSplit, RandomizedSearchCV

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import RESULTS_PATH, evaluate_model, load_data, prepare_xy
from mlflow_utils import log_run

RANDOM_SEED = 42
N_ITER = 40
TUNED_MODEL_PATH = config.ROOT_DIR / "models" / "xgboost_v2_tuned.model"

# Search-phase training subsample: keep the search itself fast. The final
# model is refit on the FULL training split with the winning params.
SEARCH_TRAIN_SAMPLE_SIZE = 60000


def build_search_space(full_scale_pos_weight):
    sqrt_ratio = float(np.sqrt(full_scale_pos_weight))
    scale_pos_weight_choices = sorted(set([
        1.0,
        sqrt_ratio,
        20.0,
        50.0,
        100.0,
        full_scale_pos_weight,
    ]))
    return {
        "scale_pos_weight": scale_pos_weight_choices,
        "max_depth": randint(3, 11),
        "learning_rate": uniform(0.01, 0.29),  # 0.01 - 0.30
        "n_estimators": randint(100, 801),
        "min_child_weight": randint(1, 11),
        "subsample": uniform(0.6, 0.4),  # 0.6 - 1.0
    }


def run_search(df):
    X_train, y_train = prepare_xy(df, "train")
    X_val, y_val = prepare_xy(df, "validation")

    if len(X_train) > SEARCH_TRAIN_SAMPLE_SIZE:
        sampled_idx = X_train.sample(n=SEARCH_TRAIN_SAMPLE_SIZE, random_state=RANDOM_SEED).index
        X_train_search = X_train.loc[sampled_idx]
        y_train_search = y_train.loc[sampled_idx]
        print(f"  search-phase train subsample: {len(X_train_search)} of {len(X_train)} rows "
              f"({y_train_search.sum()} positive)")
    else:
        X_train_search, y_train_search = X_train, y_train

    full_ratio = (y_train_search == 0).sum() / y_train_search.sum()
    print(f"  search-phase scale_pos_weight full ratio: {full_ratio:.2f}")

    X_search = pd.concat([X_train_search, X_val], axis=0)
    y_search = pd.concat([y_train_search, y_val], axis=0)
    test_fold = np.concatenate([
        np.full(len(X_train_search), -1),  # never held out
        np.full(len(X_val), 0),            # the single validation fold
    ])
    ps = PredefinedSplit(test_fold)

    base_estimator = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=True,
        random_state=RANDOM_SEED,
        n_jobs=1,  # <-- must stay 1; RandomizedSearchCV below owns parallelism
    )

    search = RandomizedSearchCV(
        estimator=base_estimator,
        param_distributions=build_search_space(full_ratio),
        n_iter=N_ITER,
        scoring="average_precision",  # PR-AUC
        cv=ps,
        refit=False,
        random_state=RANDOM_SEED,
        n_jobs=-1,  # <-- outer parallelism only
        verbose=1,
    )
    search.fit(X_search, y_search)

    return search


def main():
    print(f"Loading features ...")
    df = load_data()

    print("\n" + "=" * 70)
    print("RANDOMIZED SEARCH (optimizing PR-AUC on validation split)")
    print("=" * 70)
    search = run_search(df)

    print(f"\nBest validation PR-AUC found during search: {search.best_score_:.4f}")
    print("Best hyperparameters:")
    for k, v in search.best_params_.items():
        print(f"  {k}: {v}")

    print("\n" + "=" * 70)
    print("REFITTING FINAL MODEL ON FULL TRAIN SPLIT (best params)")
    print("=" * 70)
    X_train, y_train = prepare_xy(df, "train")
    final_model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=True,
        random_state=RANDOM_SEED,
        n_jobs=-1,
        **search.best_params_,
    )
    final_model.fit(X_train, y_train)

    model_results = {}
    for split_label in ("validation", "test"):
        metrics = evaluate_model(final_model, df, split_label)
        model_results[split_label] = metrics
        print(
            f"  {split_label:<10} | ROC-AUC={metrics['roc_auc']:.4f} PR-AUC={metrics['pr_auc']:.4f} "
            f"P={metrics['precision']:.4f} R={metrics['recall']:.4f} F1={metrics['f1']:.4f}"
        )

    TUNED_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    final_model.save_model(str(TUNED_MODEL_PATH))
    print(f"\nSaved tuned model to {TUNED_MODEL_PATH}")

    print("\n" + "=" * 70)
    print("UPDATING COMPARISON TABLE (appending tuned rows, keeping v1)")
    print("=" * 70)
    existing = pd.read_csv(RESULTS_PATH)

    new_rows = []
    for split_label, m in model_results.items():
        new_rows.append({
            "model": "XGBoost multi-factor (v2 tuned)",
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

    print(updated.to_string(index=False))
    updated.to_csv(RESULTS_PATH, index=False)

    log_run(
        run_name="XGBoost multi-factor (v2 tuned)",
        params={
            **search.best_params_,
            "tree_method": "hist", "enable_categorical": True, "cwe_encoding": "native (ungrouped)",
            "tuning": "RandomizedSearchCV, 40 candidates, PredefinedSplit(train/val), scoring=average_precision",
        },
        metrics={
            **{f"{s}_{m}": model_results[s][m] for s in ("validation", "test") for m in ("roc_auc", "pr_auc")},
            **{f"{s}_{m}_at_0.5": model_results[s][m] for s in ("validation", "test") for m in ("precision", "recall", "f1")},
        },
        tags={"model_family": "xgboost", "version": "v2"},
    )
    print(f"\nSaved updated comparison table to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
