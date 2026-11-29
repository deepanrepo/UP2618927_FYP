"""Evaluate the multi-factor scoring algorithm (scoring_algorithm.py) against
kev_label on validation/test, add it to the comparison table, and run a
weight-sensitivity ablation on the validation split.
"""

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import RESULTS_PATH
from scoring_algorithm import WEIGHTS, ablate_factor, compute_risk_score
from mlflow_utils import log_run

FEATURES_PATH = config.PROCESSED_DIR / "features.parquet"


def evaluate_score(df, score, split_label):
    """ROC-AUC and PR-AUC of a 0-100 risk score against kev_label on one split.

    score: Series aligned to df's index (e.g. from compute_risk_score).
    Returns {"roc_auc", "pr_auc", "n_rows"}; rows are not dropped, because
    compute_risk_score only returns NaN when every factor is missing.
    """
    mask = df["split"] == split_label
    y = df.loc[mask, "kev_label"]
    s = score.loc[mask]
    return {
        "roc_auc": roc_auc_score(y, s),
        "pr_auc": average_precision_score(y, s),
        "n_rows": len(y),
    }


def main():
    """Score validation/test with the v1 weights, append the rows to
    results/baseline_comparison.csv, log an MLflow run, then zero out each
    weight in turn (validation only) and write results/scoring_algorithm_ablation.csv."""
    print(f"Loading {FEATURES_PATH} ...")
    df = pd.read_parquet(FEATURES_PATH)

    print("\n" + "=" * 70)
    print("MULTI-FACTOR SCORING ALGORITHM")
    print("=" * 70)
    print(f"  weights: {WEIGHTS}")
    score = compute_risk_score(df)

    new_rows = []
    val_full_metrics = None
    for split_label in ("validation", "test"):
        m = evaluate_score(df, score, split_label)
        if split_label == "validation":
            val_full_metrics = m
        print(f"  {split_label:<10} | ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f}")
        new_rows.append({
            "model": "Multi-factor scoring algorithm",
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
    updated = updated.sort_values(["split", "model"]).reset_index(drop=True)
    updated.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved updated comparison table to {RESULTS_PATH}")

    log_run(
        run_name="Multi-factor scoring algorithm",
        params={"weights": WEIGHTS, "type": "hand-weighted formula, no training"},
        metrics={f"{r['split']}_{k}": r[k] for r in new_rows for k in ("roc_auc", "pr_auc")},
        tags={"model_family": "scoring_algorithm", "version": "v1"},
    )

    print("\n" + "=" * 70)
    print("WEIGHT-SENSITIVITY ABLATION (validation split, PR-AUC)")
    print("=" * 70)
    baseline_pr_auc = val_full_metrics["pr_auc"]
    print(f"  full 6-factor PR-AUC: {baseline_pr_auc:.4f}\n")

    ablation_rows = []
    for factor in WEIGHTS:
        ablated_weights = ablate_factor(factor)
        ablated_score = compute_risk_score(df, weights=ablated_weights)
        m = evaluate_score(df, ablated_score, "validation")
        drop = baseline_pr_auc - m["pr_auc"]
        print(f"  zero out {factor:<20} (w={WEIGHTS[factor]:.2f}) -> PR-AUC={m['pr_auc']:.4f}  "
              f"drop={drop:+.4f}")
        ablation_rows.append({
            "factor_removed": factor,
            "original_weight": WEIGHTS[factor],
            "pr_auc_with_factor_removed": m["pr_auc"],
            "pr_auc_drop": drop,
        })

    ablation_df = pd.DataFrame(ablation_rows).sort_values("pr_auc_drop", ascending=False)
    ablation_path = config.ROOT_DIR / "results" / "scoring_algorithm_ablation.csv"
    ablation_df.to_csv(ablation_path, index=False)
    print(f"\nSaved ablation results to {ablation_path}")
    print("\n" + ablation_df.to_string(index=False))


if __name__ == "__main__":
    main()
