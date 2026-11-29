"""Evaluate the v2 (evidence-informed) scoring algorithm weights, alongside
the original v1 weights, on validation/test. See scoring_algorithm.py's
WEIGHTS_V2 comment for how v2 was derived from the v1 ablation study.
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import RESULTS_PATH
from scoring_algorithm import WEIGHTS_V2, compute_risk_score
from evaluate_scoring_algorithm import evaluate_score
from mlflow_utils import log_run

FEATURES_PATH = config.PROCESSED_DIR / "features.parquet"


def main():
    """Score validation/test with WEIGHTS_V2, append the rows to
    results/baseline_comparison.csv and log an MLflow run."""
    print(f"Loading {FEATURES_PATH} ...")
    df = pd.read_parquet(FEATURES_PATH)

    print("\n" + "=" * 70)
    print("MULTI-FACTOR SCORING ALGORITHM (v2, evidence-informed weights)")
    print("=" * 70)
    print(f"  weights: {WEIGHTS_V2}")
    score = compute_risk_score(df, weights=WEIGHTS_V2)

    new_rows = []
    for split_label in ("validation", "test"):
        m = evaluate_score(df, score, split_label)
        print(f"  {split_label:<10} | ROC-AUC={m['roc_auc']:.4f} PR-AUC={m['pr_auc']:.4f}")
        new_rows.append({
            "model": "Multi-factor scoring algorithm (v2 evidence-informed)",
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

    print("\n" + "=" * 70)
    print("UPDATED COMPARISON TABLE")
    print("=" * 70)
    print(updated.to_string(index=False))

    updated.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved updated comparison table to {RESULTS_PATH}")

    log_run(
        run_name="Multi-factor scoring algorithm (v2 evidence-informed)",
        params={"weights": WEIGHTS_V2, "type": "hand-weighted formula, no training",
                "revision_basis": "ablation study on v1 weights (results/scoring_algorithm_ablation.csv)"},
        metrics={f"{r['split']}_{k}": r[k] for r in new_rows for k in ("roc_auc", "pr_auc")},
        tags={"model_family": "scoring_algorithm", "version": "v2"},
    )


if __name__ == "__main__":
    main()
