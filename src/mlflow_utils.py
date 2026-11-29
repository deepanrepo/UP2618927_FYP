"""Shared MLflow logging helper. Local sqlite backend, no tracking server.

Every training/evaluation script in src/ calls log_run() once, at the point
where it already has its final params + metrics computed, so there is no
separate "logging pass" to keep in sync with the actual training code.
"""

import sys
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config


def log_run(run_name, params=None, metrics=None, tags=None):
    """Log one MLflow run under the project's shared experiment.

    params: dict of hyperparameters / config (strings, numbers, or anything
        str()-able - e.g. {"max_depth": 5, "scale_pos_weight": 1.0}).
    metrics: dict of numeric metrics - use split-prefixed keys, e.g.
        {"val_roc_auc": 0.83, "val_pr_auc": 0.16, "test_roc_auc": 0.84, ...}.
    tags: optional dict of free-form tags (e.g. {"model_family": "xgboost"}).
    """
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=run_name):
        if params:
            mlflow.log_params({k: str(v) for k, v in params.items()})
        if metrics:
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None})
        if tags:
            mlflow.set_tags(tags)
    print(f"  [mlflow] logged run '{run_name}'")
