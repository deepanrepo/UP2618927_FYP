"""Export every MLflow run in the project experiment to a flat CSV, so the
training history can be reviewed without starting the MLflow UI.

Tracking store: mlflow.db (local SQLite, committed to the repo). To browse
the same runs interactively instead:

    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

    python src/export_mlflow_runs.py

Output: results/mlflow_runs.csv (one row per run: run_id, run_name, status,
start_time, then params.*, metrics.* and tags.* columns)
"""

import sys
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

OUT_PATH = config.ROOT_DIR / "results" / "mlflow_runs.csv"

# Tags that identify a person or account (the OS user name MLflow records, and
# the git remote URL, which contains the account name). The columns are kept,
# with empty values, so the CSV layout does not change.
IDENTIFYING_TAGS = ["tags.mlflow.user", "tags.mlflow.source.git.repoURL"]


def main():
    mlflow.set_tracking_uri(config.MLFLOW_TRACKING_URI)
    runs = mlflow.search_runs(experiment_names=[config.MLFLOW_EXPERIMENT_NAME],
                              order_by=["attributes.start_time ASC"])
    runs = runs.rename(columns={"tags.mlflow.runName": "run_name"})
    lead = ["run_id", "run_name", "status", "start_time"]
    runs = runs[lead + sorted(c for c in runs.columns
                              if c.startswith(("params.", "metrics.", "tags.")) and c not in lead)]
    for col in IDENTIFYING_TAGS:
        if col in runs.columns:
            runs[col] = ""
    runs.to_csv(OUT_PATH, index=False)
    print(f"{len(runs)} runs in experiment '{config.MLFLOW_EXPERIMENT_NAME}' -> {OUT_PATH}")


if __name__ == "__main__":
    main()
