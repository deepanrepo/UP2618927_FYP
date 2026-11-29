"""Global SHAP numbers for the prototype's Explanations page, computed on the
same 20,000-row cross-split sample (seed 42) as the beeswarm in
shap_validation.py and generate_final_figures.py, so the page's bar chart and
the beeswarm image describe the same SHAP values.

    python src/export_shap_summary.py

Output:
    results/shap_mean_abs.csv                  mean |SHAP| per v3 feature, ranked
    results/shap_internet_exposure_direction.csv
        mean SHAP value of internet_exposure for each of its values (the
        direction check behind the "inverted" limitation)
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from shap_validation import GLOBAL_SAMPLE_SIZE, RANDOM_SEED, load_model_and_data
from train_v3_grouped_cwe import MODEL_FEATURES_V3

RESULTS_DIR = config.ROOT_DIR / "results"


def main():
    model, df = load_model_and_data()
    sample = df[MODEL_FEATURES_V3].sample(n=GLOBAL_SAMPLE_SIZE, random_state=RANDOM_SEED)
    values = shap.TreeExplainer(model)(sample).values

    mean_abs = pd.DataFrame({
        "feature": MODEL_FEATURES_V3,
        "mean_abs_shap": np.abs(values).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    mean_abs.insert(0, "rank", range(1, len(mean_abs) + 1))
    mean_abs["sample_rows"] = GLOBAL_SAMPLE_SIZE
    mean_abs.to_csv(RESULTS_DIR / "shap_mean_abs.csv", index=False)
    print(mean_abs.to_string(index=False))

    col = MODEL_FEATURES_V3.index("internet_exposure")
    direction = (pd.DataFrame({"value": sample["internet_exposure"].astype(str).to_numpy(),
                               "shap_value": values[:, col]})
                 .groupby("value")["shap_value"].agg(n="size", mean_shap="mean").reset_index())
    direction["sample_rows"] = GLOBAL_SAMPLE_SIZE
    direction.to_csv(RESULTS_DIR / "shap_internet_exposure_direction.csv", index=False)
    print(direction.to_string(index=False))


if __name__ == "__main__":
    main()
