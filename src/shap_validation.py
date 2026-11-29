"""SHAP validation of XGBoost v3 (grouped-CWE) - the risk-mitigation
commitment made when the multi-factor model was first proposed: explanations
must be checked against known high-risk CVEs, not just aggregate metrics.

Outputs:
    results/shap_summary.png              global beeswarm (all features)
    results/shap_waterfalls/*.png         per-CVE waterfall explanations
    results/shap_dependence/*.png         dependence plots (direction check)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import load_data
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH, add_grouped_cwe

RANDOM_SEED = 42
GLOBAL_SAMPLE_SIZE = 20000  # full-dataset SHAP for 235k rows is unnecessary work;
                            # a large cross-split random sample gives the same
                            # global distribution at a fraction of the compute.

RESULTS_DIR = config.ROOT_DIR / "results"
WATERFALL_DIR = RESULTS_DIR / "shap_waterfalls"
DEPENDENCE_DIR = RESULTS_DIR / "shap_dependence"
WATERFALL_DIR.mkdir(parents=True, exist_ok=True)
DEPENDENCE_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_SPLIT_NO_EPSS_CVES = ["CVE-2017-0144", "CVE-2020-1472", "CVE-2019-0708"]
TRAIN_SPLIT_WITH_EPSS_CVES = ["CVE-2021-44228", "CVE-2021-34527"]


def load_model_and_data():
    model = xgb.XGBClassifier()
    model.load_model(str(V3_MODEL_PATH))

    df = load_data()
    df = add_grouped_cwe(df)
    return model, df


def save_waterfall(explainer, X_row, cve_id, kev_label, proba, tag):
    shap_values = explainer(X_row)
    plt.figure()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.title(f"{cve_id}  (KEV={kev_label}, predicted P={proba:.4f})", fontsize=9)
    plt.tight_layout()
    out_path = WATERFALL_DIR / f"{tag}_{cve_id}.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    return out_path, shap_values


def top_drivers(shap_values, feature_names, n=5):
    row = shap_values.values[0]
    order = sorted(range(len(row)), key=lambda i: abs(row[i]), reverse=True)[:n]
    return [(feature_names[i], row[i]) for i in order]


def main():
    print("Loading v3 model and features ...")
    model, df = load_model_and_data()
    explainer = shap.TreeExplainer(model)

    # --- 1. Global summary / beeswarm -----------------------------------------
    print(f"\nComputing global SHAP values on a {GLOBAL_SAMPLE_SIZE}-row cross-split sample ...")
    sample = df[MODEL_FEATURES_V3].sample(n=GLOBAL_SAMPLE_SIZE, random_state=RANDOM_SEED)
    global_shap = explainer(sample)

    plt.figure()
    shap.plots.beeswarm(global_shap, show=False, max_display=len(MODEL_FEATURES_V3))
    plt.tight_layout()
    summary_path = RESULTS_DIR / "shap_summary.png"
    plt.savefig(summary_path, dpi=150)
    plt.close()
    print(f"  saved {summary_path}")

    # --- 2. Named CVE waterfalls -------------------------------------------------
    print("\nGenerating waterfalls for named well-known CVEs ...")
    named_results = {}
    for cve_id in TRAIN_SPLIT_NO_EPSS_CVES + TRAIN_SPLIT_WITH_EPSS_CVES:
        row = df[df["cve_id"] == cve_id]
        if row.empty:
            print(f"  WARNING: {cve_id} not found in features.parquet - skipping")
            continue
        X_row = row[MODEL_FEATURES_V3]
        proba = model.predict_proba(X_row)[0, 1]
        out_path, shap_values = save_waterfall(
            explainer, X_row, cve_id, int(row["kev_label"].iloc[0]), proba, "named"
        )
        drivers = top_drivers(shap_values, MODEL_FEATURES_V3)
        named_results[cve_id] = {"proba": proba, "drivers": drivers, "path": out_path}
        print(f"  {cve_id}: P={proba:.4f}  top drivers: {drivers}")

    # --- 3. Top-3 highest-predicted-risk true positives in TEST split -----------
    print("\nFinding top-3 highest-predicted-risk true positives in test split ...")
    test_df = df[(df["split"] == "test") & (df["kev_label"] == 1)]
    X_test_pos = test_df[MODEL_FEATURES_V3]
    proba_test_pos = model.predict_proba(X_test_pos)[:, 1]
    test_df = test_df.assign(predicted_proba=proba_test_pos)
    top3 = test_df.sort_values("predicted_proba", ascending=False).head(3)

    test_results = {}
    for _, row in top3.iterrows():
        cve_id = row["cve_id"]
        X_row = row[MODEL_FEATURES_V3].to_frame().T
        X_row = X_row.astype(X_test_pos.dtypes.to_dict())
        proba = row["predicted_proba"]
        out_path, shap_values = save_waterfall(
            explainer, X_row, cve_id, int(row["kev_label"]), proba, "test_top"
        )
        drivers = top_drivers(shap_values, MODEL_FEATURES_V3)
        test_results[cve_id] = {"proba": proba, "drivers": drivers, "path": out_path}
        print(f"  {cve_id}: P={proba:.4f}  top drivers: {drivers}")

    # --- 4. Directional sanity check (dependence plots) --------------------------
    print("\nGenerating dependence plots for epss_score, cvss_base_score, internet_exposure ...")
    for feat in ("epss_score", "cvss_base_score", "internet_exposure"):
        plt.figure()
        shap.plots.scatter(global_shap[:, feat], show=False)
        plt.tight_layout()
        out_path = DEPENDENCE_DIR / f"{feat}.png"
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"  saved {out_path}")

    print("\nDone.")
    return named_results, test_results


if __name__ == "__main__":
    main()
