"""SHAP waterfall PNGs for the six prototype demo CVEs, in the same style as
the dissertation figures. Reuses generate_final_figures.save_waterfall (v3
model, shap.TreeExplainer, same labels and resolution); only the CVEs that
have no waterfall in results/figures_final/ yet are rendered, so existing
dissertation figures are never overwritten.

    python src/export_demo_waterfalls.py

Output: results/figures_final/NN_waterfall_<tag>_<CVE>.png
"""

import sys
from pathlib import Path

import shap
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from generate_final_figures import OUT_DIR, apply_style, save_waterfall
from train_baselines_and_model import load_data
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH, add_grouped_cwe

# Same list as prototype/backend/pregenerate_narratives.py.
DEMO_CVES = ["CVE-2021-44228", "CVE-2021-34527", "CVE-2017-0144",
             "CVE-2019-0708", "CVE-2020-1472", "CVE-2024-4577"]


def main():
    existing = {p.stem.rsplit("_", 1)[-1]: p for p in OUT_DIR.glob("*_waterfall_*.png")}
    missing = [c for c in DEMO_CVES if c not in existing]
    for cve_id in DEMO_CVES:
        if cve_id in existing:
            print(f"  {cve_id}: exists ({existing[cve_id].name})")
    if not missing:
        return

    apply_style()
    model = xgb.XGBClassifier()
    model.load_model(str(V3_MODEL_PATH))
    df = add_grouped_cwe(load_data())
    explainer = shap.TreeExplainer(model)

    next_index = max(int(p.name[:2]) for p in OUT_DIR.glob("[0-9][0-9]_*.png")) + 1
    for cve_id in missing:
        row = df[df["cve_id"] == cve_id]
        X_row = row[MODEL_FEATURES_V3]
        proba = model.predict_proba(X_row)[0, 1]
        tag = "named" if row["split"].iloc[0] == "train" else "test_top"
        out_path, _ = save_waterfall(explainer, X_row, cve_id, int(row["kev_label"].iloc[0]),
                                     proba, next_index, tag)
        print(f"  {cve_id}: written ({out_path.name})")
        next_index += 1


if __name__ == "__main__":
    main()
