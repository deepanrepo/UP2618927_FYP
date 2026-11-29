"""Regenerate SHAP validation figures (results/shap_*) as publication-quality
PNGs for direct embedding in the dissertation (Word). Same underlying SHAP
computation as shap_validation.py (v3 model, same CVEs, same sample/seed) -
this script only changes rendering: titles, human-readable feature labels,
consistent font/style, higher resolution.

Also prints the exact predicted probabilities and top-driver SHAP values
used in the dissertation's results tables, so those figures
and those tables are guaranteed to come from the same run.

Output: results/figures_final/*.png
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_baselines_and_model import load_data
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH, add_grouped_cwe

RANDOM_SEED = 42
GLOBAL_SAMPLE_SIZE = 20000

OUT_DIR = config.ROOT_DIR / "results" / "figures_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NAMED_NO_EPSS_CVES = ["CVE-2017-0144", "CVE-2020-1472", "CVE-2019-0708"]
NAMED_WITH_EPSS_CVES = ["CVE-2021-44228", "CVE-2021-34527"]

CVE_LABELS = {
    "CVE-2017-0144": "EternalBlue",
    "CVE-2020-1472": "Zerologon",
    "CVE-2019-0708": "BlueKeep",
    "CVE-2021-44228": "Log4Shell",
    "CVE-2021-34527": "PrintNightmare",
}

PRETTY_FEATURE_NAMES = {
    "epss_score": "EPSS Score",
    "epss_percentile": "EPSS Percentile",
    "cvss_base_score": "CVSS Base Score",
    "cvss_exploitability_score": "CVSS Exploitability Score",
    "cvss_impact_score": "CVSS Impact Score",
    "cvss_version": "CVSS Version",
    "vulnerability_age_days": "Vulnerability Age (days)",
    "cwe_id_grouped": "CWE Category (Grouped)",
    "attack_vector": "Attack Vector",
    "attack_complexity": "Attack Complexity",
    "privileges_required": "Privileges Required",
    "user_interaction": "User Interaction",
    "scope": "Scope",
    "confidentiality_impact": "Confidentiality Impact",
    "integrity_impact": "Integrity Impact",
    "availability_impact": "Availability Impact",
    "system_criticality": "System Criticality",
    "internet_exposure": "Internet Exposure",
    "firewall_depth": "Firewall Depth",
}

FONT_FAMILY = ["Arial", "Liberation Sans", "DejaVu Sans"]


def apply_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": FONT_FAMILY,
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


def _prettify_one_label(lab, split_on_equals):
    if split_on_equals:
        stripped = lab.strip()
        leading_space = lab[: len(lab) - len(lab.lstrip(" "))]
        if " = " in stripped:
            value_part, name_part = stripped.rsplit(" = ", 1)
            name_part = PRETTY_FEATURE_NAMES.get(name_part, name_part)
            return f"{leading_space}{value_part} = {name_part}"
        return f"{leading_space}{PRETTY_FEATURE_NAMES.get(stripped, stripped)}"
    return PRETTY_FEATURE_NAMES.get(lab, lab)


def prettify_ytick_labels(ax, split_on_equals=False, all_axes_in_fig=None):
    axes_to_fix = all_axes_in_fig if all_axes_in_fig is not None else [ax]
    for a in axes_to_fix:
        labels = [t.get_text() for t in a.get_yticklabels()]
        new_labels = [_prettify_one_label(lab, split_on_equals) for lab in labels]
        a.set_yticklabels(new_labels)


def save_beeswarm(explainer, sample):
    print("Generating global SHAP beeswarm summary plot ...")
    global_shap = explainer(sample)

    fig = plt.figure(figsize=(12, 9))
    shap.plots.beeswarm(global_shap, show=False, max_display=len(MODEL_FEATURES_V3))
    ax = plt.gca()
    prettify_ytick_labels(ax)
    ax.set_xlabel("SHAP Value (Impact on Predicted KEV Probability)")
    ax.set_title("Figure: Global Feature Importance — XGBoost v3 (SHAP Beeswarm)", pad=14)
    plt.tight_layout()
    out_path = OUT_DIR / "01_shap_summary_beeswarm.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  saved {out_path}")
    return global_shap


def save_waterfall(explainer, X_row, cve_id, kev_label, proba, index, tag):
    shap_values = explainer(X_row)
    fig = plt.figure(figsize=(11, 7))
    shap.plots.waterfall(shap_values[0], show=False)
    ax = plt.gca()
    prettify_ytick_labels(ax, split_on_equals=True, all_axes_in_fig=fig.axes)
    friendly = CVE_LABELS.get(cve_id, "")
    friendly_str = f" ({friendly})" if friendly else ""
    fig.suptitle(
        f"Figure: SHAP Waterfall — {cve_id}{friendly_str}\n"
        f"KEV status = {'Confirmed exploited' if kev_label else 'Not in KEV'}, "
        f"Predicted P(KEV) = {proba:.4f}",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    out_path = OUT_DIR / f"{index:02d}_waterfall_{tag}_{cve_id}.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    drivers = top_drivers(shap_values, MODEL_FEATURES_V3)
    print(f"  {cve_id} ({friendly}): P={proba:.4f}  top drivers: {drivers}")
    return out_path, shap_values


def top_drivers(shap_values, feature_names, n=5):
    row = shap_values.values[0]
    order = sorted(range(len(row)), key=lambda i: abs(row[i]), reverse=True)[:n]
    return [(feature_names[i], round(float(row[i]), 4)) for i in order]


def save_dependence(global_shap, feat, index):
    fig = plt.figure(figsize=(9, 7))
    shap.plots.scatter(global_shap[:, feat], show=False)
    ax = plt.gca()
    pretty = PRETTY_FEATURE_NAMES.get(feat, feat)
    ax.set_xlabel(pretty)
    ax.set_ylabel(f"SHAP Value for {pretty}")
    ax.set_title(f"Figure: SHAP Dependence — {pretty}", pad=14)
    plt.tight_layout()
    out_path = OUT_DIR / f"{index:02d}_dependence_{feat}.png"
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"  saved {out_path}")


def main():
    apply_style()
    print("Loading v3 model and features ...")
    model = xgb.XGBClassifier()
    model.load_model(str(V3_MODEL_PATH))
    df = load_data()
    df = add_grouped_cwe(df)
    explainer = shap.TreeExplainer(model)

    sample = df[MODEL_FEATURES_V3].sample(n=GLOBAL_SAMPLE_SIZE, random_state=RANDOM_SEED)
    global_shap = save_beeswarm(explainer, sample)

    print("\nGenerating waterfalls for named well-known CVEs ...")
    idx = 2
    named_results = {}
    for cve_id in NAMED_NO_EPSS_CVES + NAMED_WITH_EPSS_CVES:
        row = df[df["cve_id"] == cve_id]
        if row.empty:
            print(f"  WARNING: {cve_id} not found - skipping")
            continue
        X_row = row[MODEL_FEATURES_V3]
        proba = model.predict_proba(X_row)[0, 1]
        out_path, shap_values = save_waterfall(
            explainer, X_row, cve_id, int(row["kev_label"].iloc[0]), proba, idx, "named"
        )
        named_results[cve_id] = {"proba": float(proba), "drivers": top_drivers(shap_values, MODEL_FEATURES_V3)}
        idx += 1

    print("\nGenerating dependence plots ...")
    dep_idx = idx
    for feat in ("epss_score", "cvss_base_score", "internet_exposure"):
        save_dependence(global_shap, feat, dep_idx)
        dep_idx += 1

    print("\nDone. All figures saved to", OUT_DIR)
    return named_results


if __name__ == "__main__":
    main()
