"""The five dissertation figures, regenerated without any title inside the
image (the Word captions carry the titles), and with every text legible when
the image is printed 15 cm wide (at least 9 pt; see print_size.py).

    Figure 4.1  pipeline architecture   redrawn here; same boxes, text and
                                        arrows as the image in the dissertation,
                                        which had no script in the repo
    Figure 5.1  model comparison        redrawn here from the test rows of
                                        results/baseline_comparison.csv; same
                                        bars, values, colours, reference lines
                                        and legend as the dissertation image
                                        (which showed "Figure 2." as a title)
    Figure 5.2  Log4Shell waterfall     same calls as generate_final_figures.py
    Figure 5.3  internet_exposure       (v3 model, same CVE, same 20,000-row
                dependence              sample and seed), minus the title lines
    Figure 5.4  global SHAP summary

    python src/generate_untitled_figures.py

Output: results/figures_final/untitled/*.png (300 dpi)
"""

import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
import xgboost as xgb
from matplotlib.patches import FancyBboxPatch, Patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from generate_final_figures import (GLOBAL_SAMPLE_SIZE, PRETTY_FEATURE_NAMES, RANDOM_SEED, apply_style,
                                    prettify_ytick_labels)
from print_size import save_legible
from train_baselines_and_model import RESULTS_PATH, load_data
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH, add_grouped_cwe

OUT_DIR = config.ROOT_DIR / "results" / "figures_final" / "untitled"
DPI = 300

# Model comparison: (label on the axis, row in baseline_comparison.csv)
COMPARISON = [
    ("CVSS-only", "CVSS-only"),
    ("EPSS-only", "EPSS-only"),
    ("Logistic\nRegression", "Logistic Regression"),
    ("Random Forest\n(unweighted)", "Random Forest"),
    ("Random Forest\n(balanced)", "Random Forest (class_weight=balanced)"),
    ("XGBoost v1\n(untuned)", "XGBoost multi-factor"),
    ("XGBoost v2\n(tuned)", "XGBoost multi-factor (v2 tuned)"),
    ("XGBoost v3\n(grouped CWE)", "XGBoost multi-factor (v3 grouped-CWE)"),
    ("XGBoost v4\n(EPSS + age)", "XGBoost v4 (EPSS + age only)"),
    ("XGBoost v4b\n(+ CVSS base)", "XGBoost v4b (EPSS + age + cvss_base_score)"),
    ("Scoring\nalgorithm v1", "Multi-factor scoring algorithm"),
    ("Scoring\nalgorithm v2", "Multi-factor scoring algorithm (v2 evidence-informed)"),
]
C_EPSS, C_LR, C_V3, C_OTHER, C_EDGE = "#2C4A6E", "#5B7FA6", "#B5651D", "#B0B0B0", "#333333"
HIGHLIGHT = {"EPSS-only": C_EPSS, "Logistic Regression": C_LR, "XGBoost multi-factor (v3 grouped-CWE)": C_V3}
SPEC_ROC_TARGET = 0.75

FS = 10        # base font size; figures are drawn at about print width


def model_comparison():
    test = pd.read_csv(RESULTS_PATH).query("split == 'test'").set_index("model")
    labels = [lab for lab, _ in COMPARISON]
    keys = [key for _, key in COMPARISON]
    colours = [HIGHLIGHT.get(k, C_OTHER) for k in keys]
    x = range(len(keys))

    fig, (ax_pr, ax_roc) = plt.subplots(2, 1, figsize=(6.6, 7.6), sharex=True)
    for ax, metric, ylabel, ylim, fmt_offset in (
            (ax_pr, "pr_auc", "PR-AUC (test)", (0, 0.32), 0.005),
            (ax_roc, "roc_auc", "ROC-AUC (test)", (0, 1.0), 0.015)):
        values = [float(test.loc[k, metric]) for k in keys]
        ax.bar(x, values, width=0.68, color=colours, edgecolor=C_EDGE, linewidth=0.8, zorder=3)
        for xi, v in zip(x, values):
            ax.text(xi, v + fmt_offset, f"{v:.3f}", ha="center", va="bottom", fontsize=FS - 0.4,
                    color="#222222")
        ax.set_ylabel(ylabel, fontsize=FS + 1, fontweight="bold")
        ax.set_ylim(*ylim)
        ax.grid(axis="y", linestyle=":", color="#BBBBBB", linewidth=0.7, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=FS)

    epss_pr = float(test.loc["EPSS-only", "pr_auc"])
    ax_pr.axhline(epss_pr, color="#7A8A9A", linestyle="--", linewidth=1.1, zorder=2)
    ax_pr.text(len(keys) - 0.5, epss_pr + 0.006, "EPSS-only (best PR-AUC)", ha="right", va="bottom",
               fontsize=FS - 0.4, style="italic", color=C_EPSS)
    ax_roc.axhline(SPEC_ROC_TARGET, color="#999999", linestyle="--", linewidth=1.1, zorder=2)
    # Placed above the three bars that sit below the target (Random Forest x2,
    # XGBoost v1), so it does not cross any bar.
    ax_roc.text(4.0, SPEC_ROC_TARGET + 0.02, f"project specification\ntarget ({SPEC_ROC_TARGET})",
                ha="center", va="bottom", fontsize=FS - 0.4, style="italic", color="#666666",
                linespacing=1.1)

    ax_roc.set_xticks(list(x))
    ax_roc.set_xticklabels(labels, rotation=50, ha="right", rotation_mode="anchor", fontsize=FS - 0.4,
                           linespacing=1.0)
    ax_roc.set_xlim(-0.6, len(keys) - 0.4)

    handles = [Patch(facecolor=C_EPSS, edgecolor=C_EDGE, label="EPSS-only (strongest single baseline)"),
               Patch(facecolor=C_LR, edgecolor=C_EDGE, label="Logistic Regression"),
               Patch(facecolor=C_V3, edgecolor=C_EDGE, label="XGBoost v3 (primary classifier)"),
               Patch(facecolor=C_OTHER, edgecolor=C_EDGE, label="Other models")]
    fig.tight_layout(h_pad=1.2, rect=(0, 0.075, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=FS - 0.4,
               bbox_to_anchor=(0.5, 0.0), columnspacing=1.2, handlelength=1.6)
    return fig


def pipeline_diagram():
    W, H = 6.3, 9.5
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)          # y measured downwards from the top, in inches
    ax.axis("off")

    label_kw = dict(fontsize=FS - 0.4, style="italic", color="#777777", ha="left", va="bottom", zorder=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
    arrow_kw = dict(arrowstyle="-|>", color="#555555", lw=1.3, mutation_scale=11, shrinkA=0, shrinkB=0)

    def box(x0, y0, w, h, title, sub, emph=False, dashed=False, wrap=60):
        face, edge = ("#E8EEF4", C_EPSS) if emph else ("#F5F5F5", C_EDGE)
        text_colour, sub_colour = "#141414", "#444444"
        if dashed:
            face, edge, text_colour, sub_colour = "white", "#888888", "#555555", "#777777"
        ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.06",
                                    facecolor=face, edgecolor=edge, linewidth=1.4,
                                    linestyle=(0, (4, 3)) if dashed else "-"))
        sub = "\n".join(textwrap.wrap(sub, wrap))
        n_sub = sub.count("\n") + 1
        cx = x0 + w / 2
        title_y = y0 + h / 2 - 0.085 * n_sub
        ax.text(cx, title_y, title, ha="center", va="center", fontsize=FS + 0.5, fontweight="bold",
                color=text_colour)
        ax.text(cx, title_y + 0.17, sub, ha="center", va="top", fontsize=FS - 0.4, color=sub_colour,
                linespacing=1.25)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=arrow_kw)

    bw, gap, left = 1.9, 0.2, 0.15
    cols = [left + i * (bw + gap) for i in range(3)]
    centres = [c + bw / 2 for c in cols]
    narrow_x0, narrow_w = 0.55, W - 1.1
    wide_x0, wide_w = left, 3 * bw + 2 * gap

    y = 0.5
    ax.text(left, y - 0.2, "Data Sources", **label_kw)
    for c, (t, s) in zip(cols, [("NVD", "CVE metadata + CVSS"), ("EPSS", "historical snapshots"),
                                ("CISA KEV", "ground-truth label")]):
        box(c, y, bw, 0.7, t, s, wrap=26)
    src_bottom = y + 0.7

    y = src_bottom + 0.75
    ax.text(left, y - 0.2, "Feature Engineering", **label_kw)
    for cx in centres:
        arrow(cx, src_bottom, cx, y)
    arrow(centres[0] + 0.2, src_bottom, W / 2 - 0.08, y)
    arrow(centres[2] - 0.2, src_bottom, W / 2 + 0.08, y)
    box(narrow_x0, y, narrow_w, 0.95, "Feature Engineering",
        "temporal EPSS lookup · simulated contextual factors · CWE grouping → 19 features", emph=True, wrap=58)
    fe_bottom = y + 0.95

    y = fe_bottom + 0.75
    ax.text(left, y - 0.2, "Temporal Split (publication year)", **label_kw)
    arrow(W / 2, fe_bottom, W / 2, y)
    for c, (t, s) in zip(cols, [("Train", "2016–2022"), ("Validation", "2023"), ("Test", "2024–2025")]):
        box(c, y, bw, 0.7, t, s)
    split_bottom = y + 0.7

    y = split_bottom + 0.75
    ax.text(left, y - 0.2, "Models Trained & Compared", **label_kw)
    for cx in centres:
        arrow(cx, split_bottom, cx, y)
    box(wide_x0, y, wide_w, 1.0, "Baselines, Classifiers & Scoring Algorithm",
        "CVSS-only · EPSS-only · Logistic Regression · Random Forest · XGBoost v1–v3 · "
        "Multi-factor Scoring v1–v2", emph=True, wrap=62)
    model_bottom = y + 1.0

    y = model_bottom + 0.75
    ax.text(left, y - 0.2, "Explainability", **label_kw)
    arrow(W / 2, model_bottom, W / 2, y)
    box(narrow_x0, y, narrow_w, 1.0, "SHAP Validation (TreeSHAP)",
        "checked against 5 known exploited CVEs: EternalBlue, Zerologon, BlueKeep, Log4Shell, PrintNightmare",
        wrap=58)
    shap_bottom = y + 1.0

    y = shap_bottom + 0.75
    ax.text(left, y - 0.2, "Demonstration mechanism (not primary deliverable)", **label_kw)
    arrow(W / 2, shap_bottom, W / 2, y)
    box(narrow_x0, y, narrow_w, 0.8, "FastAPI + React Dashboard",
        "live-scores XGBoost v3 with a SHAP endpoint", dashed=True)
    return fig


def shap_figures():
    """Same rendering calls as generate_final_figures.py, without titles."""
    model = xgb.XGBClassifier()
    model.load_model(str(V3_MODEL_PATH))
    df = add_grouped_cwe(load_data())
    explainer = shap.TreeExplainer(model)
    sample = df[MODEL_FEATURES_V3].sample(n=GLOBAL_SAMPLE_SIZE, random_state=RANDOM_SEED)
    global_shap = explainer(sample)

    figs = {}
    fig = plt.figure(figsize=(12, 9))
    shap.plots.beeswarm(global_shap, show=False, max_display=len(MODEL_FEATURES_V3))
    ax = plt.gca()
    prettify_ytick_labels(ax)
    ax.set_xlabel("SHAP value (log-odds)")
    plt.tight_layout()
    figs["fig5_4_shap_summary_beeswarm.png"] = plt.gcf()

    cve_id = "CVE-2021-44228"
    row = df[df["cve_id"] == cve_id]
    X_row = row[MODEL_FEATURES_V3]
    proba = float(model.predict_proba(X_row)[0, 1])
    fig = plt.figure(figsize=(11, 7))
    shap.plots.waterfall(explainer(X_row)[0], show=False)
    prettify_ytick_labels(plt.gca(), split_on_equals=True, all_axes_in_fig=plt.gcf().axes)
    plt.tight_layout()
    figs[f"fig5_2_waterfall_{cve_id}.png"] = plt.gcf()

    feat = "internet_exposure"
    fig = plt.figure(figsize=(9, 7))
    shap.plots.scatter(global_shap[:, feat], show=False)
    ax = plt.gca()
    pretty = PRETTY_FEATURE_NAMES.get(feat, feat)
    ax.set_xlabel(pretty)
    ax.set_ylabel(f"SHAP Value for {pretty}")
    plt.tight_layout()
    figs[f"fig5_3_dependence_{feat}.png"] = plt.gcf()
    print(f"  {cve_id}: P(KEV) = {proba:.4f}")
    return figs


def main():
    apply_style()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    figs = {"fig4_1_pipeline_architecture.png": pipeline_diagram(),
            "fig5_1_model_comparison.png": model_comparison()}
    figs.update(shap_figures())
    for name in sorted(figs):
        fig = figs[name]
        for a in fig.axes:
            assert not a.get_title(), (name, a.get_title())
        assert not (fig._suptitle and fig._suptitle.get_text()), name
        summary = save_legible(fig, OUT_DIR / name, dpi=DPI, bbox_inches="tight", pad_inches=0.06)
        plt.close(fig)
        print(f"  {name:<42} width {summary['saved_width_in']:.2f} in, smallest axis/tick label "
              f"{summary['min_axis_or_tick_pt']} pt, smallest text {summary['min_any_text_pt']} pt at 15 cm")


if __name__ == "__main__":
    main()
