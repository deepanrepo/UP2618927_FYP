"""Calibration of XGBoost v3 and Logistic Regression, plus the Brier score of
EPSS-only read as a probability. Scores come from error_analysis.model_scores
(the saved v3 model and the reproduced Logistic Regression refit; nothing is
trained or tuned).

    reliability   test split, 10 quantile bins of predicted probability per
                  model (pandas qcut); per bin: count, KEV positives, mean
                  predicted probability, observed KEV rate
    brier         test split: v3 and LR on all 88,119 rows; EPSS-only on the
                  rows that have a historical EPSS score, and v3 and LR on
                  those same rows for a like-for-like comparison; plus the
                  Brier score of a constant prediction at the test base rate,
                  as a reference
    mean_vs_base  validation and test: mean predicted probability against the
                  observed KEV rate, for v3 and LR

    python src/calibration_analysis.py

Output:
    results/calibration.csv
    results/figures_final/snippets/E4.png   reliability curves, log scale on
                                            both axes
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from error_analysis import EVIDENCE_FIG_DIR, EVIDENCE_RESULTS_DIR, model_scores, style
from print_size import save_legible
from train_baselines_and_model import load_data
from train_v3_grouped_cwe import add_grouped_cwe

CALIBRATION_PATH = EVIDENCE_RESULTS_DIR / "calibration.csv"
N_BINS = 10
CALIBRATED_MODELS = ("XGBoost v3", "Logistic Regression")


def brier(y, p):
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def calibration_table(df, scores):
    rows = []
    for model in CALIBRATED_MODELS:
        p = scores[(model, "test")]
        y = df.loc[p.index, "kev_label"]
        bins = pd.qcut(p, N_BINS, labels=False)
        for b in range(N_BINS):
            m = bins == b
            rows.append({"section": "reliability", "model": model, "split": "test", "bin": str(b + 1),
                         "n": int(m.sum()), "kev_positive": int(y[m].sum()),
                         "p_min": float(p[m].min()), "p_max": float(p[m].max()),
                         "mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean())})

    test_y = df.loc[df["split"] == "test", "kev_label"]
    has_epss = df.loc[test_y.index, "epss_score"].notna()
    for model in CALIBRATED_MODELS:
        p = scores[(model, "test")]
        rows.append({"section": "brier", "model": model, "split": "test", "bin": "all",
                     "n": len(p), "kev_positive": int(test_y.loc[p.index].sum()),
                     "brier_score": brier(test_y.loc[p.index], p)})
    epss = scores[("EPSS-only", "test")][has_epss]
    for model, p in (("EPSS-only", epss),
                     ("XGBoost v3", scores[("XGBoost v3", "test")][has_epss]),
                     ("Logistic Regression", scores[("Logistic Regression", "test")][has_epss])):
        rows.append({"section": "brier", "model": model, "split": "test, rows with EPSS", "bin": "all",
                     "n": len(p), "kev_positive": int(test_y.loc[p.index].sum()),
                     "brier_score": brier(test_y.loc[p.index], p)})
    base = test_y.mean()
    rows.append({"section": "brier", "model": "constant at test base rate", "split": "test", "bin": "all",
                 "n": len(test_y), "kev_positive": int(test_y.sum()),
                 "brier_score": brier(test_y, np.full(len(test_y), base))})

    for split in ("validation", "test"):
        for model in CALIBRATED_MODELS:
            p = scores[(model, split)]
            y = df.loc[p.index, "kev_label"]
            rows.append({"section": "mean_vs_base", "model": model, "split": split, "bin": "all",
                         "n": len(p), "kev_positive": int(y.sum()),
                         "mean_predicted": float(p.mean()), "base_rate": float(y.mean()),
                         "ratio_mean_to_base": float(p.mean() / y.mean())})
    cols = ["section", "model", "split", "bin", "n", "kev_positive", "p_min", "p_max", "mean_predicted",
            "observed_rate", "base_rate", "ratio_mean_to_base", "brier_score"]
    return pd.DataFrame(rows).reindex(columns=cols)


def figure_e4(table):
    """Reliability curves on log-log axes. A bin with no KEV positive has an
    observed rate of 0, which a log axis cannot show; such bins are drawn as
    open markers on the bottom edge and counted in the legend."""
    style()
    fs = 10
    rel = table[table["section"] == "reliability"]
    fig, ax = plt.subplots(figsize=(6.3, 4.2))
    lo, hi = 1e-5, 1e-1
    floor = lo
    # Every point must lie inside the axes (a clipped bin would silently vanish).
    assert rel["mean_predicted"].between(lo, hi).all(), rel["mean_predicted"].describe()
    assert rel.loc[rel["observed_rate"] > 0, "observed_rate"].between(lo, hi).all()
    ax.plot([lo, hi], [lo, hi], color="#888888", linestyle="--", linewidth=1.0, label="Perfect calibration", zorder=1)
    styles = {"XGBoost v3": ("#B5651D", "o"), "Logistic Regression": ("#5B7FA6", "s")}
    for model, (colour, marker) in styles.items():
        d = rel[rel["model"] == model]
        pos = d[d["observed_rate"] > 0]
        zero = d[d["observed_rate"] == 0]
        label = model if zero.empty else f"{model} ({len(zero)} bin{'s' if len(zero) > 1 else ''} with 0 KEV, on the axis)"
        ax.plot(pos["mean_predicted"], pos["observed_rate"], color=colour, marker=marker, markersize=5.5,
                linewidth=1.4, label=label, zorder=3)
        if not zero.empty:
            ax.scatter(zero["mean_predicted"], [floor] * len(zero), facecolors="white", edgecolors=colour,
                       marker=marker, s=34, linewidths=1.3, zorder=4, clip_on=False)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("Mean predicted probability in the bin (log scale)", fontsize=fs + 0.5)
    ax.set_ylabel("Observed KEV rate in the bin (log scale)", fontsize=fs + 0.5)
    ax.tick_params(labelsize=fs - 0.5)
    ax.grid(which="major", linestyle=":", color="#BBBBBB", linewidth=0.7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    n_min, n_max = int(rel["n"].min()), int(rel["n"].max())
    ax.legend(loc="upper left", frameon=False, fontsize=fs - 0.5, title_fontsize=fs - 0.5,
              title=f"Test split, {N_BINS} quantile bins per model ({n_min:,} to {n_max:,} CVEs each)")
    fig.tight_layout()
    return fig


def main():
    df = add_grouped_cwe(load_data())
    scores = model_scores(df)
    table = calibration_table(df, scores)
    table.to_csv(CALIBRATION_PATH, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))
    EVIDENCE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = figure_e4(table)
    print(save_legible(fig, EVIDENCE_FIG_DIR / "E4.png", dpi=300, bbox_inches="tight", pad_inches=0.05))
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
