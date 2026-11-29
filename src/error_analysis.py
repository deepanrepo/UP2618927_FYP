"""Error analysis on the KEV-positive test vulnerabilities: which ones EPSS-only
and the trained models catch when each flags the same number of CVEs.

Flag volume: k = the number of test CVEs XGBoost v3 flags at its F2-optimal
threshold (results/threshold_analysis.csv, test row). Each score then flags
its own top k test CVEs. Ties at the cut-off are broken by cve_id (ascending)
so the result is deterministic; the number of CVEs tied at each cut-off score
is written next to the counts.

Scores, all on the test split and from existing project code only:
    EPSS-only            the historical epss_score column; CVEs without a score
                         cannot be flagged (they rank below every scored CVE)
    XGBoost v3           the saved model, models/xgboost_v3_grouped_cwe.model
    Logistic Regression  no saved model exists, so it is refit exactly as
                         train_sklearn_baselines.py does (same matrix, scaler,
                         settings and seed), as export_evaluation_curves.py
                         already does; the script fails unless the refit
                         reproduces the test and validation PR-AUC in
                         results/baseline_comparison.csv

No model is trained or tuned beyond that reproduction.

    python src/error_analysis.py

Output:
    results/error_analysis_overlap.csv    catches per comparison at k flags
    results/error_analysis_profiles.csv   the "only EPSS", "only v3", "neither"
        (and "both", "all") KEV positives of EPSS-only vs v3, counted by CVSS
        severity band, publication year, historical EPSS availability and the
        top 5 grouped CWE categories
    results/figures_final/snippets/E3.png  overlap of the KEV positives caught
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from generate_final_figures import FONT_FAMILY
from print_size import save_legible
from train_baselines_and_model import load_data
from train_sklearn_baselines import RANDOM_SEED, build_sklearn_matrix, split_xy
from train_v3_grouped_cwe import V3_MODEL_PATH, add_grouped_cwe, prepare_xy_v3

EVIDENCE_RESULTS_DIR = config.ROOT_DIR / "results"
EVIDENCE_FIG_DIR = config.ROOT_DIR / "results" / "figures_final" / "snippets"
BASELINE_PATH = EVIDENCE_RESULTS_DIR / "baseline_comparison.csv"
THRESHOLD_PATH = EVIDENCE_RESULTS_DIR / "threshold_analysis.csv"
OVERLAP_PATH = EVIDENCE_RESULTS_DIR / "error_analysis_overlap.csv"
PROFILES_PATH = EVIDENCE_RESULTS_DIR / "error_analysis_profiles.csv"

V3_ROW = "XGBoost multi-factor (v3 grouped-CWE)"
LR_ROW = "Logistic Regression"


def model_scores(df):
    """{(model, split): pd.Series of scores indexed like df} for v3, LR and EPSS-only,
    on the validation and test splits. Checks v3 and the LR refit against the
    stored PR-AUC values."""
    reported = pd.read_csv(BASELINE_PATH).set_index(["model", "split"])
    v3 = xgb.XGBClassifier()
    v3.load_model(str(V3_MODEL_PATH))

    X_raw, train_mask = build_sklearn_matrix(df)
    scaler = StandardScaler().fit(X_raw.loc[train_mask])
    X_scaled = pd.DataFrame(scaler.transform(X_raw), columns=X_raw.columns, index=X_raw.index)
    X_train, y_train = split_xy(X_scaled, df, train_mask, "train")
    lr = LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_SEED)
    lr.fit(X_train, y_train)

    scores = {}
    for split in ("validation", "test"):
        X, y = prepare_xy_v3(df, split)
        scores[("XGBoost v3", split)] = pd.Series(v3.predict_proba(X)[:, 1], index=X.index)
        X_lr, y_lr = split_xy(X_scaled, df, train_mask, split)
        scores[("Logistic Regression", split)] = pd.Series(lr.predict_proba(X_lr)[:, 1], index=X_lr.index)
        scores[("EPSS-only", split)] = df.loc[df["split"] == split, "epss_score"]
        for name, row in (("XGBoost v3", V3_ROW), ("Logistic Regression", LR_ROW)):
            s = scores[(name, split)]
            ap = average_precision_score(df.loc[s.index, "kev_label"], s)
            stored = reported.loc[(row, split), "pr_auc"]
            assert abs(ap - stored) < 1e-12, (name, split, ap, stored)
            print(f"  {name:<20} {split:<10} PR-AUC {ap:.6f} (stored {stored:.6f}): reproduced")
    return scores


def top_k(score, cve_id, k):
    """Index of the k highest scores; NaN scores are never flagged; ties broken by cve_id."""
    frame = pd.DataFrame({"score": score, "cve_id": cve_id.loc[score.index]}).dropna(subset=["score"])
    frame = frame.sort_values(["score", "cve_id"], ascending=[False, True])
    flagged = frame.iloc[:k]
    cutoff = flagged["score"].iloc[-1]
    return set(flagged.index), cutoff, int((frame["score"] == cutoff).sum())


def flag_volume(df, v3_test):
    threshold = pd.read_csv(THRESHOLD_PATH).set_index("split").loc["test", "threshold"]
    return int((v3_test >= threshold).sum()), float(threshold)


def overlap_row(df, name_a, score_a, name_b, score_b, k):
    test = df[df["split"] == "test"]
    positives = set(test.index[test["kev_label"] == 1])
    flags_a, cut_a, ties_a = top_k(score_a, df["cve_id"], k)
    flags_b, cut_b, ties_b = top_k(score_b, df["cve_id"], k)
    a, b = positives & flags_a, positives & flags_b
    row = {
        "comparison": f"{name_a} vs {name_b}", "model_a": name_a, "model_b": name_b,
        "flags": k, "kev_positives": len(positives),
        "a_caught": len(a), "b_caught": len(b), "both": len(a & b),
        "only_a": len(a - b), "only_b": len(b - a), "neither": len(positives - a - b),
        "a_cutoff_score": cut_a, "a_rows_tied_at_cutoff": ties_a,
        "b_cutoff_score": cut_b, "b_rows_tied_at_cutoff": ties_b,
    }
    groups = {"all KEV positives": positives, "both": a & b, f"only {name_a}": a - b,
              f"only {name_b}": b - a, "neither": positives - a - b}
    return row, groups


def profile(df, comparison, groups):
    rows = []
    severity = df["cvss_base_severity"].astype(object).fillna("none (no CVSS v3)")
    year = df["published_date"].dt.year.astype(str)
    epss = np.where(df["epss_score"].notna(), "yes", "no")
    epss = pd.Series(epss, index=df.index)
    cwe = df["cwe_id_grouped"].astype(object).fillna("missing")
    for group, idx in groups.items():
        idx = sorted(idx)
        for dimension, values in (("cvss_severity_band", severity), ("publication_year", year),
                                  ("historical_epss_score", epss)):
            counts = values.loc[idx].value_counts()
            for category in sorted(counts.index):
                rows.append([comparison, group, len(idx), dimension, category, int(counts[category])])
        counts = cwe.loc[idx].value_counts()
        counts = counts.sort_index().sort_values(ascending=False, kind="stable")
        top = counts.iloc[:5]
        for rank, (category, n) in enumerate(top.items(), start=1):
            rows.append([comparison, group, len(idx), f"cwe_group_top5", f"{rank}. {category}", int(n)])
        rest = counts.iloc[5:]
        if len(rest):
            rows.append([comparison, group, len(idx), "cwe_group_top5",
                         f"all other ({len(rest)} groups)", int(rest.sum())])
    return pd.DataFrame(rows, columns=["comparison", "group", "group_size", "dimension", "category", "count"])


def style():
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONT_FAMILY, "font.size": 10,
                         "figure.facecolor": "white", "savefig.facecolor": "white"})


def figure_e3(overlap):
    """Stacked bar per comparison: the KEV positives split into caught by both,
    only EPSS-only, only the model, neither."""
    style()
    fs = 10
    segments = [("both", "Caught by both", "#2C4A6E"), ("only_a", "Only EPSS-only", "#7A9CC6"),
                ("only_b", "Only the model", "#B5651D"), ("neither", "Caught by neither", "#D9D9D9")]
    fig, ax = plt.subplots(figsize=(6.3, 2.6))
    labels = [f"EPSS-only vs\n{r.model_b}" for r in overlap.itertuples()]
    y = np.arange(len(overlap))[::-1]
    left = np.zeros(len(overlap))
    for col, label, colour in segments:
        vals = overlap[col].to_numpy()
        ax.barh(y, vals, left=left, color=colour, edgecolor="#333333", linewidth=0.6, height=0.55, label=label)
        for yi, l, v in zip(y, left, vals):
            if v >= 12:
                ax.text(l + v / 2, yi, str(v), ha="center", va="center", fontsize=fs - 0.5,
                        color="white" if colour in ("#2C4A6E", "#B5651D") else "#222222")
            elif v > 0:
                ax.text(l + v / 2, yi + 0.36, str(v), ha="center", va="bottom", fontsize=fs - 0.5, color="#222222")
        left += vals
    n = int(overlap["kev_positives"].iloc[0])
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=fs - 0.5)
    ax.set_xlim(0, n)
    ax.set_xlabel(f"KEV-positive test vulnerabilities (n = {n}), each score flagging its top "
                  f"{int(overlap['flags'].iloc[0]):,}", fontsize=fs)
    ax.tick_params(axis="x", labelsize=fs - 0.5)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.38), ncol=4, frameon=False, fontsize=fs - 0.5,
              handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    return fig


def main():
    df = add_grouped_cwe(load_data())
    scores = model_scores(df)
    k, threshold = flag_volume(df, scores[("XGBoost v3", "test")])
    print(f"flag volume: XGBoost v3 flags {k:,} test CVEs at threshold {threshold:.6f}")

    epss = scores[("EPSS-only", "test")]
    v3_row, v3_groups = overlap_row(df, "EPSS-only", epss, "XGBoost v3", scores[("XGBoost v3", "test")], k)
    lr_row, _ = overlap_row(df, "EPSS-only", epss, "Logistic Regression", scores[("Logistic Regression", "test")], k)
    overlap = pd.DataFrame([v3_row, lr_row])
    overlap.to_csv(OVERLAP_PATH, index=False)
    print(overlap.drop(columns=["model_a", "model_b"]).set_index("comparison").T.to_string())

    profiles = profile(df, v3_row["comparison"], v3_groups)
    profiles.to_csv(PROFILES_PATH, index=False)
    print(f"saved {OVERLAP_PATH.name} and {PROFILES_PATH.name} ({len(profiles)} profile rows)")

    EVIDENCE_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig = figure_e3(overlap)
    print(save_legible(fig, EVIDENCE_FIG_DIR / "E3.png", dpi=300, bbox_inches="tight", pad_inches=0.05))
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
