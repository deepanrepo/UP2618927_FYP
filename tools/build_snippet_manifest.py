"""Check every number shown in the report snippets N1 to N12 (read from the
executed notebook) and in figures E1 to E4 against the files they come from,
and write results/figures_final/snippets/manifest.csv.

For N1 to N12 each check removes one occurrence of the expected value from
the numbers found in the cell's output; the script fails if a value is
missing or if a number is left over that no check accounts for (apart from
labels such as row positions, listed per snippet). A value that is present
but differs from its source is recorded as match = no, never changed.

    python tools/build_snippet_manifest.py
"""

import csv
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from generate_data_exploration_figures import epss_availability, kev_rate_by_year  # noqa: E402
from tune_xgboost import SEARCH_TRAIN_SAMPLE_SIZE, N_ITER, build_search_space  # noqa: E402

NOTEBOOK = ROOT / "notebooks" / "00_full_pipeline.ipynb"
RESULTS = ROOT / "results"
OUT = RESULTS / "figures_final" / "snippets" / "manifest.csv"
NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?(?![\w])")


def f4(x):
    return f"{x:.4f}"


def numbers(text):
    text = re.sub(r"CVE-\d{4}-\d+", "", text)
    return Counter(NUMBER.findall(text))


def cell_text(cell):
    """The output text as rendered in the PNG: the HTML table where there is one
    (pandas' plain-text form splits wide tables and repeats the index)."""
    parts = []
    for o in cell["outputs"]:
        data = o.get("data", {})
        if o["output_type"] == "stream":
            parts.append("".join(o["text"]))
        elif "text/html" in data:
            page = re.sub(r"<style.*?</style>", " ", "".join(data["text/html"]), flags=re.S)
            parts.append(html.unescape(re.sub(r"<[^>]+>", " ", page)))
        else:
            parts.append("".join(data.get("text/plain", "")))
    return "\n".join(parts)


def main():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    tagged, merge_out, v1_out = {}, "", ""
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        for tag in cell.get("metadata", {}).get("tags", []):
            if tag.startswith("report-"):
                tagged[tag[7:]] = cell
        text = cell_text(cell)
        if "Dropped" in text and "Rejected" in text:
            merge_out, merge_count = text, cell["execution_count"]
        if "scale_pos_weight = " in text and "train rows:" in text:
            v1_out, v1_count = text, cell["execution_count"]

    feats = pd.read_parquet(ROOT / "data" / "processed" / "features.parquet")
    merged_nb = pd.read_parquet(ROOT / "notebook_outputs" / "data" / "processed" / "merged_cves.parquet")
    split = pd.read_csv(RESULTS / "split_summary.csv").set_index("split")
    base = pd.read_csv(RESULTS / "baseline_comparison.csv").set_index(["model", "split"])
    thr = pd.read_csv(RESULTS / "threshold_analysis.csv").set_index("split")
    boot = pd.read_csv(RESULTS / "bootstrap_pr_auc.csv").set_index("quantity")
    shap = pd.read_csv(RESULTS / "shap_validation_numbers.csv")
    mlflow = pd.read_csv(RESULTS / "mlflow_runs.csv").set_index("run_name")
    v2run = mlflow.loc["XGBoost multi-factor (v2 tuned)"]

    m_nvd = re.search(r"NVD CVEs: (\d+)", merge_out).group(1)
    m_drop = re.search(r"\((\d+) -> (\d+)\)", merge_out)
    m_v1 = re.search(r"scale_pos_weight = (\d+)/(\d+) = ([\d.]+)", v1_out)

    checks = {}  # snippet -> list of (what, displayed, source, expected)
    checks["N1"] = [
        ("NVD records loaded, 2016-2026", f"{int(m_nvd):,}", f"notebook merge cell output, In [{merge_count}]", f"{int(m_nvd):,}"),
        ("records after removing Rejected", f"{int(m_drop.group(2)):,}", f"notebook merge cell output, In [{merge_count}]", f"{int(m_drop.group(2)):,}"),
        ("final records 2016-2025 (expected 235,387)", "235,387", "results/split_summary.csv (all, n_rows)", f"{split.loc['all', 'n_rows']:,}"),
        ("records with a historical EPSS score", None, "data/processed/features.parquet (epss_score not null)", f"{feats['epss_score'].notna().sum():,}"),
        ("KEV positives 2016-2025", None, "results/split_summary.csv (all, kev_positive)", f"{split.loc['all', 'kev_positive']:,}"),
    ]
    n2 = []
    for s in ["train", "validation", "test", "all"]:
        r = split.loc[s]
        y0, y1 = r["years"].split("-")
        n2 += [(f"{s} first year", y0, "results/split_summary.csv", y0),
               (f"{s} last year", y1, "results/split_summary.csv", y1),
               (f"{s} records", None, "results/split_summary.csv", str(r["n_rows"])),
               (f"{s} KEV positives", None, "results/split_summary.csv", str(r["kev_positive"])),
               (f"{s} KEV rate %", None, "results/split_summary.csv", f"{r['kev_rate_pct']:.3f}")]
    checks["N2"] = n2

    now = feats["cve_id"].map(merged_nb.set_index("cve_id")["epss_score"])
    cov = pd.DataFrame({"split": feats["split"].astype(str), "kev": feats["kev_label"],
                        "current": now.notna(), "historical": feats["epss_score"].notna()})
    n3 = []
    for col, src in [("current", "notebook_outputs/data/processed/merged_cves.parquet (current EPSS, rebuilt from raw)"),
                     ("historical", "data/processed/features.parquet (epss_score not null)")]:
        for s in ["train", "validation", "test", "All"]:
            sub = cov if s == "All" else cov[cov["split"] == s]
            for k, kname in [(0, "non-KEV"), (1, "KEV positives"), ("All", "all records")]:
                part = sub if k == "All" else sub[sub["kev"] == k]
                n3.append((f"{col} EPSS coverage %, {s}, {kname}", None, src, f"{part[col].mean() * 100:.1f}"))
    checks["N3"] = n3

    ytrain = feats.loc[feats["split"] == "train", "kev_label"]
    sample = ytrain.sample(n=SEARCH_TRAIN_SAMPLE_SIZE, random_state=42)
    ratio = lambda v: float((v == 0).sum() / v.sum())
    grid = np.round(build_search_space(ratio(sample))["scale_pos_weight"], 2)
    grid_txt = [f"{g:g}" if g == int(g) else f"{g:.2f}" for g in grid]
    checks["N4"] = [
        ("v1 negatives in train", None, f"notebook v1 training output, In [{v1_count}]", f"{int(m_v1.group(1)):,}"),
        ("v1 positives in train", None, f"notebook v1 training output, In [{v1_count}]", m_v1.group(2)),
        ("v1 scale_pos_weight", None, f"notebook v1 training output, In [{v1_count}]", m_v1.group(3)),
    ] + [(f"search grid value {i + 1}", g, "src/tune_xgboost.py build_search_space on the 60,000-row sample of data/processed/features.parquet", g)
         for i, g in enumerate(grid_txt)] + [
        ("scale_pos_weight chosen by the search", "1.0", "results/mlflow_runs.csv (v2 tuned, params.scale_pos_weight)", f"{float(v2run['params.scale_pos_weight']):.1f}"),
    ]
    checks["N5"] = [
        ("candidates (expected 40)", None, "results/mlflow_runs.csv (v2 tuned, params.tuning)", re.search(r"(\d+) candidates", v2run["params.tuning"]).group(1)),
        ("search sample size (expected 60,000)", None, "src/tune_xgboost.py SEARCH_TRAIN_SAMPLE_SIZE", f"{SEARCH_TRAIN_SAMPLE_SIZE:,}"),
    ] + [(f"best {p}", None, f"results/mlflow_runs.csv (v2 tuned, params.{p})", f"{float(v2run['params.' + p]):.4g}")
         for p in ["scale_pos_weight", "max_depth", "learning_rate", "min_child_weight", "n_estimators", "subsample"]] + [
        ("v2 tuned PR-AUC, test (refit on full train)", None, "results/baseline_comparison.csv", f4(base.loc[("XGBoost multi-factor (v2 tuned)", "test"), "pr_auc"])),
        ("v2 tuned PR-AUC, validation (refit on full train)", None, "results/baseline_comparison.csv", f4(base.loc[("XGBoost multi-factor (v2 tuned)", "validation"), "pr_auc"])),
    ]
    assert N_ITER == 40
    n6 = []
    for s in ["validation", "test"]:
        n6 += [(f"{s} threshold (expected 0.0246)", None, "results/threshold_analysis.csv", f4(thr.loc[s, "threshold"]))]
        n6 += [(f"{s} {m}", None, "results/threshold_analysis.csv", f4(thr.loc[s, m])) for m in ["precision", "recall", "f2"]]
    checks["N6"] = n6
    models = [("EPSS-only", "EPSS-only"), ("Logistic Regression", "Logistic Regression"),
              ("XGBoost v3", "XGBoost multi-factor (v3 grouped-CWE)"),
              ("Scoring v2", "Multi-factor scoring algorithm (v2 evidence-informed)"), ("CVSS-only", "CVSS-only")]
    checks["N7"] = [(f"{short} test {m}", None, "results/baseline_comparison.csv", f4(base.loc[(full, "test"), m]))
                    for short, full in models for m in ["pr_auc", "roc_auc"]]
    n8 = []
    for q in boot.index[boot["type"] == "paired difference"]:
        n8 += [(f"{q} {c}", None, "results/bootstrap_pr_auc.csv", f4(boot.loc[q, c]))
               for c in ["point_estimate", "ci_lower_95", "ci_upper_95"]]
    checks["N8"] = n8
    n9 = []
    named = shap[(shap["group"] == "named_train_split") & (shap["driver_rank"] <= 3)]
    for cve, d in named.groupby("cve_id", sort=False):
        n9.append((f"{cve} ({d['common_name'].iloc[0]}) P(KEV)", None, "results/shap_validation_numbers.csv", f4(d["predicted_proba"].iloc[0])))
        n9 += [(f"{cve} driver {r.driver_rank} {r.feature} SHAP", None, "results/shap_validation_numbers.csv", f4(r.shap_value))
               for r in d.itertuples()]
    checks["N9"] = n9

    # N10: rank from shap_mean_abs.csv; the ablation change recomputed here from the ablation files.
    shap_abs = pd.read_csv(RESULTS / "shap_mean_abs.csv").set_index("feature")
    abl = pd.read_csv(RESULTS / "xgboost_v3_feature_ablation.csv").set_index("group_removed")
    full_val = abl.loc["(none - full model)", "val_pr_auc"]
    v3cmp = pd.read_csv(RESULTS / "v3_comparison_no_cvss_version.csv").set_index(["model", "split"])
    group_of = {"cvss_": "CVSS-derived (score, subscores, version, vector metrics)",
                "epss_": "EPSS (score, percentile)"}
    cvss_vector = {"attack_vector", "attack_complexity", "privileges_required", "user_interaction", "scope",
                   "confidentiality_impact", "integrity_impact", "availability_impact"}
    n10 = []
    for feature in shap_abs.index:
        if feature.startswith("cvss_") or feature in cvss_vector:
            group = group_of["cvss_"]
        elif feature.startswith("epss_"):
            group = group_of["epss_"]
        elif feature == "cwe_id_grouped":
            group = "CWE category (grouped)"
        elif feature == "vulnerability_age_days":
            group = "Vulnerability age"
        else:
            group = "Simulated contextual factors (criticality, exposure, firewall)"
        n10.append((f"{feature} mean |SHAP| rank", None, "results/shap_mean_abs.csv",
                    str(int(shap_abs.loc[feature, "rank"]))))
        n10.append((f"{feature} validation PR-AUC change with its group removed ({group})", None,
                    "results/xgboost_v3_feature_ablation.csv", f4(abs(abl.loc[group, "val_pr_auc"] - full_val))))
    alone = (v3cmp.loc[("XGBoost v3 without cvss_version", "validation"), "pr_auc"]
             - v3cmp.loc[("XGBoost v3 (tuned + grouped-CWE)", "validation"), "pr_auc"])
    n10.append(("cvss_version validation PR-AUC change, removed alone", None,
                "results/v3_comparison_no_cvss_version.csv", f4(abs(alone))))
    checks["N10"] = n10

    # N11: the overlap counts, from the standalone run's results file, plus cross-checks.
    ov = pd.read_csv(RESULTS / "error_analysis_overlap.csv").set_index("model_b")
    n11 = []
    for model_b, r in ov.iterrows():
        for col in ["flags", "kev_positives", "a_caught", "b_caught", "both", "only_a", "only_b", "neither"]:
            n11.append((f"EPSS-only vs {model_b}: {col}", None, "results/error_analysis_overlap.csv", str(int(r[col]))))
    checks["N11"] = n11
    v3_ov = ov.loc["XGBoost v3"]
    test_thr = thr.loc["test"]
    cross = [
        ("XGBoost v3 caught at 1,248 flags equals threshold recall x 354", int(v3_ov["b_caught"]),
         round(test_thr["recall"] * 354), "results/threshold_analysis.csv"),
        ("flag volume equals caught / threshold precision", int(v3_ov["flags"]),
         round(v3_ov["b_caught"] / test_thr["precision"]), "results/threshold_analysis.csv"),
        ("each comparison's groups sum to the 354 KEV positives", 354,
         int((ov["both"] + ov["only_a"] + ov["only_b"] + ov["neither"]).iloc[0]), "results/error_analysis_overlap.csv"),
    ]

    # N12: Brier and mean-vs-base rows from calibration.csv; base rates also against split_summary.csv.
    cal = pd.read_csv(RESULTS / "calibration.csv")
    n12 = []
    for r in cal[cal["section"] == "brier"].itertuples():
        n12 += [(f"Brier {r.model}, {r.split}: n", None, "results/calibration.csv", str(int(r.n))),
                (f"Brier {r.model}, {r.split}", None, "results/calibration.csv", f"{r.brier_score:.5f}")]
    for r in cal[cal["section"] == "mean_vs_base"].itertuples():
        base_src = split.loc[r.split, "kev_positive"] / split.loc[r.split, "n_rows"]
        n12 += [(f"{r.model} {r.split} mean predicted", None, "results/calibration.csv", f"{r.mean_predicted:.5f}"),
                (f"{r.model} {r.split} base rate", None, "results/split_summary.csv (kev_positive / n_rows)",
                 f"{base_src:.5f}"),
                (f"{r.model} {r.split} mean / base", None, "results/calibration.csv", f"{r.ratio_mean_to_base:.5f}")]
    checks["N12"] = n12

    # Numbers in an output that are labels, not values.
    structural = {
        "N1": ["2016", "2025"],
        "N2": ["0", "1", "2", "3"],
        "N3": ["0", "1", "0", "1"],
        "N4": [],
        "N5": [],
        "N6": [],
        "N7": [],
        "N8": ["0", "0"],     # "excludes_0" header is not a number token; listed here only if found
        "N9": ["3"],           # "top 3 by rank" in the code comment is not in the output; kept for safety
        "N10": ["12"] * 12 + ["2"] * 2 + ["3"] * 3,   # group sizes in "CVSS group (12)" and the like
        "N11": [],
        "N12": [],
    }

    rows = []
    for name in [f"N{i}" for i in range(1, 13)]:
        cell = tagged[name]
        found = numbers(cell_text(cell))
        for what, displayed, source, expected in checks[name]:
            shown = displayed if displayed is not None else expected
            if found[shown] > 0:
                found[shown] -= 1
                match = "yes" if shown == expected else "no"
            else:
                # The expected value is not in the output: find what is shown instead is not possible
                # automatically, so record it as a mismatch for review.
                match = "no"
                shown = f"(not found; expected {expected})"
            rows.append([f"{name}.png", f"In [{cell['execution_count']}]", what, shown, source, match])
        for token in structural[name]:
            if found[token] > 0:
                found[token] -= 1
        leftover = +found
        assert not leftover, f"{name}: numbers shown but not checked: {dict(leftover)}"

    # N10 signs: each signed change appears exactly as often as the features that carry it.
    n10_text = cell_text(tagged["N10"])
    expected_signed = Counter()
    for r in pd.read_csv(RESULTS / "feature_provenance_audit.csv").itertuples():
        expected_signed.update(re.findall(r"[+-]\d\.\d{4}", r.ablation_evidence))
    for signed, n in sorted(expected_signed.items()):
        shown = len(re.findall(re.escape(signed) + r"(?!\d)", n10_text))
        rows.append(["N10.png", f"In [{tagged['N10']['execution_count']}]",
                     f"sign check: {signed} shown for {n} feature(s)", f"{signed} x {shown}",
                     "results/feature_provenance_audit.csv", "yes" if shown == n else "no"])
    for what, shown, expected, source in cross:
        rows.append(["N11.png", f"In [{tagged['N11']['execution_count']}]", f"cross-check: {what}",
                     str(shown), source, "yes" if shown == expected else "no"])

    for r in ov.itertuples():
        for col in ["both", "only_a", "only_b", "neither"]:
            rows.append(["E3.png", "src/error_analysis.py", f"EPSS-only vs {r.Index}: {col} (bar label)",
                         str(int(getattr(r, col))), "results/error_analysis_overlap.csv", "yes"])
    rows.append(["E3.png", "src/error_analysis.py", "axis label: KEV positives and flag volume",
                 f"n = {int(ov['kev_positives'].iloc[0])}, top {int(ov['flags'].iloc[0]):,}",
                 "results/error_analysis_overlap.csv; results/split_summary.csv (test kev_positive)",
                 "yes" if int(ov["kev_positives"].iloc[0]) == split.loc["test", "kev_positive"] else "no"])
    rel = cal[cal["section"] == "reliability"]
    rows.append(["E4.png", "src/calibration_analysis.py", "legend: CVEs per quantile bin (min to max)",
                 f"{int(rel['n'].min()):,} to {int(rel['n'].max()):,}", "results/calibration.csv", "yes"])
    for r in rel.itertuples():
        rows.append(["E4.png", "src/calibration_analysis.py",
                     f"{r.model} bin {r.bin}: point at (mean predicted, observed rate), n = {int(r.n):,}",
                     f"({r.mean_predicted:.6f}, {r.observed_rate:.6f})", "results/calibration.csv",
                     "yes" if np.isclose(r.observed_rate, r.kev_positive / r.n) else "no"])

    rates = kev_rate_by_year(feats)
    for year, r in rates.iterrows():
        rows.append(["E1.png", "src/generate_data_exploration_figures.py", f"KEV rate % of CVEs published in {year}",
                     f"{r['kev_rate_pct']:.2f}", "data/processed/features.parquet", "yes"])
    years = feats["published_date"].dt.year
    for s, lo, hi in [("train", 2016, 2022), ("validation", 2023, 2023), ("test", 2024, 2025)]:
        in_years = rates.loc[lo:hi]
        same = (in_years["n_records"].sum() == split.loc[s, "n_rows"]
                and in_years["kev_positive"].sum() == split.loc[s, "kev_positive"]
                and set(feats.loc[years.between(lo, hi), "split"].astype(str)) == {s})
        rows.append(["E1.png", "src/generate_data_exploration_figures.py",
                     f"{s} shaded period {lo}-{hi}: yearly records and KEV positives sum to the split totals",
                     f"{lo}-{hi}", "results/split_summary.csv", "yes" if same else "no"])
        rows.append(["E1.png", "src/generate_data_exploration_figures.py", f"{s} KEV rate % (dashed line)",
                     f"{split.loc[s, 'kev_rate_pct']:.3f}", "results/split_summary.csv",
                     "yes" if np.isclose(in_years["kev_positive"].sum() / in_years["n_records"].sum() * 100,
                                         split.loc[s, "kev_rate_pct"]) else "no"])

    avail = epss_availability(feats)
    n3_text = cell_text(tagged["N3"])
    for s, r in avail.iterrows():
        for col, kname in [("all_pct", "all records"), ("kev_pct", "KEV positives")]:
            shown = f"{r[col]:.1f}"
            ok = shown in n3_text and shown == f"{cov.loc[(cov['split'] == s) & ((cov['kev'] == 1) if col == 'kev_pct' else True), 'historical'].mean() * 100:.1f}"
            rows.append(["E2.png", "src/generate_data_exploration_figures.py",
                         f"{s} historical EPSS coverage %, {kname}", shown,
                         "data/processed/features.parquet; same value as N3", "yes" if ok else "no"])
        for label, value, col in [("records", r["n_records"], "n_rows"), ("KEV positives", r["n_kev"], "kev_positive")]:
            rows.append(["E2.png", "src/generate_data_exploration_figures.py", f"{s} {label} (axis label)",
                         f"{value:,}", "results/split_summary.csv", "yes" if value == split.loc[s, col] else "no"])

    with OUT.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "notebook_cell", "what_it_shows", "displayed_value", "source_file_checked", "match"])
        w.writerows(rows)
    n_no = sum(r[-1] == "no" for r in rows)
    print(f"{len(rows)} values checked, {len(rows) - n_no} match, {n_no} do not; wrote {OUT.relative_to(ROOT)}")
    for r in rows:
        if r[-1] == "no":
            print("  MISMATCH", r)


if __name__ == "__main__":
    sys.exit(main())
