"""Feature provenance audit: one row per XGBoost v3 feature (19), recording
where the value comes from, whether it is known when the CVE is published,
how it could carry information from after publication, and the existing
evidence about it.

The source, known-at-publication judgement and later-information route are
written from how the pipeline builds each feature (merge_datasets.py,
feature_engineering.py, train_v3_grouped_cwe.py); the data is fetched as it
stands in 2026, not as it stood at publication. Every number is read from an
existing results file when the script runs; nothing is computed afresh:

    mean_abs_shap, rank    results/shap_mean_abs.csv
    ablation_evidence      results/xgboost_v3_feature_ablation.csv: validation
                           PR-AUC with the feature's group removed minus the
                           full model's (positive = removing it helped). For
                           cvss_version also the single-feature retrain,
                           results/v3_comparison_no_cvss_version.csv
    other_evidence         the other existing checks, each citing its file;
                           "not tested" where there is none

    python src/feature_provenance_audit.py

Output: results/feature_provenance_audit.csv
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from train_v3_grouped_cwe import MODEL_FEATURES_V3

AUDIT_RESULTS_DIR = config.ROOT_DIR / "results"
AUDIT_PATH = AUDIT_RESULTS_DIR / "feature_provenance_audit.csv"

NVD_CVSS = "NVD (CVSS v3.x base metrics; v3.1 preferred over v3.0, NVD's own score preferred)"
NVD_SCORE_TIMING = ("NVD often adds or revises CVSS after publication; the value is as fetched in 2026, "
                    "not as at publication")
NVD_SCORE_ROUTE = ("NVD analysis or re-analysis after publication can add or change the value; the "
                   "pipeline stores the current value")

# feature -> (source, known_at_publication, reason, later_information_route)
PROVENANCE = {
    "cvss_base_score": (NVD_CVSS, "partly", NVD_SCORE_TIMING, NVD_SCORE_ROUTE),
    "cvss_exploitability_score": (NVD_CVSS, "partly", NVD_SCORE_TIMING, NVD_SCORE_ROUTE),
    "cvss_impact_score": (NVD_CVSS, "partly", NVD_SCORE_TIMING, NVD_SCORE_ROUTE),
    "epss_score": (
        "EPSS (monthly historical snapshot nearest to publication + 30 days; none before the 14 Apr 2021 launch)",
        "partly",
        "known about 30 days after publication, not at it; missing for CVEs published before EPSS existed",
        "exploitation activity seen in the weeks between publication and the snapshot date is already in the score",
    ),
    "epss_percentile": (
        "EPSS (same snapshot as epss_score)",
        "partly",
        "as epss_score: known about 30 days after publication",
        "as epss_score",
    ),
    "vulnerability_age_days": (
        "derived: days from NVD published_date to the end of the CVE's own split "
        "(2022-12-31, 2023-12-31 or 2025-12-31)",
        "no",
        "zero at publication by definition; it measures time elapsed afterwards",
        "age is the time a CVE has had to be exploited and added to KEV before the label is read, "
        "so it can carry label-timing information",
    ),
    "cvss_version": (
        "NVD (version of the CVSS record NVD holds today)",
        "partly",
        "the version is set by NVD's latest analysis, which can move a CVE from 3.0 to 3.1 after publication",
        "re-analysis after publication changes the version, and CVEs that attract attention after "
        "publication may be re-analysed more often",
    ),
    "cwe_id_grouped": (
        "NVD CWE (CNA or NVD assigned), grouped: the 20 most frequent CWEs in train kept, the rest "
        "collapsed into CWE_Other_Grouped",
        "partly",
        "a CWE is often given at publication, but NVD can add or replace it later; value as fetched in 2026",
        "later NVD reclassification, including replacing a no-information placeholder",
    ),
    "system_criticality": (
        "simulated (seed 42; Low 25%, Medium 50%, High 25%, drawn independently of the CVE)",
        "yes",
        "a random draw that uses no CVE data",
        "none identified",
    ),
    "internet_exposure": (
        "simulated (seed 42), conditioned on the NVD attack_vector",
        "partly",
        "random, but its probability depends on attack_vector, so it inherits attack_vector's timing",
        "only through attack_vector",
    ),
    "firewall_depth": (
        "simulated (seed 42; None 20%, Standard 55%, Hardened 25%, drawn independently of the CVE)",
        "yes",
        "a random draw that uses no CVE data",
        "none identified",
    ),
}
for vector_metric in ("attack_vector", "attack_complexity", "privileges_required", "user_interaction",
                      "scope", "confidentiality_impact", "integrity_impact", "availability_impact"):
    PROVENANCE[vector_metric] = (f"{NVD_CVSS}, vector metric", "partly", NVD_SCORE_TIMING, NVD_SCORE_ROUTE)

# Ablation group of each feature (names as in xgboost_v3_feature_ablation.csv) and a short label.
GROUP_OF = {}
for f in ("cvss_base_score", "cvss_exploitability_score", "cvss_impact_score", "cvss_version", "attack_vector",
          "attack_complexity", "privileges_required", "user_interaction", "scope", "confidentiality_impact",
          "integrity_impact", "availability_impact"):
    GROUP_OF[f] = ("CVSS-derived (score, subscores, version, vector metrics)", "CVSS group (12)")
for f in ("epss_score", "epss_percentile"):
    GROUP_OF[f] = ("EPSS (score, percentile)", "EPSS group (2)")
GROUP_OF["cwe_id_grouped"] = ("CWE category (grouped)", "alone")
GROUP_OF["vulnerability_age_days"] = ("Vulnerability age", "alone")
for f in ("system_criticality", "internet_exposure", "firewall_depth"):
    GROUP_OF[f] = ("Simulated contextual factors (criticality, exposure, firewall)", "simulated group (3)")


def load(name):
    return pd.read_csv(AUDIT_RESULTS_DIR / name)


def other_evidence():
    """feature -> list of evidence strings, each citing its results file."""
    ev = {f: [] for f in MODEL_FEATURES_V3}

    kev = load("cvss_version_kev_counts.csv").set_index(["split", "cvss_version"])
    t30, t31 = kev.loc[("train", "3.0")], kev.loc[("train", "3.1")]
    v3cmp = load("v3_comparison_no_cvss_version.csv").set_index(["model", "split"])
    full = "XGBoost v3 (tuned + grouped-CWE)"
    drop = "XGBoost v3 without cvss_version"
    ev["cvss_version"] += [
        f"train split: CVSS 3.0 rows have {int(t30['kev_positive'])} KEV positive of {int(t30['n_rows']):,}, "
        f"CVSS 3.1 rows {int(t31['kev_positive'])} of {int(t31['n_rows']):,} (cvss_version_kev_counts.csv)",
        f"retrain without it: test PR-AUC {v3cmp.loc[(full, 'test'), 'pr_auc']:.4f} to "
        f"{v3cmp.loc[(drop, 'test'), 'pr_auc']:.4f} (v3_comparison_no_cvss_version.csv)",
    ]

    age = load("age_decile_analysis.csv")
    allrow = age[(age["subset"] == "train_all") & (age["decile"] == "all")].iloc[0]
    deciles = age[(age["subset"] == "train_all") & (age["decile"] != "all")].copy()
    peak = deciles.sort_values("kev_rate_pct", ascending=False).iloc[:2].sort_values("age_min_days")
    ev["vulnerability_age_days"].append(
        f"train KEV rate by age decile is hump-shaped (highest {peak['kev_rate_pct'].iloc[0]:.2f}% and "
        f"{peak['kev_rate_pct'].iloc[1]:.2f}% at {int(peak['age_min_days'].iloc[0])} to "
        f"{int(peak['age_max_days'].iloc[1])} days), Pearson r {float(allrow['pearson_r']):.4f} "
        f"(age_decile_analysis.csv)")

    direction = load("shap_internet_exposure_direction.csv").set_index("value")
    ev["internet_exposure"].append(
        f"SHAP direction inverted: mean SHAP {direction.loc['Internal-only', 'mean_shap']:+.4f} for Internal-only, "
        f"{direction.loc['Internet-facing', 'mean_shap']:+.4f} for Internet-facing "
        f"(shap_internet_exposure_direction.csv)")

    scoring = load("scoring_algorithm_ablation.csv").set_index("factor_removed")
    ev["epss_score"].append(
        f"scoring algorithm v1: removing epss_score lowers validation PR-AUC by "
        f"{scoring.loc['epss_score', 'pr_auc_drop']:.4f} (scoring_algorithm_ablation.csv)")
    for f, factor in (("system_criticality", "system_criticality"), ("internet_exposure", "internet_exposure"),
                      ("firewall_depth", "firewall_depth"), ("cvss_base_score", "cvss_base_score")):
        d = scoring.loc[factor, "pr_auc_drop"]
        ev[f].append(f"scoring algorithm v1: removing {factor} changes validation PR-AUC by {-d:+.4f} "
                     f"(scoring_algorithm_ablation.csv)")
    return {f: "; ".join(v) if v else "not tested" for f, v in ev.items()}


def main():
    shap = load("shap_mean_abs.csv").set_index("feature")
    ablation = load("xgboost_v3_feature_ablation.csv").set_index("group_removed")
    full_val = ablation.loc["(none - full model)", "val_pr_auc"]
    v3cmp = load("v3_comparison_no_cvss_version.csv").set_index(["model", "split"])
    alone_cvss_version = (v3cmp.loc[("XGBoost v3 without cvss_version", "validation"), "pr_auc"]
                          - v3cmp.loc[("XGBoost v3 (tuned + grouped-CWE)", "validation"), "pr_auc"])
    others = other_evidence()

    assert set(PROVENANCE) == set(MODEL_FEATURES_V3) == set(GROUP_OF) == set(shap.index)
    rows = []
    for feature in MODEL_FEATURES_V3:
        source, known, reason, route = PROVENANCE[feature]
        group, short = GROUP_OF[feature]
        change = ablation.loc[group, "val_pr_auc"] - full_val
        evidence = f"{short}: {change:+.4f}"
        ablation_source = "xgboost_v3_feature_ablation.csv"
        if feature == "cvss_version":
            evidence += f"; alone: {alone_cvss_version:+.4f}"
            ablation_source += "; v3_comparison_no_cvss_version.csv"
        rows.append({
            "feature": feature, "source": source, "known_at_publication": known,
            "known_at_publication_reason": reason, "later_information_route": route,
            "mean_abs_shap": float(shap.loc[feature, "mean_abs_shap"]), "rank": int(shap.loc[feature, "rank"]),
            "ablation_evidence": evidence,
            "ablation_note": f"validation PR-AUC with it removed minus full model ({full_val:.4f}); "
                             f"positive means removing it helped",
            "ablation_source": ablation_source,
            "other_evidence": others[feature],
        })
    audit = pd.DataFrame(rows).sort_values("rank").reset_index(drop=True)
    audit.to_csv(AUDIT_PATH, index=False)
    with pd.option_context("display.width", 220, "display.max_colwidth", 60):
        print(audit[["feature", "known_at_publication", "rank", "mean_abs_shap", "ablation_evidence"]]
              .to_string(index=False))
    print(f"saved {AUDIT_PATH.name} ({len(audit)} features)")


if __name__ == "__main__":
    sys.exit(main())
