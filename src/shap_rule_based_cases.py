"""Rule-based SHAP case review for XGBoost v3 on the test split: cases chosen
by a stated rule instead of by hand, plus an aggregate check of how much of the
SHAP attribution comes from each provenance class of the feature provenance
audit (results/feature_provenance_audit.csv: known at publication yes / partly / no).

Groups (test split, all 88,119 CVEs ranked by the saved v3 model's score,
rank 1 = highest; ties broken by CVE id):
    TP  the 5 highest-scoring KEV-positive CVEs
    FP  the 5 highest-scoring CVEs not in KEV
    FN  the 5 lowest-scoring KEV-positive CVEs
For each case: CVE id, NVD publication date, KEV dateAdded, whether it was
listed on or before its EPSS snapshot (the feature's scoring date), v3 score and
rank, EPSS score, CVSS base score and the top 3 SHAP drivers (TreeExplainer on
the saved model, log-odds, signed). Provenance share: for all 354 test KEV
positives and for each group, the share of total absolute SHAP attributable to
each provenance class. Nothing is refit; the model is models/xgboost_v3_grouped_cwe.model.

    python src/shap_rule_based_cases.py

Output: results/shap_rule_based_cases.csv, results/shap_provenance_share.csv
"""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from all_model_test_scores import load_frame
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH

RESULTS = config.ROOT_DIR / "results"
CASES_PATH = RESULTS / "shap_rule_based_cases.csv"
SHARE_PATH = RESULTS / "shap_provenance_share.csv"
AUDIT_PATH = RESULTS / "feature_provenance_audit.csv"
N_CASES = 5
CLASS_NAMES = {"yes": "known at publication", "partly": "partly known at publication",
               "no": "not known at publication"}


def main():
    df = load_frame()
    test = df[df["split"] == "test"].copy()
    model = xgb.XGBClassifier()
    model.load_model(str(V3_MODEL_PATH))
    test["v3_score"] = model.predict_proba(test[MODEL_FEATURES_V3])[:, 1]
    order = np.lexsort((test["cve_id"].to_numpy(), -test["v3_score"].to_numpy()))
    test["v3_rank"] = 0
    test.iloc[order, test.columns.get_loc("v3_rank")] = np.arange(1, len(test) + 1)
    test = test.sort_values("v3_rank")
    kev = pd.to_datetime(test["kev_date_added"])
    test["listed_on_or_before_epss_snapshot"] = np.where(kev.notna(), kev <= test["epss_lookup_date"], pd.NA)

    pos, neg = test[test["kev_label"] == 1], test[test["kev_label"] == 0]
    groups = {"TP": pos.head(N_CASES), "FP": neg.head(N_CASES), "FN": pos.tail(N_CASES).iloc[::-1]}

    audit = pd.read_csv(AUDIT_PATH).set_index("feature")["known_at_publication"]
    assert set(audit.index) == set(MODEL_FEATURES_V3), "audit and model features differ"
    explainer = shap.TreeExplainer(model)

    def shap_matrix(rows):
        return pd.DataFrame(explainer(rows[MODEL_FEATURES_V3]).values, columns=MODEL_FEATURES_V3, index=rows.index)

    case_rows, patterns = [], {}
    for g, rows in groups.items():
        sv = shap_matrix(rows)
        leads = []
        for i, (idx, r) in enumerate(rows.iterrows(), start=1):
            top = sv.loc[idx].abs().sort_values(ascending=False, kind="stable").index[:3]
            leads.append(top[0])
            rec = {"group": g, "case": i, "cve_id": r["cve_id"],
                   "published_date": r["published_date"].date().isoformat(),
                   "kev_date_added": r["kev_date_added"] if pd.notna(r["kev_date_added"]) else "",
                   "epss_snapshot_date": r["epss_lookup_date"].date().isoformat(),
                   "listed_on_or_before_epss_snapshot": "" if pd.isna(r["listed_on_or_before_epss_snapshot"])
                   else bool(r["listed_on_or_before_epss_snapshot"]),
                   "v3_score": r["v3_score"], "v3_rank": int(r["v3_rank"]), "v3_rank_of": len(test),
                   "epss_score": r["epss_score"], "cvss_base_score": r["cvss_base_score"]}
            for j, f in enumerate(top, start=1):
                rec[f"driver{j}"] = f
                rec[f"driver{j}_value"] = r[f]
                rec[f"driver{j}_shap"] = float(sv.loc[idx, f])
                rec[f"driver{j}_provenance"] = audit[f]
            case_rows.append(rec)
        c = Counter(leads).most_common()
        patterns[g] = "; ".join(f"{f} leads in {n} of {len(leads)}" for f, n in c)

    share_rows = []
    for g, rows in {"all test KEV positives": pos, **groups}.items():
        sv = shap_matrix(rows).abs()
        by_class = sv.sum().groupby(audit).sum()
        total = by_class.sum()
        for cls in ("yes", "partly", "no"):
            share_rows.append({"group": g, "n_cves": len(rows), "provenance_class": cls,
                               "provenance_label": CLASS_NAMES[cls],
                               "features_in_class": ", ".join(f for f in MODEL_FEATURES_V3 if audit[f] == cls),
                               "abs_shap_sum": float(by_class.get(cls, 0.0)),
                               "share_of_abs_shap": float(by_class.get(cls, 0.0) / total),
                               "lead_feature_pattern": patterns.get(g, "")})

    cases = pd.DataFrame(case_rows)
    cases.to_csv(CASES_PATH, index=False)
    share = pd.DataFrame(share_rows)
    share.to_csv(SHARE_PATH, index=False)

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(cases[["group", "case", "cve_id", "published_date", "kev_date_added", "listed_on_or_before_epss_snapshot",
                 "v3_score", "v3_rank", "epss_score", "cvss_base_score"]].to_string(index=False))
    for _, r in cases.iterrows():
        print(f"  {r['group']}{r['case']} {r['cve_id']}: " + "; ".join(
            f"{r[f'driver{j}']}={r[f'driver{j}_value']} ({r[f'driver{j}_shap']:+.3f}, {r[f'driver{j}_provenance']})"
            for j in (1, 2, 3)))
    print(share[["group", "n_cves", "provenance_class", "share_of_abs_shap"]].to_string(index=False))
    for g, p in patterns.items():
        print(f"{g}: {p}")
    print(f"saved {CASES_PATH}\nsaved {SHARE_PATH}")


if __name__ == "__main__":
    main()
