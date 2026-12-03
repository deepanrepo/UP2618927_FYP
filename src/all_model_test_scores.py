"""Test-split scores for every model in the dissertation's full comparison
table (Table 5.1), aligned to the same 88,119 test rows, for the robustness
checks (common_cohort_check.py, common_window_check.py). Nothing is tuned and
no saved model is changed.

    EPSS-only, CVSS-only        the raw column; NaN where the score is missing
    Scoring algorithm v1, v2    scoring_algorithm.compute_risk_score (WEIGHTS, WEIGHTS_V2)
    XGBoost v1, v2, v3, v4, v4b the saved models in models/
    Logistic Regression,        no saved model exists, so each is refit exactly as
    Random Forest (unweighted), its training script does (same matrix, settings and
    Random Forest (balanced)    seed 42); the refits are deterministic

verify_against_reported() recomputes every model's test PR-AUC and ROC-AUC on
the rows it originally scored and fails unless both equal
results/baseline_comparison.csv to 1e-9, so the scores used by the checks are
the scores behind the reported results.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from scoring_algorithm import WEIGHTS, WEIGHTS_V2, compute_risk_score
from train_baselines_and_model import MODEL_FEATURES, RESULTS_PATH, load_data
from train_sklearn_baselines import RANDOM_SEED, build_sklearn_matrix, split_xy
from train_v3_grouped_cwe import MODEL_FEATURES_V3, V3_MODEL_PATH, add_grouped_cwe
from train_v4_lean import V4_FEATURES, V4B_FEATURES, V4_MODEL_PATH, V4B_MODEL_PATH

MODELS_DIR = config.ROOT_DIR / "models"

# (label as in Table 5.1, row in results/baseline_comparison.csv)
MODELS = [
    ("CVSS-only", "CVSS-only"),
    ("EPSS-only", "EPSS-only"),
    ("Logistic Regression", "Logistic Regression"),
    ("Random Forest (unweighted)", "Random Forest"),
    ("Random Forest (balanced)", "Random Forest (class_weight=balanced)"),
    ("XGBoost v1 (untuned)", "XGBoost multi-factor"),
    ("XGBoost v2 (tuned)", "XGBoost multi-factor (v2 tuned)"),
    ("XGBoost v3 (grouped CWE)", "XGBoost multi-factor (v3 grouped-CWE)"),
    ("XGBoost v4 (EPSS + age)", "XGBoost v4 (EPSS + age only)"),
    ("XGBoost v4b (+ CVSS base score)", "XGBoost v4b (EPSS + age + cvss_base_score)"),
    ("Scoring algorithm v1", "Multi-factor scoring algorithm"),
    ("Scoring algorithm v2 (revised)", "Multi-factor scoring algorithm (v2 evidence-informed)"),
]


def load_frame():
    return add_grouped_cwe(load_data())


def _saved(path, X):
    m = xgb.XGBClassifier()
    m.load_model(str(path))
    return m.predict_proba(X)[:, 1]


def all_test_scores(df):
    """(test rows DataFrame, {label: float array aligned to those rows, NaN = no score})."""
    is_test = (df["split"] == "test").to_numpy()
    test = df[is_test]
    s = {
        "CVSS-only": test["cvss_base_score"].to_numpy(dtype=float),
        "EPSS-only": test["epss_score"].to_numpy(dtype=float),
        "XGBoost v1 (untuned)": _saved(MODELS_DIR / "xgboost_v1.model", test[MODEL_FEATURES]),
        "XGBoost v2 (tuned)": _saved(MODELS_DIR / "xgboost_v2_tuned.model", test[MODEL_FEATURES]),
        "XGBoost v3 (grouped CWE)": _saved(V3_MODEL_PATH, test[MODEL_FEATURES_V3]),
        "XGBoost v4 (EPSS + age)": _saved(V4_MODEL_PATH, test[V4_FEATURES]),
        "XGBoost v4b (+ CVSS base score)": _saved(V4B_MODEL_PATH, test[V4B_FEATURES]),
        "Scoring algorithm v1": compute_risk_score(df, weights=WEIGHTS).loc[test.index].to_numpy(dtype=float),
        "Scoring algorithm v2 (revised)": compute_risk_score(df, weights=WEIGHTS_V2).loc[test.index].to_numpy(dtype=float),
    }

    X_raw, train_mask = build_sklearn_matrix(df)
    scaler = StandardScaler().fit(X_raw.loc[train_mask])
    X_scaled = pd.DataFrame(scaler.transform(X_raw), columns=X_raw.columns, index=X_raw.index)
    X_train_scaled, y_train = split_xy(X_scaled, df, train_mask, "train")
    X_train_raw, _ = split_xy(X_raw, df, train_mask, "train")
    X_test_scaled, _ = split_xy(X_scaled, df, train_mask, "test")
    X_test_raw, _ = split_xy(X_raw, df, train_mask, "test")

    lr = LogisticRegression(max_iter=2000, class_weight=None, random_state=RANDOM_SEED).fit(X_train_scaled, y_train)
    s["Logistic Regression"] = lr.predict_proba(X_test_scaled)[:, 1]
    for label, cw in (("Random Forest (unweighted)", None), ("Random Forest (balanced)", "balanced")):
        rf = RandomForestClassifier(n_estimators=300, max_depth=None, min_samples_leaf=1, class_weight=cw,
                                    random_state=RANDOM_SEED, n_jobs=-1).fit(X_train_raw, y_train)
        s[label] = rf.predict_proba(X_test_raw)[:, 1]

    assert set(s) == {label for label, _ in MODELS}
    for label, arr in s.items():
        assert len(arr) == len(test), label
    return test, s


def metrics(y, score):
    keep = ~np.isnan(score)
    return {"n": int(keep.sum()), "positives": int(y[keep].sum()),
            "pr_auc": average_precision_score(y[keep], score[keep]),
            "roc_auc": roc_auc_score(y[keep], score[keep])}


N_RESAMPLES = 1000  # as bootstrap_pr_auc.py
SEED = 42
DIFFERENCES = [
    ("EPSS-only", "XGBoost v3 (grouped CWE)"),
    ("EPSS-only", "Logistic Regression"),
    ("Logistic Regression", "XGBoost v3 (grouped CWE)"),
]


def paired_bootstrap(y, scores, labels=None, differences=DIFFERENCES):
    """The method of bootstrap_pr_auc.py on one cohort: 1,000 resamples drawn with
    replacement separately within KEV-positive and KEV-negative rows, seed 42, the
    same resampled rows for every model. No score may be missing (the cohorts here
    are chosen so that every model scores every row). Returns rows for a DataFrame:
    one per model and one per paired difference, PR-AUC point estimate and 95%
    percentile interval."""
    labels = labels or list(scores)
    for label in labels:
        assert not np.isnan(scores[label]).any(), f"{label} has missing scores in this cohort"
    rng = np.random.default_rng(SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = {label: np.empty(N_RESAMPLES) for label in labels}
    for b in range(N_RESAMPLES):
        idx = np.concatenate([rng.choice(pos, len(pos), replace=True),
                              rng.choice(neg, len(neg), replace=True)])
        yb = y[idx]
        for label in labels:
            boot[label][b] = average_precision_score(yb, scores[label][idx])
    point = {label: average_precision_score(y, scores[label]) for label in labels}
    rows = []
    for label in labels:
        lo, hi = np.percentile(boot[label], [2.5, 97.5])
        rows.append({"quantity": label, "type": "model", "pr_auc": point[label],
                     "ci_lower_95": lo, "ci_upper_95": hi, "excludes_zero": ""})
    for a, b in differences:
        lo, hi = np.percentile(boot[a] - boot[b], [2.5, 97.5])
        rows.append({"quantity": f"{a} minus {b}", "type": "paired difference",
                     "pr_auc": point[a] - point[b], "ci_lower_95": lo, "ci_upper_95": hi,
                     "excludes_zero": bool(lo > 0 or hi < 0)})
    return rows


def verify_against_reported(test, scores):
    """Every model's test PR-AUC and ROC-AUC must equal results/baseline_comparison.csv."""
    reported = pd.read_csv(RESULTS_PATH).query("split == 'test'").set_index("model")
    y = test["kev_label"].to_numpy()
    out = {}
    for label, key in MODELS:
        m = metrics(y, scores[label])
        rep = reported.loc[key]
        assert abs(m["pr_auc"] - rep["pr_auc"]) < 1e-9 and abs(m["roc_auc"] - rep["roc_auc"]) < 1e-9, \
            (label, m, rep.to_dict())
        assert m["n"] == int(rep["n_rows"]), (label, m["n"], rep["n_rows"])
        out[label] = m
    return out
