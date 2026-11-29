"""Interpretable multi-factor risk-scoring formula (0-100), separate from the
XGBoost classifier in train_baselines_and_model.py / train_v3_grouped_cwe.py.

This is a weighted combination of six inputs:
    cvss_base_score, epss_score, system_criticality, internet_exposure,
    firewall_depth, vulnerability_age_days

Each input is normalized to a comparable 0-1 range, then combined via
WEIGHTS below into a single 0-100 score.

Weight rationale (for the methodology chapter):
    epss_score            0.35  Highest weight - this project's own baseline
                                 evaluation found EPSS-only the strongest
                                 single predictor of KEV status of anything
                                 tested (test PR-AUC 0.278, ahead of CVSS-only
                                 at 0.013 and every model trained so far).
    cvss_base_score        0.20  Technical severity remains a core input (it
                                 is CVSS's own designed purpose), but is
                                 weighted below EPSS given how weak the
                                 CVSS-only baseline was on its own.
    internet_exposure      0.20  CVSS's Environmental Metrics group treats
                                 network reachability as a first-order
                                 modifier of real-world exploitability
                                 (Modified Attack Vector); weighted equal to
                                 CVSS base severity to reflect that
                                 deployment context matters as much as raw
                                 technical severity.
    system_criticality     0.15  Maps to CVSS Environmental Metrics' Security
                                 Requirements (CR/IR/AR) - how much a given
                                 organisation cares about impact to this
                                 asset, independent of technical severity.
    firewall_depth         0.05  A compensating/mitigating control (in the
    (inverse)                    spirit of CVSS's "Modified" environmental
                                 metrics). Given the lowest weight because,
                                 of the six factors, it is both the most
                                 easily changed operationally and the one
                                 with the least external validation in this
                                 project (purely simulated, no literature
                                 baseline the way EPSS/CVSS have). Applied
                                 INVERSE to its normalized value: less
                                 protection (None) should increase risk, not
                                 decrease it, so the formula uses
                                 (1 - firewall_depth_norm) as this factor's
                                 contribution.
    vulnerability_age      0.05  Weak signal on its own - an old, unexploited
                                 CVE is not obviously riskier than a new one,
                                 and a dormant CVE can be weaponised at any
                                 time - included for completeness but
                                 deliberately weighted low since it is not a
                                 validated risk indicator by itself.

Missing-input handling: if a factor's normalized value is NaN for a given
row, that factor is EXCLUDED from the weighted sum for that row and the
remaining weights are renormalized proportionally (so they still sum to the
row's full weight budget) - never silently zero-filled. E.g. if epss_score
is missing for a row, the other five weights are rescaled by
1 / (1 - 0.35) so they still sum to 1.0 for that row.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

# --- Normalization ranges -----------------------------------------------------
# vulnerability_age_days has a small number of slightly-negative values (a CVE
# published a few hours after its split's reference date - an off-by-a-day
# artifact of the reference-date-at-year-boundary design, not a data error).
# Clipped to 0 at the floor. The ceiling is the observed max across the
# dataset; ages beyond it (shouldn't occur, but defensively) are also clipped.
AGE_DAYS_MIN = 0
AGE_DAYS_MAX = 2555  # ~7 years; matches the oldest train-split CVE's age

SYSTEM_CRITICALITY_ORDER = {"Low": 0.0, "Medium": 0.5, "High": 1.0}
FIREWALL_DEPTH_ORDER = {"None": 0.0, "Standard": 0.5, "Hardened": 1.0}
INTERNET_EXPOSURE_ORDER = {"Internal-only": 0.0, "Internet-facing": 1.0}


def normalize_cvss_base_score(cvss_base_score):
    """CVSS base score (0-10) -> 0-1."""
    return np.clip(cvss_base_score / 10.0, 0.0, 1.0)


def normalize_epss_score(epss_score):
    """EPSS score is already a 0-1 probability; clip defensively, NaN passes through."""
    return np.clip(epss_score, 0.0, 1.0)


def normalize_system_criticality(system_criticality):
    """Low/Medium/High -> 0.0/0.5/1.0."""
    return pd.Series(system_criticality).map(SYSTEM_CRITICALITY_ORDER).to_numpy()


def normalize_internet_exposure(internet_exposure):
    """Internal-only/Internet-facing -> 0.0/1.0."""
    return pd.Series(internet_exposure).map(INTERNET_EXPOSURE_ORDER).to_numpy()


def normalize_firewall_depth(firewall_depth):
    """None/Standard/Hardened -> 0.0/0.5/1.0 (depth of protection, not risk
    direction - whether more protection should subtract from the final score
    is a weighting decision, not a normalization decision)."""
    return pd.Series(firewall_depth).map(FIREWALL_DEPTH_ORDER).to_numpy()


def normalize_vulnerability_age(vulnerability_age_days):
    """Min-max normalize to 0-1 against the observed dataset range, clipped."""
    clipped = np.clip(vulnerability_age_days, AGE_DAYS_MIN, AGE_DAYS_MAX)
    return (clipped - AGE_DAYS_MIN) / (AGE_DAYS_MAX - AGE_DAYS_MIN)


def normalize_inputs(df):
    """Return a DataFrame of the six inputs, each normalized to 0-1 (NaN preserved)."""
    return pd.DataFrame({
        "cvss_base_score_norm": normalize_cvss_base_score(df["cvss_base_score"]),
        "epss_score_norm": normalize_epss_score(df["epss_score"]),
        "system_criticality_norm": normalize_system_criticality(df["system_criticality"]),
        "internet_exposure_norm": normalize_internet_exposure(df["internet_exposure"]),
        "firewall_depth_norm": normalize_firewall_depth(df["firewall_depth"]),
        "vulnerability_age_norm": normalize_vulnerability_age(df["vulnerability_age_days"]),
    }, index=df.index)


# --- Weighted combination -------------------------------------------------------
# See module docstring for the rationale behind each weight.
WEIGHTS = {
    "epss_score": 0.35,
    "cvss_base_score": 0.20,
    "internet_exposure": 0.20,
    "system_criticality": 0.15,
    "firewall_depth": 0.05,   # inverse - see build_risk_factors()
    "vulnerability_age": 0.05,
}

# v2: an EVIDENCE-INFORMED REVISION of the weights above, based on the
# weight-sensitivity ablation run against v1 (results/scoring_algorithm_ablation.csv).
# That ablation found epss_score responsible for ~95% of v1's validation
# PR-AUC (removing it dropped PR-AUC from 0.133 to 0.007), while
# system_criticality, internet_exposure, and firewall_depth were each found
# to actively HURT ranking quality at their v1 weights (removing any of them
# individually increased PR-AUC). v2 shifts weight further toward epss_score
# and cvss_base_score and pulls weight off the three factors the ablation
# flagged as net-negative, without eliminating them entirely (they remain
# theoretically motivated per CVSS Environmental Metrics - see module
# docstring - so are down-weighted rather than removed).
#
# This is NOT a re-optimization against the validation metric (e.g. a grid
# search maximizing PR-AUC) - it is a manually reasoned adjustment guided by
# the ablation's qualitative direction (which factors helped vs. hurt), with
# the actual numbers chosen by hand. Reported as v1-vs-v2 in the
# dissertation to show how ablation evidence can inform - without formally
# optimizing - an interpretable scoring formula.
WEIGHTS_V2 = {
    "epss_score": 0.55,
    "cvss_base_score": 0.25,
    "internet_exposure": 0.10,
    "system_criticality": 0.05,
    "firewall_depth": 0.03,   # inverse - see build_risk_factors()
    "vulnerability_age": 0.02,
}


def build_risk_factors(df):
    """Six factor columns, each already oriented so that higher = riskier
    (firewall_depth is inverted from its "protection depth" normalization),
    still on a comparable 0-1 scale, NaN preserved."""
    normalized = normalize_inputs(df)
    return pd.DataFrame({
        "epss_score": normalized["epss_score_norm"],
        "cvss_base_score": normalized["cvss_base_score_norm"],
        "internet_exposure": normalized["internet_exposure_norm"],
        "system_criticality": normalized["system_criticality_norm"],
        "firewall_depth": 1.0 - normalized["firewall_depth_norm"],
        "vulnerability_age": normalized["vulnerability_age_norm"],
    }, index=df.index)


def compute_risk_score(df, weights=None):
    """Weighted sum of build_risk_factors() -> a single 0-100 score per row.

    Missing factors are excluded per row and the remaining weights
    renormalized proportionally (see module docstring) - never zero-filled.
    """
    weights = weights or WEIGHTS
    factors = build_risk_factors(df)
    weight_series = pd.Series(weights)[factors.columns]

    valid_mask = factors.notna()
    weighted_values = factors.fillna(0.0).mul(weight_series, axis=1)
    weighted_sum = weighted_values.sum(axis=1)
    active_weight = valid_mask.mul(weight_series, axis=1).sum(axis=1)

    score = np.where(active_weight > 0, weighted_sum / active_weight * 100.0, np.nan)
    return pd.Series(score, index=df.index, name="risk_score")


# --- Weight-sensitivity ablation -------------------------------------------------

def ablate_factor(factor_name, weights=None):
    """Return a weights dict with `factor_name` zeroed out. Because
    compute_risk_score() already renormalizes over active (non-zero AND
    non-NaN-input) weights per row, zeroing a factor's weight here
    automatically redistributes it proportionally across the rest - no
    separate rescaling step needed."""
    weights = dict(weights or WEIGHTS)
    weights[factor_name] = 0.0
    return weights


if __name__ == "__main__":
    df = pd.read_parquet(config.PROCESSED_DIR / "features.parquet")
    normalized = normalize_inputs(df)
    print(normalized.describe())
    print()
    score = compute_risk_score(df)
    print(score.describe())
