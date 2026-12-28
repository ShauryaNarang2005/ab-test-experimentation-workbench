"""
analysis.py
-----------
Statistical analysis layer for the A/B testing workbench.

Contains:
  - power_analysis(): required sample size given baseline variance & MDE
  - welch_ttest(): standard two-sample comparison (the "naive" baseline)
  - cuped_adjust(): variance-reduced outcome using a pre-period covariate
  - guardrail_test(): same testing logic applied to a secondary metric
  - subgroup_analysis(): pre-registered segment-level tests with a
    Bonferroni correction for multiple comparisons

All functions operate on a customer-level DataFrame with columns:
  customer_id, treatment (bool), outcome (float), pre_period_covariate (float)
  and (for subgroup analysis) segment (str)
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import TTestIndPower


def power_analysis(baseline_std, mde_abs, alpha=0.05, power=0.8):
    """
    Required sample size PER ARM to detect an absolute mean difference of
    `mde_abs`, given the outcome's standard deviation `baseline_std`.

    Uses Cohen's d = mde_abs / baseline_std as the standardized effect size,
    which is the right approach for a continuous revenue-per-customer metric
    (as opposed to proportion_effectsize, which is for binary conversion
    metrics only).
    """
    effect_size = mde_abs / baseline_std
    analysis = TTestIndPower()
    n_per_arm = analysis.solve_power(
        effect_size=effect_size, alpha=alpha, power=power, ratio=1.0
    )
    return {
        "effect_size_cohens_d": effect_size,
        "n_per_arm": int(np.ceil(n_per_arm)),
        "n_total": int(np.ceil(n_per_arm)) * 2,
        "alpha": alpha,
        "target_power": power,
    }


def welch_ttest(outcome_treatment, outcome_control):
    """Standard Welch's t-test (unequal variances) -- the naive baseline analysis."""
    t_stat, p_value = stats.ttest_ind(outcome_treatment, outcome_control, equal_var=False)
    diff = outcome_treatment.mean() - outcome_control.mean()
    se = np.sqrt(outcome_treatment.var(ddof=1) / len(outcome_treatment)
                 + outcome_control.var(ddof=1) / len(outcome_control))
    ci_low, ci_high = diff - 1.96 * se, diff + 1.96 * se
    return {
        "mean_treatment": outcome_treatment.mean(),
        "mean_control": outcome_control.mean(),
        "abs_diff": diff,
        "rel_diff_pct": diff / outcome_control.mean() * 100 if outcome_control.mean() != 0 else np.nan,
        "se": se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "t_stat": t_stat,
        "p_value": p_value,
        "n_treatment": len(outcome_treatment),
        "n_control": len(outcome_control),
    }


def cuped_adjust(df, outcome_col="outcome", covariate_col="pre_period_covariate"):
    """
    CUPED: Controlled-experiment Using Pre-Experiment Data.

    Plain-language explanation (used verbatim in README):
    Every customer has some "typical" baseline level of spend, measured
    BEFORE the experiment started. That baseline explains part of why some
    customers spend more than others during the experiment -- regardless of
    which group they're in. CUPED subtracts out the predictable part of the
    outcome that's explained by this pre-experiment baseline, leaving a
    "denoised" outcome that isolates the actual treatment comparison more
    precisely. CUPED preserves the treatment-effect estimate IN EXPECTATION
    under randomization (it is an unbiased adjustment), while reducing the
    outcome's variance -- but in any single finite sample, the adjusted
    point estimate can still differ slightly from the raw one, purely from
    sampling noise in how theta is estimated. The benefit is a tighter
    confidence interval and a more sensitive test, not an identical point
    estimate every time.

    theta is estimated as Cov(Y, X) / Var(X) on the POOLED sample (both arms
    together), which is standard practice and keeps theta independent of
    treatment assignment.
    """
    y = df[outcome_col].values
    x = df[covariate_col].values

    theta = np.cov(y, x, ddof=1)[0, 1] / np.var(x, ddof=1)
    y_cuped = y - theta * (x - x.mean())

    out = df.copy()
    out["outcome_cuped"] = y_cuped

    var_before = np.var(y, ddof=1)
    var_after = np.var(y_cuped, ddof=1)
    variance_reduction_pct = (1 - var_after / var_before) * 100

    return out, {
        "theta": theta,
        "variance_before": var_before,
        "variance_after": var_after,
        "variance_reduction_pct": variance_reduction_pct,
        # Required sample size scales linearly with variance, so this is
        # also the approximate reduction in required sample size / test
        # duration for a fixed MDE.
        "approx_sample_size_savings_pct": variance_reduction_pct,
    }


def guardrail_test(df, guardrail_col, treatment_col="treatment"):
    """Runs the same Welch's t-test logic on a secondary (guardrail) metric."""
    t = df.loc[df[treatment_col], guardrail_col].values
    c = df.loc[~df[treatment_col], guardrail_col].values
    return welch_ttest(t, c)


def subgroup_analysis(df, outcome_col, segment_col="segment", treatment_col="treatment"):
    """
    Pre-registered subgroup analysis: tests are only run on segments that
    were defined and named BEFORE looking at outcome data (here: pre-period
    average-daily-revenue terciles computed in simulate.py). A Bonferroni
    correction is applied across the number of segments tested, which is a
    simple, transparent, and defensible way to control the family-wise
    false-positive rate when running multiple subgroup comparisons.
    """
    segments = sorted(df[segment_col].unique())
    m = len(segments)
    rows = []
    for seg in segments:
        sub = df[df[segment_col] == seg]
        t = sub.loc[sub[treatment_col], outcome_col].values
        c = sub.loc[~sub[treatment_col], outcome_col].values
        res = welch_ttest(t, c)
        res["segment"] = seg
        res["p_value_bonferroni"] = min(res["p_value"] * m, 1.0)
        res["significant_bonferroni_0.05"] = res["p_value_bonferroni"] < 0.05
        rows.append(res)
    return pd.DataFrame(rows)[
        [
            "segment", "n_treatment", "n_control", "mean_treatment", "mean_control",
            "abs_diff", "rel_diff_pct", "ci_low", "ci_high", "p_value",
            "p_value_bonferroni", "significant_bonferroni_0.05",
        ]
    ]
