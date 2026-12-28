"""
peeking_simulation.py
----------------------
Monte Carlo demonstration of false-positive inflation from repeated
("naive") daily significance checks, compared against a single planned
final analysis.

DESIGN (per project spec): every simulated experiment in this module is run
under a TRUE ZERO treatment effect (true_lift_pct=0.0). Since there is no
real effect, ANY declaration of "significant" is by definition a false
positive. This isolates the inflation caused purely by the *stopping rule*
-- not by any actual signal in the data.

Two stopping rules are compared, using the exact same simulated data each run:
  1. PLANNED: look once, on day 14 (the pre-registered final day). Expected
     false-positive rate ~= alpha (0.05) by construction of the t-test.
  2. NAIVE PEEKING: check the p-value every day from day 1 to day 14; if it
     ever drops below 0.05, stop and declare "significant" immediately.
     Because this gives the test many independent-ish opportunities to
     cross the threshold by chance, the true false-positive rate is
     considerably higher than 0.05.
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportion_confint

from simulate import simulate_experiment


def run_single_trial(seed, n_customers=2000, experiment_days=14):
    """
    Simulates one experiment under the null and returns, for each day,
    the two-sided p-value of a Welch's t-test on cumulative revenue-to-date.
    """
    daily_panel, customers = simulate_experiment(
        n_customers=n_customers,
        experiment_days=experiment_days,
        true_lift_pct=0.0,   # TRUE NULL EFFECT -- required for a valid false-positive check
        seed=seed,
    )

    treated_ids = set(customers.loc[customers["treatment"], "customer_id"])

    p_values = []
    for day in range(1, experiment_days + 1):
        day_df = daily_panel[daily_panel["day"] == day]
        is_treat = day_df["customer_id"].isin(treated_ids)
        t = day_df.loc[is_treat, "cum_revenue"].values
        c = day_df.loc[~is_treat, "cum_revenue"].values
        _, p = stats.ttest_ind(t, c, equal_var=False)
        p_values.append(p)

    return p_values


def monte_carlo_peeking(n_trials=2000, n_customers=2000, experiment_days=14, alpha=0.05, seed=0):
    """
    Runs n_trials independent null-effect experiments and computes:
      - planned_false_positive_rate: fraction where the DAY-14-ONLY p-value < alpha
      - naive_peeking_false_positive_rate: fraction where ANY day's p-value < alpha
      - day_by_day_cumulative_fp_rate: for building the "risk accumulates over time" chart

    n_trials defaults to 2000 (not a smaller number) because a false-positive
    RATE estimated from only a few hundred binary trials carries meaningful
    Monte Carlo uncertainty itself -- e.g. at 400 trials, a 95% Wilson CI
    around an observed 20% rate is roughly +/-4 points wide, which is too
    wide to state the inflation factor precisely. 95% Wilson confidence
    intervals are reported alongside both point estimates for this reason.
    """
    rng = np.random.default_rng(seed)
    trial_seeds = rng.integers(0, 1_000_000, size=n_trials)

    all_pvals = np.zeros((n_trials, experiment_days))
    for i, s in enumerate(trial_seeds):
        all_pvals[i, :] = run_single_trial(seed=int(s), n_customers=n_customers, experiment_days=experiment_days)

    planned_fp_count = int((all_pvals[:, -1] < alpha).sum())
    planned_fp = planned_fp_count / n_trials
    planned_ci = proportion_confint(planned_fp_count, n_trials, alpha=0.05, method="wilson")

    ever_significant = (all_pvals < alpha).any(axis=1)
    naive_fp_count = int(ever_significant.sum())
    naive_fp = naive_fp_count / n_trials
    naive_ci = proportion_confint(naive_fp_count, n_trials, alpha=0.05, method="wilson")

    # Cumulative false-positive rate if you had stopped peeking on day d
    cum_fp_by_day = [
        (all_pvals[:, : d + 1] < alpha).any(axis=1).mean() for d in range(experiment_days)
    ]

    return {
        "n_trials": n_trials,
        "alpha": alpha,
        "planned_single_look_fp_rate": planned_fp,
        "planned_single_look_fp_ci95": planned_ci,
        "naive_daily_peeking_fp_rate": naive_fp,
        "naive_daily_peeking_fp_ci95": naive_ci,
        "inflation_factor": naive_fp / alpha,
        "cum_fp_rate_by_day": cum_fp_by_day,
        "raw_pvalues": all_pvals,
    }


if __name__ == "__main__":
    res = monte_carlo_peeking(n_trials=2000, n_customers=1500)
    print("Planned single-look FP rate:", res["planned_single_look_fp_rate"],
          "95% CI:", res["planned_single_look_fp_ci95"])
    print("Naive daily-peeking FP rate:", res["naive_daily_peeking_fp_rate"],
          "95% CI:", res["naive_daily_peeking_fp_ci95"])
    print("Inflation factor vs alpha=0.05:", res["inflation_factor"])
