"""
simulate.py
-----------
Simulates a customer-day revenue panel for an e-commerce A/B test.

UNIT OF ANALYSIS (documented explicitly, per project design):
This project does NOT use raw Olist order-level data directly, because Olist
contains completed orders only -- it has no visitor exposure, randomization,
or "did not purchase" records, so a true conversion/exposure funnel cannot be
reconstructed from it. Instead we simulate a customer-day panel calibrated to
look like realistic e-commerce revenue behavior (heavy right-skew, many
zero-revenue days, a plausible baseline order rate). This is clearly and
repeatedly labeled as SIMULATED throughout the code, README, and dashboard.

Panel structure:
- N customers, each flagged "eligible" for the experiment (e.g. active in the
  prior 30 days -- this is what makes the pre-period covariate meaningful).
- PRE-PERIOD (30 days, before randomization): daily revenue per customer,
  used only to build the CUPED covariate (X). Treatment has NOT been applied
  yet, so this data is untouched by any treatment effect by construction.
- Random 50/50 assignment to control / treatment at day 0.
- EXPERIMENT PERIOD (14 days): daily revenue per customer. Treatment
  customers receive an injected lift (or zero, for the null-effect peeking
  simulation). Revenue is generated from a zero-inflated lognormal process,
  which is a standard, defensible way to approximate "most customer-days
  have $0 revenue, a minority have a purchase of variable size."

Primary outcome (Y): cumulative revenue per eligible customer over the
14-day experiment window (customer-level, not order-level). This avoids the
common mistake of analyzing at the order level, which violates the
independence assumptions behind a standard two-sample test (a single
customer can place multiple orders).
"""

import numpy as np
import pandas as pd


def _zero_inflated_lognormal_revenue(n, p_purchase, mean_log, sigma_log, rng,
                                      customer_propensity=None):
    """
    One day of revenue for n customers: mostly $0, sometimes a lognormal purchase.

    customer_propensity, if given, is a per-customer multiplier (mean ~1) on
    the daily purchase probability. This is what makes a customer who buys
    often in the pre-period ALSO tend to buy often during the experiment --
    i.e. it creates the pre/post correlation that CUPED is designed to
    exploit. Without persistent customer-level heterogeneity, pre- and
    post-period revenue would be independent by construction and CUPED
    would (correctly) find nothing to adjust for.
    """
    if customer_propensity is None:
        customer_propensity = np.ones(n)
    p_effective = np.clip(p_purchase * customer_propensity, 0, 0.95)
    purchased = rng.random(n) < p_effective
    amounts = rng.lognormal(mean=mean_log, sigma=sigma_log, size=n)
    return np.where(purchased, amounts, 0.0)


def simulate_experiment(
    n_customers=20_000,
    pre_period_days=30,
    experiment_days=14,
    daily_purchase_prob=0.05,
    revenue_mean_log=3.2,      # ~ median purchase around $24
    revenue_sigma_log=0.6,
    true_lift_pct=0.0,         # 0.0 for null / peeking sims; e.g. 0.08 for the "real" effect demo
    heterogeneous_segment_lift=None,  # optional dict: {"high_value": 0.15, "low_value": 0.0}
    seed=None,
):
    """
    Returns a long-format daily panel (one row per customer per experiment day)
    plus a customer-level summary table with the pre-period covariate.

    heterogeneous_segment_lift, if provided, overrides true_lift_pct for
    customers in that segment -- used for the pre-registered subgroup analysis.
    """
    rng = np.random.default_rng(seed)

    customer_ids = np.arange(n_customers)

    # Latent, persistent per-customer purchase propensity (mean 1.0). This
    # represents a stable customer trait (e.g. "generally frequent shopper")
    # that drives BOTH pre-period and experiment-period behavior, and is
    # what makes the pre-period covariate informative about the outcome --
    # the mechanism CUPED relies on. Gamma(shape=2) gives realistic
    # right-skew (many average customers, a smaller number of frequent ones).
    customer_propensity = rng.gamma(shape=2.0, scale=0.5, size=n_customers)

    # --- Pre-period (no treatment applied yet, by construction) ---
    pre_revenue = np.zeros(n_customers)
    for _ in range(pre_period_days):
        pre_revenue += _zero_inflated_lognormal_revenue(
            n_customers, daily_purchase_prob, revenue_mean_log, revenue_sigma_log, rng,
            customer_propensity=customer_propensity,
        )
    pre_period_daily_avg = pre_revenue / pre_period_days  # covariate X

    # Segment customers by pre-period REVENUE (not purchase frequency --
    # this is average daily spend, so segment names reflect "value" not
    # "frequency"). High-value = top tercile of pre-period daily average
    # revenue; used only as a PRE-REGISTERED grouping variable computed
    # from PRE-period data, so it cannot be contaminated by treatment.
    terciles = np.quantile(pre_period_daily_avg, [1 / 3, 2 / 3])
    segment = np.where(
        pre_period_daily_avg <= terciles[0], "low_value",
        np.where(pre_period_daily_avg <= terciles[1], "mid_value", "high_value"),
    )

    # --- Random assignment ---
    treatment = rng.random(n_customers) < 0.5

    # --- Experiment period, day by day (needed for the peeking simulation) ---
    daily_rows = []
    for day in range(1, experiment_days + 1):
        base_rev = _zero_inflated_lognormal_revenue(
            n_customers, daily_purchase_prob, revenue_mean_log, revenue_sigma_log, rng,
            customer_propensity=customer_propensity,
        )

        lift_multiplier = np.ones(n_customers)
        if heterogeneous_segment_lift is not None:
            for seg_name, lift in heterogeneous_segment_lift.items():
                mask = treatment & (segment == seg_name)
                lift_multiplier[mask] = 1 + lift
        else:
            lift_multiplier[treatment] = 1 + true_lift_pct

        day_revenue = base_rev * lift_multiplier

        daily_rows.append(
            pd.DataFrame(
                {
                    "customer_id": customer_ids,
                    "day": day,
                    "revenue": day_revenue,
                }
            )
        )

    daily_panel = pd.concat(daily_rows, ignore_index=True)
    daily_panel["cum_revenue"] = daily_panel.groupby("customer_id")["revenue"].cumsum()

    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "pre_period_daily_avg_revenue": pre_period_daily_avg,
            "segment": segment,
            "treatment": treatment,
        }
    )

    return daily_panel, customers


if __name__ == "__main__":
    daily_panel, customers = simulate_experiment(seed=42)
    print(daily_panel.head())
    print(customers.head())
    print(customers["treatment"].mean(), "treatment share")
