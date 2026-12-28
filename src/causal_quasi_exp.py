"""
causal_quasi_exp.py
--------------------
Quasi-experimental Causal Inference Module:
Difference-in-Differences (DiD) and Synthetic Control estimators for
regional / market rollouts where unit-level A/B testing is impossible.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import statsmodels.api as sm
import statsmodels.formula.api as smf

FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


def simulate_quasi_experiment(n_regions=10, pre_days=30, post_days=14, true_lift=0.12, seed=42):
    """
    Simulates regional daily revenue trajectories for 1 treated region and (n_regions - 1)
    donor control regions across pre- and post-treatment windows.
    """
    rng = np.random.default_rng(seed)
    total_days = pre_days + post_days
    region_ids = np.arange(1, n_regions + 1)
    region_baseline = rng.uniform(500, 1500, size=n_regions)

    day_trend = np.linspace(10, 50, total_days) + 5 * np.sin(2 * np.pi * np.arange(total_days) / 7)

    rows = []
    for day in range(1, total_days + 1):
        is_post = day > pre_days
        for r_idx, r_id in enumerate(region_ids):
            is_treated_group = (r_id == 1)
            lift = (1 + true_lift) if (is_treated_group and is_post) else 1.0
            noise = rng.normal(0, 25)
            rev = (region_baseline[r_idx] + day_trend[day - 1]) * lift + noise
            rows.append({
                "region_id": f"Region_{r_id}",
                "day": day,
                "is_post": is_post,
                "is_treated_group": is_treated_group,
                "revenue": max(rev, 0.0),
            })

    df = pd.DataFrame(rows)
    return df


def difference_in_differences(df):
    """
    Fits Two-Way Fixed Effects (TWFE) DiD regression model:
    revenue ~ is_treated_group * is_post + C(region_id) + C(day)
    """
    model = smf.ols("revenue ~ is_treated_group * is_post + C(region_id) + C(day)", data=df).fit()
    
    did_coef = model.params.get("is_treated_group[T.True]:is_post[T.True]", 0.0)
    did_se = model.bse.get("is_treated_group[T.True]:is_post[T.True]", 0.0)
    did_pval = model.pvalues.get("is_treated_group[T.True]:is_post[T.True]", 1.0)
    ci_low, ci_high = model.conf_int().loc["is_treated_group[T.True]:is_post[T.True]"]

    # Pre-period parallel trends test (interaction between treatment group & pre-period linear time trend)
    pre_df = df[~df["is_post"]].copy()
    pre_trend_model = smf.ols("revenue ~ is_treated_group * day + C(region_id)", data=pre_df).fit()
    parallel_trend_pval = pre_trend_model.pvalues.get("is_treated_group[T.True]:day", 1.0)

    return {
        "did_estimate": did_coef,
        "se": did_se,
        "p_value": did_pval,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "parallel_trends_pval": parallel_trend_pval,
        "parallel_trends_holds": parallel_trend_pval > 0.05,
    }


def synthetic_control(df, treated_region="Region_1"):
    """
    Solves for non-negative donor weights w (sum to 1) matching pre-period trajectory of treated region.
    """
    pre_df = df[~df["is_post"]].pivot(index="day", columns="region_id", values="revenue")
    post_df = df[df["is_post"]].pivot(index="day", columns="region_id", values="revenue")

    y_pre = pre_df[treated_region].values
    X_pre = pre_df.drop(columns=[treated_region]).values
    donor_names = pre_df.drop(columns=[treated_region]).columns.tolist()

    n_donors = X_pre.shape[1]

    def loss(w):
        return np.sum((y_pre - X_pre @ w) ** 2)

    constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
    bounds = [(0, 1) for _ in range(n_donors)]
    w0 = np.ones(n_donors) / n_donors

    res = minimize(loss, w0, method="SLSQP", bounds=bounds, constraints=constraints)
    w_opt = res.x

    # Synthetic control trajectories
    all_pivot = df.pivot(index="day", columns="region_id", values="revenue")
    synthetic_pre = X_pre @ w_opt
    synthetic_post = post_df[donor_names].values @ w_opt
    synthetic_full = all_pivot[donor_names].values @ w_opt

    actual_full = all_pivot[treated_region].values
    effect_full = actual_full - synthetic_full

    return {
        "donor_weights": dict(zip(donor_names, w_opt)),
        "actual_full": actual_full,
        "synthetic_full": synthetic_full,
        "effect_full": effect_full,
    }


def run_quasi_exp_pipeline():
    df = simulate_quasi_experiment(n_regions=10, pre_days=30, post_days=14, true_lift=0.12, seed=42)
    did_results = difference_in_differences(df)
    synth_results = synthetic_control(df, treated_region="Region_1")

    # Plot 07: DiD Parallel Trends
    fig, ax = plt.subplots(figsize=(8, 4.5))
    treated_trend = df[df["is_treated_group"]].groupby("day")["revenue"].mean()
    control_trend = df[~df["is_treated_group"]].groupby("day")["revenue"].mean()

    ax.plot(treated_trend.index, treated_trend.values, label="Treated Region (Region 1)", color="#c53030", linewidth=2)
    ax.plot(control_trend.index, control_trend.values, label="Control Regions (Average)", color="#2b6cb0", linewidth=2, linestyle="--")
    ax.axvline(30, color="gray", linestyle=":", label="Treatment Launch (Day 30)")
    ax.set_title(f"Difference-in-Differences: Pre/Post Regional Trends (DiD Est: +${did_results['did_estimate']:.1f}, p={did_results['p_value']:.4f})")
    ax.set_xlabel("Day")
    ax.set_ylabel("Daily Revenue ($)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "07_did_parallel_trends.png"), dpi=150)
    plt.close()

    # Plot 08: Synthetic Control
    fig, ax = plt.subplots(figsize=(8, 4.5))
    days = np.arange(1, 45)
    ax.plot(days, synth_results["actual_full"], label="Actual Treated Region", color="#c53030", linewidth=2)
    ax.plot(days, synth_results["synthetic_full"], label="Synthetic Control Region", color="#2b6cb0", linewidth=2, linestyle="--")
    ax.axvline(30, color="gray", linestyle=":", label="Treatment Launch (Day 30)")
    ax.set_title("Synthetic Control Method: Treated vs Synthetic Trajectory")
    ax.set_xlabel("Day")
    ax.set_ylabel("Daily Revenue ($)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "08_synthetic_control.png"), dpi=150)
    plt.close()

    did_df = pd.DataFrame([{
        "experiment_id": "EXP001",
        "method": "Difference-in-Differences",
        "did_estimate": did_results["did_estimate"],
        "se": did_results["se"],
        "p_value": did_results["p_value"],
        "ci_low": did_results["ci_low"],
        "ci_high": did_results["ci_high"],
        "parallel_trends_pval": did_results["parallel_trends_pval"],
        "parallel_trends_holds": did_results["parallel_trends_holds"],
    }])
    did_df.to_csv(os.path.join(RESULTS_DIR, "did_analysis.csv"), index=False)
    print("Quasi-experimental pipeline completed successfully.")
    return did_results, synth_results


if __name__ == "__main__":
    run_quasi_exp_pipeline()
