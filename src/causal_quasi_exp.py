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

    return pd.DataFrame(rows)


def difference_in_differences(df):
    """
    Fits full-rank Two-Way Fixed Effects (TWFE) DiD regression model:
    revenue ~ treated_x_post + C(region_id) + C(day)

    Region fixed effects absorb the time-invariant group indicator and day
    fixed effects absorb the region-invariant post indicator, eliminating
    collinearity while yielding the exact same DiD estimate and inference.
    """
    df_model = df.copy()
    df_model["treated_x_post"] = (
        df_model["is_treated_group"] & df_model["is_post"]
    ).astype(int)
    model = smf.ols("revenue ~ treated_x_post + C(region_id) + C(day)", data=df_model).fit()

    did_coef = model.params.get("treated_x_post", 0.0)
    did_se = model.bse.get("treated_x_post", 0.0)
    did_pval = model.pvalues.get("treated_x_post", 1.0)
    ci_low, ci_high = model.conf_int().loc["treated_x_post"]

    # Pre-period parallel trends test (region FE absorbs group main effect)
    pre_df = df[~df["is_post"]].copy()
    pre_df["treated_x_day"] = pre_df["is_treated_group"].astype(int) * pre_df["day"]
    pre_trend_model = smf.ols("revenue ~ treated_x_day + day + C(region_id)", data=pre_df).fit()
    parallel_trend_pval = pre_trend_model.pvalues.get("treated_x_day", 1.0)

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
    Solves for non-negative donor weights w (summing to 1) minimizing scaled
    pre-period MSE against the treated region's trajectory.
    """
    pre_df = df[~df["is_post"]].pivot(index="day", columns="region_id", values="revenue")
    y_pre = pre_df[treated_region].values
    donor_names = pre_df.drop(columns=[treated_region]).columns.tolist()
    X_pre = pre_df[donor_names].values

    n_donors = X_pre.shape[1]
    scale = max(float(np.mean(np.abs(y_pre))), 1.0)

    def loss(w):
        diff = (y_pre - X_pre @ w) / scale
        return float(np.mean(diff ** 2))

    def jac(w):
        diff = (X_pre @ w - y_pre) / scale
        return (2.0 / (len(y_pre) * scale)) * (X_pre.T @ diff)

    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0) for _ in range(n_donors)]
    w0 = np.ones(n_donors) / n_donors

    res = minimize(
        loss,
        w0,
        jac=jac,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    w_opt = np.clip(res.x, 0.0, 1.0)
    w_opt = w_opt / np.sum(w_opt)

    all_pivot = df.pivot(index="day", columns="region_id", values="revenue")
    synthetic_full = all_pivot[donor_names].values @ w_opt
    actual_full = all_pivot[treated_region].values
    effect_full = actual_full - synthetic_full

    pre_len = len(y_pre)
    pre_rmse = float(np.sqrt(np.mean((actual_full[:pre_len] - synthetic_full[:pre_len]) ** 2)))
    post_avg_effect = float(np.mean(effect_full[pre_len:]))

    donor_means = X_pre.mean(axis=0)
    in_convex_hull = bool(donor_means.min() <= y_pre.mean() <= donor_means.max())

    return {
        "donor_weights": dict(zip(donor_names, w_opt)),
        "actual_full": actual_full,
        "synthetic_full": synthetic_full,
        "effect_full": effect_full,
        "pre_rmse": pre_rmse,
        "post_avg_effect": post_avg_effect,
        "in_convex_hull": in_convex_hull,
        "optimizer_success": bool(res.success),
    }


def run_quasi_exp_pipeline():
    df = simulate_quasi_experiment(n_regions=10, pre_days=30, post_days=14, true_lift=0.12, seed=42)
    did_results = difference_in_differences(df)
    synth_results = synthetic_control(df, treated_region="Region_1")

    p_str = (
        f"{did_results['p_value']:.2e}"
        if did_results["p_value"] < 0.0001
        else f"{did_results['p_value']:.4f}"
    )

    # Plot 07: DiD Parallel Trends
    fig, ax = plt.subplots(figsize=(8, 4.5))
    treated_trend = df[df["is_treated_group"]].groupby("day")["revenue"].mean()
    control_trend = df[~df["is_treated_group"]].groupby("day")["revenue"].mean()

    ax.plot(treated_trend.index, treated_trend.values, label="Treated Region (Region 1)", color="#c53030", linewidth=2)
    ax.plot(control_trend.index, control_trend.values, label="Control Regions (Average)", color="#2b6cb0", linewidth=2, linestyle="--")
    ax.axvline(30, color="gray", linestyle=":", label="Treatment Launch (Day 30)")
    ax.set_title(f"Difference-in-Differences: Pre/Post Regional Trends (DiD Est: +${did_results['did_estimate']:.1f}, p={p_str})")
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
    ax.set_title(
        f"Synthetic Control: Treated vs. Synthetic "
        f"(Pre-RMSE=${synth_results['pre_rmse']:.1f}, Post Avg={synth_results['post_avg_effect']:+.1f})"
    )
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

    active_weights = {
        k: round(float(v), 3)
        for k, v in sorted(synth_results["donor_weights"].items(), key=lambda x: -x[1])
        if v >= 0.01
    }
    synth_df = pd.DataFrame([{
        "experiment_id": "EXP001",
        "method": "Synthetic Control",
        "pre_rmse": synth_results["pre_rmse"],
        "post_avg_effect": synth_results["post_avg_effect"],
        "in_convex_hull": synth_results["in_convex_hull"],
        "top_donor_weights": ", ".join(f"{k}:{v:.2f}" for k, v in active_weights.items()),
    }])
    synth_df.to_csv(os.path.join(RESULTS_DIR, "synth_control_summary.csv"), index=False)

    print("Quasi-experimental pipeline completed successfully.")
    print(
        f"  Synthetic Control pre-RMSE: ${synth_results['pre_rmse']:.2f} | "
        f"post avg effect: ${synth_results['post_avg_effect']:+.2f} | "
        f"in_convex_hull: {synth_results['in_convex_hull']} | weights: {active_weights}"
    )
    return did_results, synth_results


if __name__ == "__main__":
    run_quasi_exp_pipeline()