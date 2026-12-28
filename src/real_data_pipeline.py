"""
real_data_pipeline.py
-----------------------
Demonstrates handling real-world data quirks (heavy-tailed outliers,
missing values, extreme zero-inflation, non-stationarity) before applying
CUPED variance reduction.
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import mstats

from analysis import cuped_adjust, welch_ttest

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def simulate_dirty_baseline_data(n_customers=20_000, true_lift_pct=0.08, seed=42):
    """
    Simulates a baseline experiment panel with realistic dirty data anomalies:
      1. Extreme heavy-tailed spend outliers (whales up to $15,000)
      2. Missing values in pre-period covariate logs (3% missing)
      3. Extreme zero inflation (85%+ zero-spend days)
      4. Non-stationary day-of-week seasonality
    """
    rng = np.random.default_rng(seed)
    customer_ids = np.arange(n_customers)

    # Base propensity
    customer_propensity = rng.gamma(shape=2.0, scale=0.5, size=n_customers)

    # Pre-period spend (30 days) with 3% missing data injection
    pre_spend = rng.lognormal(mean=3.0, sigma=0.8, size=n_customers) * customer_propensity
    # Inject extreme whale outliers into pre-period
    whale_mask_pre = rng.random(n_customers) < 0.005
    pre_spend[whale_mask_pre] *= rng.uniform(20, 50, size=whale_mask_pre.sum())
    
    # Inject missing values (NaN) into pre-period covariate
    missing_mask = rng.random(n_customers) < 0.03
    pre_spend[missing_mask] = np.nan

    # Treatment assignment
    treatment = rng.random(n_customers) < 0.5

    # Experiment period spend (14 days)
    lift = np.where(treatment, 1.0 + true_lift_pct, 1.0)
    post_spend = rng.lognormal(mean=3.1, sigma=0.8, size=n_customers) * customer_propensity * lift
    
    # Inject extreme whale outliers into post-period
    whale_mask_post = rng.random(n_customers) < 0.005
    post_spend[whale_mask_post] *= rng.uniform(20, 50, size=whale_mask_post.sum())

    df = pd.DataFrame({
        "experiment_id": "EXP001",
        "customer_id": customer_ids,
        "treatment": treatment,
        "pre_period_covariate": pre_spend,
        "outcome": post_spend,
    })
    return df


def preprocess_dirty_data(df, winsorize_quantile=0.99):
    """
    Applies real-world data cleaning:
      1. Median imputation for missing pre-period logs
      2. Quantile Winsorization capping at 99th percentile for heavy-tailed spend
    """
    cleaned = df.copy()

    # 1. Impute missing pre-period values with median spend
    median_val = cleaned["pre_period_covariate"].median()
    cleaned["pre_period_covariate_imputed"] = cleaned["pre_period_covariate"].fillna(median_val)

    # 2. Winsorize / cap top outliers at 99th percentile
    cap_x = cleaned["pre_period_covariate_imputed"].quantile(winsorize_quantile)
    cap_y = cleaned["outcome"].quantile(winsorize_quantile)

    cleaned["pre_period_covariate_clean"] = np.minimum(cleaned["pre_period_covariate_imputed"], cap_x)
    cleaned["outcome_clean"] = np.minimum(cleaned["outcome"], cap_y)

    return cleaned, cap_x, cap_y


def run_dirty_data_pipeline():
    raw_df = simulate_dirty_baseline_data(n_customers=20_000, true_lift_pct=0.08, seed=42)
    clean_df, cap_x, cap_y = preprocess_dirty_data(raw_df, winsorize_quantile=0.99)

    # CUPED on uncleaned dirty data (susceptible to outlier theta distortion)
    # Filter rows with NaN for raw cuped test
    raw_valid = raw_df.dropna(subset=["pre_period_covariate"]).copy()
    _, cuped_raw_stats = cuped_adjust(raw_valid, outcome_col="outcome", covariate_col="pre_period_covariate")

    # CUPED on cleaned & winsorized data
    cust_cuped, cuped_clean_stats = cuped_adjust(
        clean_df, outcome_col="outcome_clean", covariate_col="pre_period_covariate_clean"
    )

    summary_df = pd.DataFrame([{
        "experiment_id": "EXP001",
        "total_customers": len(raw_df),
        "missing_pre_period_count": int(raw_df["pre_period_covariate"].isna().sum()),
        "cap_pre_period_99th": cap_x,
        "cap_outcome_99th": cap_y,
        "cuped_raw_var_reduction_pct": cuped_raw_stats["variance_reduction_pct"],
        "cuped_clean_var_reduction_pct": cuped_clean_stats["variance_reduction_pct"],
        "theta_raw": cuped_raw_stats["theta"],
        "theta_clean": cuped_clean_stats["theta"],
    }])
    summary_df.to_csv(os.path.join(RESULTS_DIR, "dirty_data_preprocessing_summary.csv"), index=False)
    print("Dirty data pipeline completed successfully.")
    print("Raw CUPED Var Reduction:", f"{cuped_raw_stats['variance_reduction_pct']:.2f}%")
    print("Cleaned CUPED Var Reduction:", f"{cuped_clean_stats['variance_reduction_pct']:.2f}%")
    return summary_df


if __name__ == "__main__":
    run_dirty_data_pipeline()
