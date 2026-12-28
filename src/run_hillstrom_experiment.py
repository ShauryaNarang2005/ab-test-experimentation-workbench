"""
run_hillstrom_experiment.py
----------------------------
Ingests and analyzes Kevin Hillstrom's MineThatData 64,000-customer email A/B/C test.
Applies Welch's t-test, CUPED variance reduction (using pre-period spend 'history'),
and Winsorization outlier handling on real production email campaign data.
"""

import os
import pandas as pd
import numpy as np
from analysis import welch_ttest, cuped_adjust

DATA_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data",
    "Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv",
)
RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def analyze_hillstrom_dataset():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Hillstrom dataset not found at {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print("Loaded Hillstrom dataset successfully.")
    print("Total rows:", len(df))
    print("Segments:\n", df["segment"].value_counts())

    # Map treatment arm (Mens E-Mail vs No E-Mail Control)
    df_mens = df[df["segment"].isin(["Mens E-Mail", "No E-Mail"])].copy()
    df_mens["treatment"] = (df_mens["segment"] == "Mens E-Mail")

    # Rename columns for consistency
    df_mens["outcome"] = df_mens["spend"]
    df_mens["pre_period_covariate"] = df_mens["history"]

    # 1. Raw Welch's t-test on post-period spend
    raw_ttest = welch_ttest(
        df_mens.loc[df_mens["treatment"], "outcome"].values,
        df_mens.loc[~df_mens["treatment"], "outcome"].values
    )

    # 2. Raw CUPED (before Winsorization)
    raw_cuped_df, raw_cuped_stats = cuped_adjust(
        df_mens, outcome_col="outcome", covariate_col="pre_period_covariate"
    )

    # 3. Apply Winsorization to cap heavy-tailed spend outliers
    # Pre-period 'history' is continuous -> cap at 99th percentile
    # Post-period 'spend' is zero-inflated (98.7% zeros) -> cap at 99.9th percentile
    cap_x = df_mens["pre_period_covariate"].quantile(0.99)
    cap_y = df_mens["outcome"].quantile(0.999)

    df_mens["pre_period_covariate_clean"] = np.minimum(df_mens["pre_period_covariate"], cap_x)
    df_mens["outcome_clean"] = np.minimum(df_mens["outcome"], cap_y)

    # 4. Cleaned CUPED (after Winsorization)
    clean_cuped_df, clean_cuped_stats = cuped_adjust(
        df_mens, outcome_col="outcome_clean", covariate_col="pre_period_covariate_clean"
    )
    clean_ttest = welch_ttest(
        clean_cuped_df.loc[clean_cuped_df["treatment"], "outcome_cuped"].values,
        clean_cuped_df.loc[~clean_cuped_df["treatment"], "outcome_cuped"].values
    )

    summary_df = pd.DataFrame([{
        "dataset_name": "Kevin Hillstrom MineThatData (Mens E-Mail vs No E-Mail)",
        "total_sample_size": len(df_mens),
        "n_treatment": int(df_mens["treatment"].sum()),
        "n_control": int((~df_mens["treatment"]).sum()),
        "mean_spend_control": raw_ttest["mean_control"],
        "mean_spend_treatment": raw_ttest["mean_treatment"],
        "raw_lift_abs": raw_ttest["abs_diff"],
        "raw_lift_pct": raw_ttest["rel_diff_pct"],
        "raw_p_value": raw_ttest["p_value"],
        "raw_cuped_var_reduction_pct": raw_cuped_stats["variance_reduction_pct"],
        "winsor_99th_pre_spend_cap": cap_x,
        "winsor_99th_post_spend_cap": cap_y,
        "clean_cuped_var_reduction_pct": clean_cuped_stats["variance_reduction_pct"],
        "clean_cuped_p_value": clean_ttest["p_value"],
    }])

    summary_df.to_csv(os.path.join(RESULTS_DIR, "hillstrom_analysis_summary.csv"), index=False)
    print("\n--- Hillstrom Dataset Analysis Results ---")
    print(summary_df.T)
    return summary_df


if __name__ == "__main__":
    analyze_hillstrom_dataset()
