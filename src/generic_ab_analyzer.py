"""
generic_ab_analyzer.py
-----------------------
Fully generic, non-hardcoded A/B test analyzer CLI & Python module.
Ingests ANY custom A/B dataset CSV and performs Welch's t-test,
CUPED variance reduction, outlier capping, power analysis, and subgroup checks.

Usage Example (Command Line, run from src/):
    python generic_ab_analyzer.py \
        --file ../data/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv \
        --treatment-col segment \
        --control-val "No E-Mail" \
        --treatment-val "Mens E-Mail" \
        --outcome-col spend \
        --covariate-col history
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd

from analysis import welch_ttest, cuped_adjust, power_analysis, subgroup_analysis

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def analyze_custom_dataset(
    filepath: str,
    treatment_col: str,
    control_val: str,
    treatment_val: str,
    outcome_col: str,
    covariate_col: str = None,
    subgroup_col: str = None,
    winsorize_quantile: float = 0.99,
    out_csv: str = None
):
    """
    Ingests any arbitrary CSV dataset and computes treatment lift, p-values,
    CUPED variance reduction (if covariate provided), and subgroup effects.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset file not found at path: {filepath}")

    df = pd.read_csv(filepath)

    if treatment_col not in df.columns:
        raise KeyError(f"Treatment column '{treatment_col}' not found in dataset columns: {list(df.columns)}")
    if outcome_col not in df.columns:
        raise KeyError(f"Outcome column '{outcome_col}' not found in dataset columns: {list(df.columns)}")

    # Filter to control and treatment rows
    subset = df[df[treatment_col].isin([control_val, treatment_val])].copy()
    if len(subset) == 0:
        raise ValueError(f"No rows match control_val='{control_val}' or treatment_val='{treatment_val}' in column '{treatment_col}'")

    subset["is_treatment"] = (subset[treatment_col] == treatment_val)

    n_treatment = int(subset["is_treatment"].sum())
    n_control = int((~subset["is_treatment"]).sum())

    # Raw Welch's t-test
    raw_ttest = welch_ttest(
        subset.loc[subset["is_treatment"], outcome_col].dropna().values,
        subset.loc[~subset["is_treatment"], outcome_col].dropna().values
    )

    # Power analysis calculation
    baseline_std = subset.loc[~subset["is_treatment"], outcome_col].std()
    baseline_mean = subset.loc[~subset["is_treatment"], outcome_col].mean()
    mde_abs = 0.05 * baseline_mean if baseline_mean != 0 else 0.05
    power_res = power_analysis(baseline_std=baseline_std, mde_abs=mde_abs)

    results_dict = {
        "dataset_filepath": filepath,
        "filename": os.path.basename(filepath),
        "treatment_column": treatment_col,
        "control_value": control_val,
        "treatment_value": treatment_val,
        "outcome_column": outcome_col,
        "covariate_column": covariate_col if covariate_col else "N/A",
        "n_treatment": n_treatment,
        "n_control": n_control,
        "mean_control": raw_ttest["mean_control"],
        "mean_treatment": raw_ttest["mean_treatment"],
        "abs_lift": raw_ttest["abs_diff"],
        "rel_lift_pct": raw_ttest["rel_diff_pct"],
        "raw_p_value": raw_ttest["p_value"],
        "t_stat": raw_ttest["t_stat"],
        "required_n_per_arm_5pct_mde": power_res["n_per_arm"],
        "is_adequately_powered": n_treatment >= power_res["n_per_arm"] and n_control >= power_res["n_per_arm"],
    }

    # CUPED Variance Reduction (if covariate column is specified)
    if covariate_col and covariate_col in df.columns:
        # Check if winsorization is needed for continuous non-zero covariates
        cov_series = subset[covariate_col].dropna()
        cap_cov = cov_series.quantile(winsorize_quantile) if len(cov_series) > 0 else None
        
        subset["_cov_clean"] = np.minimum(subset[covariate_col], cap_cov) if cap_cov is not None else subset[covariate_col]
        
        # Determine outcome winsorization cap safely (handles zero inflation)
        out_non_zero = subset.loc[subset[outcome_col] > 0, outcome_col]
        cap_out = out_non_zero.quantile(winsorize_quantile) if len(out_non_zero) > 10 else subset[outcome_col].max()
        subset["_out_clean"] = np.minimum(subset[outcome_col], cap_out)

        valid_cuped = subset.dropna(subset=["_out_clean", "_cov_clean"]).copy()
        valid_cuped["outcome"] = valid_cuped["_out_clean"]
        valid_cuped["pre_period_covariate"] = valid_cuped["_cov_clean"]
        valid_cuped["treatment"] = valid_cuped["is_treatment"]

        try:
            cuped_df, cuped_stats = cuped_adjust(valid_cuped, outcome_col="outcome", covariate_col="pre_period_covariate")
            cuped_ttest = welch_ttest(
                cuped_df.loc[cuped_df["is_treatment"], "outcome_cuped"].values,
                cuped_df.loc[~cuped_df["is_treatment"], "outcome_cuped"].values
            )
            results_dict["cuped_var_reduction_pct"] = cuped_stats["variance_reduction_pct"]
            results_dict["cuped_adjusted_rel_lift_pct"] = cuped_ttest["rel_diff_pct"]
            results_dict["cuped_p_value"] = cuped_ttest["p_value"]
        except Exception as e:
            results_dict["cuped_var_reduction_pct"] = 0.0
            results_dict["cuped_error"] = str(e)

    # Subgroup Analysis (if subgroup column specified)
    subgroup_results = []
    if subgroup_col and subgroup_col in df.columns:
        subset["segment"] = subset[subgroup_col]
        subset["outcome"] = subset[outcome_col]
        subset["treatment"] = subset["is_treatment"]
        sub_df = subgroup_analysis(subset, outcome_col="outcome")
        subgroup_results = sub_df.to_dict(orient="records")

    res_df = pd.DataFrame([results_dict])
    if out_csv:
        res_df.to_csv(out_csv, index=False)
    else:
        out_csv = os.path.join(RESULTS_DIR, f"generic_analysis_{os.path.splitext(os.path.basename(filepath))[0]}.csv")
        res_df.to_csv(out_csv, index=False)

    return res_df, subgroup_results


def main():
    parser = argparse.ArgumentParser(description="Generic A/B Test Dataset Analyzer")
    parser.add_argument("--file", "-f", required=True, help="Path to input CSV dataset file")
    parser.add_argument("--treatment-col", "-t", required=True, help="Column name for treatment arm / group")
    parser.add_argument("--control-val", "-c", required=True, help="Value representing the Control arm")
    parser.add_argument("--treatment-val", "-v", required=True, help="Value representing the Treatment arm")
    parser.add_argument("--outcome-col", "-y", required=True, help="Primary outcome metric column name")
    parser.add_argument("--covariate-col", "-x", default=None, help="Optional pre-period baseline covariate column for CUPED")
    parser.add_argument("--subgroup-col", "-s", default=None, help="Optional segment column for subgroup analysis")
    parser.add_argument("--out-csv", "-o", default=None, help="Optional output CSV path")

    args = parser.parse_args()

    res_df, sub_res = analyze_custom_dataset(
        filepath=args.file,
        treatment_col=args.treatment_col,
        control_val=args.control_val,
        treatment_val=args.treatment_val,
        outcome_col=args.outcome_col,
        covariate_col=args.covariate_col,
        subgroup_col=args.subgroup_col,
        out_csv=args.out_csv
    )

    print("\n" + "=" * 70)
    print("GENERIC A/B TEST ANALYSIS RESULTS")
    print("=" * 70)
    for col in res_df.columns:
        print(f"{col:<30}: {res_df.iloc[0][col]}")
    
    if sub_res:
        print("\nSUBGROUP ANALYSIS:")
        print(pd.DataFrame(sub_res))


if __name__ == "__main__":
    main()
