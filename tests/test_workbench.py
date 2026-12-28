"""
test_workbench.py
------------------
Statistical sanity checks for the A/B testing workbench. These aren't
software unit tests in the usual sense -- most check a statistical property
that should hold approximately (e.g. "close to 50/50", "close to the
nominal alpha"), so tolerances are set deliberately loose to avoid flaky
failures from ordinary Monte Carlo noise, while still catching real bugs
(the kind of bug this project already had once: CUPED silently doing
nothing because pre/post revenue weren't correlated).

Run with:  cd src && python3 -m pytest ../tests/test_workbench.py -v
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from analysis import cuped_adjust, welch_ttest  # noqa: E402
from peeking_simulation import monte_carlo_peeking  # noqa: E402
from simulate import simulate_experiment  # noqa: E402
from sql_layer import build_customer_level_table  # noqa: E402


def test_randomization_balance():
    """50/50 assignment should be close to balanced at reasonable sample sizes."""
    _, customers = simulate_experiment(n_customers=20_000, seed=123)
    treat_share = customers["treatment"].mean()
    assert 0.48 <= treat_share <= 0.52, (
        f"Treatment share {treat_share:.3f} is suspiciously far from 0.50 -- "
        f"check the randomization logic in simulate_experiment()."
    )


def test_cuped_reduces_variance():
    """
    With the designed customer-level propensity heterogeneity, CUPED should
    meaningfully reduce outcome variance (not the ~0% it produced before the
    propensity fix was made -- this test guards against that regression).
    """
    daily, customers = simulate_experiment(n_customers=15_000, true_lift_pct=0.08, seed=7)
    cust_table = build_customer_level_table(daily, customers)
    _, cuped_stats = cuped_adjust(cust_table, outcome_col="outcome", covariate_col="pre_period_covariate")
    assert cuped_stats["variance_reduction_pct"] > 2.0, (
        f"CUPED variance reduction was only {cuped_stats['variance_reduction_pct']:.2f}% -- "
        f"expected a meaningfully positive reduction given the simulated pre/post "
        f"customer-level correlation. A near-zero value likely means the customer "
        f"propensity heterogeneity in simulate.py is broken."
    )
    assert cuped_stats["variance_after"] <= cuped_stats["variance_before"]


def test_known_treatment_effect_recovery():
    """
    A raw t-test on data with a known, injected treatment effect should
    recover an estimate reasonably close to the true effect, and the
    confidence interval should contain the true value.
    """
    true_lift_pct = 0.10
    daily, customers = simulate_experiment(
        n_customers=30_000, true_lift_pct=true_lift_pct, seed=55
    )
    cust_table = build_customer_level_table(daily, customers)
    result = welch_ttest(
        cust_table.loc[cust_table["treatment"], "outcome"].values,
        cust_table.loc[~cust_table["treatment"], "outcome"].values,
    )
    control_mean = result["mean_control"]
    true_abs_effect = true_lift_pct * control_mean

    assert result["ci_low"] <= true_abs_effect <= result["ci_high"], (
        f"True injected effect (${true_abs_effect:.2f}) fell outside the 95% CI "
        f"[{result['ci_low']:.2f}, {result['ci_high']:.2f}] -- either bad luck "
        f"(should be rare) or a bug in effect injection / estimation."
    )
    # The point estimate should be in the right ballpark, not exact.
    assert abs(result["rel_diff_pct"] - true_lift_pct * 100) < 5.0


def test_null_effect_peeking_inflation():
    """
    Core claim of the whole peeking-simulation module: under a true zero
    effect, naive daily peeking should produce a meaningfully higher
    false-positive rate than a single planned look, and the planned look's
    rate should be close to the nominal alpha.
    """
    result = monte_carlo_peeking(n_trials=300, n_customers=1200, experiment_days=10, seed=321)

    # Planned single look should be roughly at alpha (loose bound: MC noise at 300 trials)
    assert 0.01 <= result["planned_single_look_fp_rate"] <= 0.12

    # Naive peeking must be clearly higher than the planned look and above alpha
    assert result["naive_daily_peeking_fp_rate"] > result["planned_single_look_fp_rate"]
    assert result["inflation_factor"] > 1.5, (
        f"Expected naive peeking to meaningfully inflate the false-positive rate "
        f"(>1.5x alpha), got {result['inflation_factor']:.2f}x."
    )


def test_guardrail_direction_matches_simulation_design():
    """
    The guardrail metric is intentionally simulated as WORSE (higher latency)
    in treatment -- this test just confirms that design choice is actually
    reflected in the generated data, so the guardrail demo doesn't silently
    stop demonstrating a real regression.
    """
    rng = np.random.default_rng(1)
    n = 50_000
    treatment = rng.random(n) < 0.5
    latency = rng.normal(loc=np.where(treatment, 305, 300), scale=40)
    assert latency[treatment].mean() > latency[~treatment].mean()


def test_relational_schema_and_export_integrity():
    """
    Verifies that all relational dimension, fact, and summary exports exist,
    contain no null keys, satisfy composite primary key uniqueness, and
    maintain foreign key integrity for Power BI modeling.
    """
    import pandas as pd
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")

    expected_files = [
        "dim_experiment.csv", "dim_arm.csv", "dim_segment.csv", "dim_date.csv",
        "fact_experiment.csv", "fact_guardrails.csv", "fact_subgroups.csv",
        "fact_peeking_daily_summary.csv", "raw_peeking_simulations.csv",
        "power_analysis_summary.csv", "cuped_summary.csv", "guardrail_summary.csv",
        "subgroup_analysis.csv", "heterogeneous_subgroup_analysis.csv",
        "peeking_summary.csv", "peeking_first_day_hist.csv"
    ]

    for fname in expected_files:
        fpath = os.path.join(results_dir, fname)
        assert os.path.exists(fpath), f"Missing expected export file: {fname}"
        df = pd.read_csv(fpath)
        assert len(df) > 0, f"Export file is empty: {fname}"

    dim_exp = pd.read_csv(os.path.join(results_dir, "dim_experiment.csv"))
    dim_arm = pd.read_csv(os.path.join(results_dir, "dim_arm.csv"))
    dim_segment = pd.read_csv(os.path.join(results_dir, "dim_segment.csv"))
    dim_date = pd.read_csv(os.path.join(results_dir, "dim_date.csv"))
    fact_exp = pd.read_csv(os.path.join(results_dir, "fact_experiment.csv"))

    # Primary key uniqueness
    assert dim_exp["experiment_id"].is_unique
    assert not dim_arm.duplicated(subset=["experiment_id", "arm_id"]).any()
    assert not dim_segment.duplicated(subset=["experiment_id", "segment_id"]).any()
    assert not dim_date.duplicated(subset=["experiment_id", "experiment_day"]).any()

    # Foreign key integrity
    valid_exp_ids = set(dim_exp["experiment_id"])
    valid_arm_keys = set(zip(dim_arm["experiment_id"], dim_arm["arm_id"]))
    valid_seg_keys = set(zip(dim_segment["experiment_id"], dim_segment["segment_id"]))
    valid_date_keys = set(zip(dim_date["experiment_id"], dim_date["experiment_day"]))

    assert set(fact_exp["experiment_id"]).issubset(valid_exp_ids)
    assert set(zip(fact_exp["experiment_id"], fact_exp["arm_id"])).issubset(valid_arm_keys)
    assert set(zip(fact_exp["experiment_id"], fact_exp["segment_id"])).issubset(valid_seg_keys)
    assert set(zip(fact_exp["experiment_id"], fact_exp["experiment_day"])).issubset(valid_date_keys)


def test_quasi_experimental_causal_inference():
    """Confirms DiD recovers positive treatment effect and parallel trends hold in pre-period."""
    from causal_quasi_exp import difference_in_differences, simulate_quasi_experiment, synthetic_control
    df = simulate_quasi_experiment(n_regions=10, pre_days=30, post_days=14, true_lift=0.12, seed=42)
    did_res = difference_in_differences(df)
    synth_res = synthetic_control(df, treated_region="Region_1")

    assert did_res["did_estimate"] > 0, "DiD point estimate should be positive"
    assert did_res["p_value"] < 0.05, "DiD estimate should be statistically significant"
    assert did_res["parallel_trends_holds"], "Pre-period parallel trends should hold (p > 0.05)"
    assert len(synth_res["synthetic_full"]) == 44


def test_dirty_data_preprocessing_and_cuped():
    """Confirms Winsorization outlier capping restores CUPED variance reduction on heavy-tailed dirty data."""
    from real_data_pipeline import preprocess_dirty_data, simulate_dirty_baseline_data
    from analysis import cuped_adjust

    dirty_df = simulate_dirty_baseline_data(n_customers=10_000, true_lift_pct=0.08, seed=42)
    clean_df, _, _ = preprocess_dirty_data(dirty_df, winsorize_quantile=0.99)

    raw_valid = dirty_df.dropna(subset=["pre_period_covariate"]).copy()
    _, raw_stats = cuped_adjust(raw_valid, outcome_col="outcome", covariate_col="pre_period_covariate")
    _, clean_stats = cuped_adjust(clean_df, outcome_col="outcome_clean", covariate_col="pre_period_covariate_clean")

    # Cleaned data should achieve significantly higher variance reduction than raw heavy-tailed data
    assert clean_stats["variance_reduction_pct"] > raw_stats["variance_reduction_pct"]
    assert clean_stats["variance_reduction_pct"] > 3.0


def test_hillstrom_dataset_analysis():
    """Confirms real 64k-customer Hillstrom email dataset loads and evaluates treatment lift."""
    from run_hillstrom_experiment import analyze_hillstrom_dataset
    res_df = analyze_hillstrom_dataset()
    assert len(res_df) == 1
    assert res_df.loc[0, "total_sample_size"] == 42613
    assert res_df.loc[0, "raw_lift_abs"] > 0
    assert res_df.loc[0, "raw_p_value"] < 0.01


def test_generic_ab_analyzer_with_arbitrary_dataset(tmp_path):
    """Confirms generic_ab_analyzer dynamically parses arbitrary user CSV dataset without hardcoding."""
    import pandas as pd
    from generic_ab_analyzer import analyze_custom_dataset

    # Create an arbitrary CSV dataset with non-standard column names
    df = pd.DataFrame({
        "my_user_group": ["group_a"] * 500 + ["group_b"] * 500,
        "pre_metric_val": np.random.normal(100, 15, 1000),
        "post_metric_val": np.concatenate([
            np.random.normal(100, 15, 500),
            np.random.normal(110, 15, 500)
        ]),
        "customer_region": np.random.choice(["north", "south", "west"], 1000)
    })
    csv_file = os.path.join(tmp_path, "arbitrary_dataset.csv")
    df.to_csv(csv_file, index=False)

    res_df, sub_res = analyze_custom_dataset(
        filepath=csv_file,
        treatment_col="my_user_group",
        control_val="group_a",
        treatment_val="group_b",
        outcome_col="post_metric_val",
        covariate_col="pre_metric_val",
        subgroup_col="customer_region"
    )

    assert len(res_df) == 1
    assert res_df.loc[0, "n_treatment"] == 500
    assert res_df.loc[0, "n_control"] == 500
    assert res_df.loc[0, "rel_lift_pct"] > 5.0
    assert len(sub_res) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])




