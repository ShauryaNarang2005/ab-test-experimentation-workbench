"""
app.py -- Streamlit dashboard for the A/B Testing Analysis Workbench.

Run from the project root with the pipeline outputs already generated:
    cd src && python3 run_all.py
    cd .. && streamlit run dashboard/app.py

This reads only from ../results and ../figures -- it does not re-run any
simulation, so it loads instantly and reflects whatever the last pipeline
run produced.
"""

import json
import os

import pandas as pd
import streamlit as st

st.set_page_config(page_title="A/B Test Workbench", layout="wide")

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


@st.cache_data
def load_results():
    with open(os.path.join(RESULTS_DIR, "results_summary.json")) as f:
        return json.load(f)


@st.cache_data
def load_tables():
    cust = pd.read_csv(os.path.join(RESULTS_DIR, "customer_level_table.csv"))
    subgroup = pd.read_csv(os.path.join(RESULTS_DIR, "subgroup_analysis.csv"))
    return cust, subgroup


results = load_results()
cust_table, subgroup_df = load_tables()

st.title("A/B Test Analysis Workbench")
st.caption(
    "All experiment data on this dashboard is **simulated** with a known, "
    "injected ground-truth effect -- this is a methodology demonstration, "
    "not a live production experiment."
)

page = st.sidebar.radio(
    "Page",
    [
        "1. Experiment Overview",
        "2. CUPED Impact",
        "3. Guardrails",
        "4. Subgroup Analysis (CATE-lite)",
        "5. Peeking Risk (Monte Carlo)",
        "6. Quasi-Experimental DiD & Synth Control",
        "7. Real Data (Hillstrom Email Campaign)",
    ],
)

# ---------------------------------------------------------------------
if page == "1. Experiment Overview":
    st.header("Experiment Overview")

    naive = results["naive_ttest"]
    power = results["power_analysis"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sample size (per arm)", f"{naive['n_treatment']:,}")
    c2.metric("Required N for 80% power", f"{power['n_per_arm']:,}")
    c3.metric("Observed lift", f"{naive['rel_diff_pct']:.1f}%")
    c4.metric("p-value (naive)", f"{naive['p_value']:.4f}")

    if power.get("is_adequately_powered", False):
        st.success(
            f"Adequately powered: {power['actual_n_per_arm']:,} customers per arm "
            f"meets the {power['n_per_arm']:,} required for 80% power at the "
            f"pre-specified 5% relative MDE."
        )
    else:
        st.warning(
            f"UNDERPOWERED for the pre-specified 5% relative MDE: this run has "
            f"{power['actual_n_per_arm']:,} customers per arm, but {power['n_per_arm']:,} "
            f"were required for 80% power. Treat the significant result below with "
            f"appropriate caution -- it detected a larger-than-planned-for effect, "
            f"which is not guaranteed in every run."
        )

    st.markdown(
        f"""
        **Primary metric:** revenue per eligible customer, cumulative over the
        14-day experiment window (simulated customer-level panel; see README
        for why this unit of analysis was chosen over raw order-level data).

        **Result:** treatment mean **${naive['mean_treatment']:.2f}** vs.
        control mean **${naive['mean_control']:.2f}**
        (95% CI on the difference: **[${naive['ci_low']:.2f}, ${naive['ci_high']:.2f}]**).
        """
    )
    st.image(os.path.join(FIG_DIR, "01_outcome_distribution.png"))

# ---------------------------------------------------------------------
elif page == "2. CUPED Impact":
    st.header("CUPED: Variance Reduction")
    cuped = results["cuped_stats"]
    cuped_tt = results["cuped_ttest"]

    st.markdown(
        """
        **In plain terms:** every customer has a "typical" baseline spend level,
        measured *before* the experiment started. That baseline explains part of
        why some customers spend more than others, regardless of which group
        they're in. CUPED subtracts out this predictable, pre-existing variation,
        leaving a denoised outcome that isolates the actual treatment comparison
        more precisely. CUPED preserves the treatment-effect estimate **in
        expectation** under randomization -- it's an unbiased adjustment -- while
        reducing the outcome's variance. In any single finite sample, though, the
        adjusted point estimate can still shift slightly from the raw one (that's
        expected, and visible below), because theta itself is estimated with
        sampling noise. The real benefit is a tighter confidence interval, not an
        identical point estimate every run.
        """
    )

    c1, c2 = st.columns(2)
    c1.metric("Variance reduction", f"{cuped['variance_reduction_pct']:.1f}%")
    c2.metric(
        "Approx. sample-size savings for the same MDE",
        f"{cuped['approx_sample_size_savings_pct']:.1f}%",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.image(os.path.join(FIG_DIR, "02_cuped_variance_reduction.png"))
    with col2:
        st.image(os.path.join(FIG_DIR, "03_ci_comparison.png"))

    st.markdown(
        f"CUPED-adjusted p-value: **{cuped_tt['p_value']:.4f}** "
        f"(naive p-value: **{results['naive_ttest']['p_value']:.4f}**)"
    )

# ---------------------------------------------------------------------
elif page == "3. Guardrails":
    st.header("Guardrail Metrics")
    g = results["guardrail_latency"]

    st.markdown("Checking that the primary-metric win isn't masking a regression elsewhere.")

    st.metric(
        "Page latency: treatment vs. control",
        f"{g['abs_diff']:+.1f} ms",
        delta=f"{g['rel_diff_pct']:+.1f}%",
        delta_color="inverse",
    )
    if g["p_value"] < 0.05:
        st.warning(
            f"Guardrail flagged: latency is significantly higher in treatment "
            f"(p={g['p_value']:.2e}, 95% CI [{g['ci_low']:.1f}, {g['ci_high']:.1f}] ms). "
            f"This should be investigated before a full rollout."
        )
    else:
        st.success("No significant guardrail regression detected.")

# ---------------------------------------------------------------------
elif page == "4. Subgroup Analysis (CATE-lite)":
    st.header("Pre-Registered Subgroup Analysis")
    st.markdown(
        """
        Segments (`low_value` / `mid_value` / `high_value`) were defined from
        **pre-period average daily revenue**, before any outcome data was
        examined, and tested with a Bonferroni correction for the 3
        comparisons made. This is a simpler, more transparent alternative to
        a causal forest -- appropriate scope for a small, fixed number of
        pre-specified segments.
        """
    )
    st.image(os.path.join(FIG_DIR, "04_subgroup_effects.png"))
    st.dataframe(
        subgroup_df[
            ["segment", "n_treatment", "n_control", "abs_diff", "rel_diff_pct",
             "p_value", "p_value_bonferroni", "significant_bonferroni_0.05"]
        ].round(4),
        use_container_width=True,
    )

    st.subheader("Sanity check: can this method recover a known heterogeneous effect?")
    st.markdown(
        "A separate simulation injected a lift **only** in the `high_value` "
        "segment. The subgroup test correctly isolates it:"
    )
    het = pd.DataFrame(results["heterogeneous_effect_subgroup_check"])
    st.dataframe(
        het[["segment", "abs_diff", "rel_diff_pct", "p_value_bonferroni",
             "significant_bonferroni_0.05"]].round(4),
        use_container_width=True,
    )

# ---------------------------------------------------------------------
elif page == "5. Peeking Risk (Monte Carlo)":
    st.header("False-Positive Inflation from Repeated Peeking")
    p = results["peeking_simulation"]

    st.markdown(
        f"""
        {p['n_trials']} independent experiments were simulated under a
        **true zero treatment effect** -- so any "significant" result is, by
        definition, a false positive. Two stopping rules were compared on the
        exact same simulated data:
        """
    )

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Planned single look (day 14 only)",
        f"{p['planned_single_look_fp_rate']*100:.1f}%",
        help=f"95% CI: [{p['planned_single_look_fp_ci95'][0]*100:.1f}%, "
             f"{p['planned_single_look_fp_ci95'][1]*100:.1f}%]. Expected to be "
             f"close to alpha = 5% -- and it is.",
    )
    c2.metric(
        "Naive daily peeking",
        f"{p['naive_daily_peeking_fp_rate']*100:.1f}%",
        help=f"95% CI: [{p['naive_daily_peeking_fp_ci95'][0]*100:.1f}%, "
             f"{p['naive_daily_peeking_fp_ci95'][1]*100:.1f}%]. Checking every "
             f"day and stopping at the first p<0.05.",
    )
    c3.metric("Inflation factor", f"{p['inflation_factor']:.1f}x")

    st.caption(
        f"Based on {p['n_trials']:,} Monte Carlo trials. 95% Wilson CIs: "
        f"planned look [{p['planned_single_look_fp_ci95'][0]*100:.1f}%, "
        f"{p['planned_single_look_fp_ci95'][1]*100:.1f}%], naive peeking "
        f"[{p['naive_daily_peeking_fp_ci95'][0]*100:.1f}%, "
        f"{p['naive_daily_peeking_fp_ci95'][1]*100:.1f}%]."
    )

    st.image(os.path.join(FIG_DIR, "05_peeking_false_positive_rate.png"))
    st.image(os.path.join(FIG_DIR, "06_first_false_positive_day.png"))

    st.info(
        "Takeaway for stakeholders: if a test is checked daily and shipped the "
        "moment it looks significant, the real false-positive rate can be "
        "several times higher than the nominal 5% -- even when there's truly "
        "no effect. Committing to a single pre-planned analysis date (or "
        "using a formal sequential-testing method, noted as future work in "
        "the README) avoids this."
    )

# ---------------------------------------------------------------------
elif page == "6. Quasi-Experimental DiD & Synth Control":
    st.header("Quasi-Experimental Causal Inference")
    st.markdown(
        """
        When feature rollouts occur at a regional or market level (where unit-level
        randomization is impossible), **Difference-in-Differences (DiD)** and
        **Synthetic Control** estimate causal treatment effects while controlling
        for unobserved regional fixed effects and common time trends.
        """
    )
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Difference-in-Differences (TWFE)")
        st.image(os.path.join(FIG_DIR, "07_did_parallel_trends.png"))
    with col2:
        st.subheader("Synthetic Control Trajectory")
        st.image(os.path.join(FIG_DIR, "08_synthetic_control.png"))

    did_csv_path = os.path.join(RESULTS_DIR, "did_analysis.csv")
    if os.path.exists(did_csv_path):
        did_df = pd.read_csv(did_csv_path)
        st.dataframe(did_df, use_container_width=True)

# ---------------------------------------------------------------------
elif page == "7. Real Data (Hillstrom Email Campaign)":
    st.header("Real Open-Source Dataset: Kevin Hillstrom's Email Campaign")
    st.markdown(
        """
        Demonstrating the experimentation pipeline on a real 64,000-customer
        open-source email marketing test (**Mens E-Mail vs No E-Mail Control**).
        """
    )
    hillstrom_csv_path = os.path.join(RESULTS_DIR, "hillstrom_analysis_summary.csv")
    if os.path.exists(hillstrom_csv_path):
        h_df = pd.read_csv(hillstrom_csv_path)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Sample Size", f"{int(h_df['total_sample_size'].iloc[0]):,}")
        c2.metric("Control Mean Spend", f"${h_df['mean_spend_control'].iloc[0]:.2f}")
        c3.metric("Treatment Mean Spend", f"${h_df['mean_spend_treatment'].iloc[0]:.2f}")
        c4.metric("Relative Lift", f"{h_df['raw_lift_pct'].iloc[0]:.1f}%")

        st.subheader("Full Summary Statistics")
        st.dataframe(h_df.T, use_container_width=True)

