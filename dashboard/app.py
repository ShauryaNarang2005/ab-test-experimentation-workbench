"""
app.py -- Streamlit dashboard for the A/B Testing Analysis Workbench.

Run from the project root with the pipeline outputs already generated:
    cd src && python run_all.py
    cd .. && streamlit run dashboard/app.py

This reads only from ../results and ../figures -- it does not re-run any
simulation, so it loads instantly and reflects whatever the last pipeline
run produced.
"""

import json
import os

import pandas as pd
from scipy.stats import chisquare, norm
import streamlit as st

st.set_page_config(page_title="A/B Test Workbench", layout="wide")

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
FIG_DIR = os.path.join(os.path.dirname(__file__), "..", "figures")


def fmt_pval(p: float) -> str:
    return f"{p:.2e}" if p < 0.0001 else f"{p:.4f}"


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
    "Core pages (1–6) use **simulated** data with a known, injected "
    "ground-truth effect for methodology validation; Page 7 runs on the "
    "**real** 64,000-customer Kevin Hillstrom email campaign dataset."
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
    n_t, n_c = naive["n_treatment"], naive["n_control"]
    chi2_stat, srm_p = chisquare([n_t, n_c], [(n_t + n_c) / 2, (n_t + n_c) / 2])
    srm_status = "PASS" if srm_p >= 0.01 else "FAIL (SRM detected)"

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sample size (T / C)", f"{n_t:,} / {n_c:,}")
    c2.metric("Required N for 80% power", f"{power['n_per_arm']:,} / arm")
    c3.metric("Observed lift", f"{naive['rel_diff_pct']:.1f}%")
    c4.metric("p-value (naive)", fmt_pval(naive["p_value"]))

    if power.get("is_adequately_powered", False):
        st.success(
            f"Adequately powered: {n_t:,} treatment and {n_c:,} control customers "
            f"meet the {power['n_per_arm']:,} per arm required for 80% power at the "
            f"pre-specified 5% relative MDE."
        )
    else:
        st.warning(
            f"UNDERPOWERED for the pre-specified 5% relative MDE: this run has "
            f"{n_t:,} treatment / {n_c:,} control customers, but {power['n_per_arm']:,} "
            f"per arm were required for 80% power."
        )

    st.info(
        f"**SRM Check (chi-square, 50/50 split):** {srm_status} "
        f"(observed {n_t:,} vs. {n_c:,}, chi2 = {chi2_stat:.4f}, p = {srm_p:.4f})."
    )

    st.markdown(
        f"""
        **Primary metric:** revenue per eligible customer, cumulative over the
        14-day experiment window (simulated customer-level panel; see README
        for why this unit of analysis was chosen over raw order-level data).

        **Result:** treatment mean **\\${naive['mean_treatment']:.2f}** vs.
        control mean **\\${naive['mean_control']:.2f}**
        (diff: **+\\${naive['abs_diff']:.2f}**, 95% CI:
        **[\\${naive['ci_low']:.2f}, \\${naive['ci_high']:.2f}]**).
        """
    )
    st.image(os.path.join(FIG_DIR, "01_outcome_distribution.png"))
    st.caption(
        "Note: The density plot above shows purchasers only (outcome > \\$0) for "
        "readability; headline means and the t-test include all eligible customers "
        "(including \\$0 non-purchasers)."
    )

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
        st.image(os.path.join(FIG_DIR, "02_cuped_variance_reduction.png"), width="stretch")
    with col2:
        st.image(os.path.join(FIG_DIR, "03_ci_comparison.png"), width="stretch")

    st.markdown(
        f"CUPED-adjusted p-value: **{fmt_pval(cuped_tt['p_value'])}** "
        f"(naive p-value: **{fmt_pval(results['naive_ttest']['p_value'])}**)"
    )
    st.caption(
        f"Raw variance: {cuped['variance_before']:.2f} | "
        f"CUPED-adjusted variance: {cuped['variance_after']:.2f} | "
        f"theta: {cuped['theta']:.2f}"
    )

# ---------------------------------------------------------------------
elif page == "3. Guardrails":
    st.header("Guardrail Metrics")
    g = results["guardrail_latency"]
    naive = results["naive_ttest"]

    st.markdown("Checking that the primary-metric win isn't masking a regression elsewhere.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Control mean latency", f"{g['mean_control']:.2f} ms")
    c2.metric("Treatment mean latency", f"{g['mean_treatment']:.2f} ms")
    c3.metric(
        "Difference (T - C)",
        f"{g['abs_diff']:+.2f} ms",
        delta=f"{g['rel_diff_pct']:+.2f}%",
        delta_color="inverse",
    )

    if g["p_value"] < 0.05:
        st.warning(
            f"Guardrail flagged: latency is significantly higher in treatment "
            f"(p = {g['p_value']:.2e}, 95% CI [{g['ci_low']:.2f}, {g['ci_high']:.2f}] ms). "
            f"This should be investigated before a full rollout."
        )
        st.info(
            f"**Rollout recommendation: Conditional hold.** Primary revenue lifted "
            f"+\\${naive['abs_diff']:.2f} ({naive['rel_diff_pct']:+.2f}%, "
            f"p = {fmt_pval(naive['p_value'])}), but page latency regressed by "
            f"+{g['abs_diff']:.2f} ms ({g['rel_diff_pct']:+.2f}%). Check mobile and "
            f"p95 tail latency impact with engineering before shipping to 100%."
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

    sub = subgroup_df.copy()
    m = len(sub)
    z_bonf = norm.ppf(1 - 0.05 / (2 * m))
    se = (sub["ci_high"] - sub["ci_low"]) / (2 * 1.96)
    sub["ci_low_bonf"] = sub["abs_diff"] - z_bonf * se
    sub["ci_high_bonf"] = sub["abs_diff"] + z_bonf * se
    sub["segment"] = pd.Categorical(
        sub["segment"], ["low_value", "mid_value", "high_value"], ordered=True
    )
    sub = sub.sort_values("segment")

    st.dataframe(
        sub[
            [
                "segment",
                "n_treatment",
                "n_control",
                "abs_diff",
                "rel_diff_pct",
                "ci_low_bonf",
                "ci_high_bonf",
                "p_value",
                "p_value_bonferroni",
                "significant_bonferroni_0.05",
            ]
        ].round(4),
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Both the forest plot above and `ci_low_bonf` / `ci_high_bonf` show "
        f"Bonferroni-adjusted {100 * (1 - 0.05 / m):.2f}% confidence intervals "
        f"(alpha / {m} = {0.05 / m:.4f}), matching `significant_bonferroni_0.05`."
    )

    st.subheader("Sanity check: can this method recover a known heterogeneous effect?")
    st.markdown(
        "A separate simulation injected a lift **only** in the `high_value` "
        "segment. The subgroup test correctly isolates it:"
    )
    het = pd.DataFrame(results["heterogeneous_effect_subgroup_check"]).copy()
    het["segment"] = pd.Categorical(
        het["segment"], ["low_value", "mid_value", "high_value"], ordered=True
    )
    het = het.sort_values("segment")
    st.dataframe(
        het[
            [
                "segment",
                "abs_diff",
                "rel_diff_pct",
                "p_value_bonferroni",
                "significant_bonferroni_0.05",
            ]
        ].round(4),
        width="stretch",
        hide_index=True,
    )

# ---------------------------------------------------------------------
elif page == "5. Peeking Risk (Monte Carlo)":
    st.header("False-Positive Inflation from Repeated Peeking")
    p = results["peeking_simulation"]
    sim_inflation = (
        p["naive_daily_peeking_fp_rate"] / p["planned_single_look_fp_rate"]
        if p["planned_single_look_fp_rate"] > 0
        else float("nan")
    )

    st.markdown(
        f"""
        {p['n_trials']:,} independent experiments were simulated under a
        **true zero treatment effect** -- so any "significant" result is, by
        definition, a false positive. Two stopping rules were compared on the
        exact same simulated data:
        """
    )

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Planned single look (day 14 only)",
        f"{p['planned_single_look_fp_rate']*100:.1f}%",
        help=(
            f"95% Wilson CI: [{p['planned_single_look_fp_ci95'][0]*100:.1f}%, "
            f"{p['planned_single_look_fp_ci95'][1]*100:.1f}%]."
        ),
    )
    c2.metric(
        "Naive daily peeking",
        f"{p['naive_daily_peeking_fp_rate']*100:.1f}%",
        help=(
            f"95% Wilson CI: [{p['naive_daily_peeking_fp_ci95'][0]*100:.1f}%, "
            f"{p['naive_daily_peeking_fp_ci95'][1]*100:.1f}%]. Checking every "
            f"day and stopping at the first p < 0.05."
        ),
    )
    c3.metric(
        "Inflation factor (vs. 5% alpha)",
        f"{p['inflation_factor']:.2f}x",
        help=f"Versus the simulated {p['planned_single_look_fp_rate']*100:.1f}% single-look baseline: {sim_inflation:.2f}x.",
    )

    st.caption(
        f"Based on {p['n_trials']:,} Monte Carlo trials. 95% Wilson CIs: "
        f"planned look [{p['planned_single_look_fp_ci95'][0]*100:.1f}%, "
        f"{p['planned_single_look_fp_ci95'][1]*100:.1f}%], naive peeking "
        f"[{p['naive_daily_peeking_fp_ci95'][0]*100:.1f}%, "
        f"{p['naive_daily_peeking_fp_ci95'][1]*100:.1f}%]. "
        f"Inflation vs. simulated single-look baseline: {sim_inflation:.2f}x."
    )

    st.image(os.path.join(FIG_DIR, "05_peeking_false_positive_rate.png"))
    st.image(os.path.join(FIG_DIR, "06_first_false_positive_day.png"))

    st.info(
        "Takeaway for stakeholders: if a test is checked daily and shipped the "
        "moment it looks significant, the real false-positive rate rises to "
        "several times the nominal 5% -- even under a true zero effect. "
        "Committing to a single pre-planned analysis date (or using sequential "
        "testing such as mSPRT / alpha-spending, discussed in "
        "`docs/PRODUCTION_FAILURE_MODES.md`) avoids this."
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
        st.image(os.path.join(FIG_DIR, "07_did_parallel_trends.png"), width="stretch")
    with col2:
        st.subheader("Synthetic Control Trajectory")
        st.image(os.path.join(FIG_DIR, "08_synthetic_control.png"), width="stretch")

    did_csv_path = os.path.join(RESULTS_DIR, "did_analysis.csv")
    if os.path.exists(did_csv_path):
        did_df = pd.read_csv(did_csv_path).copy()
        for col in ["did_estimate", "se", "ci_low", "ci_high"]:
            if col in did_df.columns:
                did_df[col] = did_df[col].round(3)
        if "p_value" in did_df.columns:
            did_df["p_value"] = did_df["p_value"].apply(fmt_pval)
        if "parallel_trends_pval" in did_df.columns:
            did_df["parallel_trends_pval"] = did_df["parallel_trends_pval"].round(4)
        st.dataframe(did_df, width="stretch", hide_index=True)

    synth_csv_path = os.path.join(RESULTS_DIR, "synth_control_summary.csv")
    if os.path.exists(synth_csv_path):
        s_df = pd.read_csv(synth_csv_path).copy()
        for col in ["pre_rmse", "post_avg_effect"]:
            if col in s_df.columns:
                s_df[col] = s_df[col].round(2)
        st.subheader("Synthetic Control Fit Diagnostics")
        st.dataframe(s_df, width="stretch", hide_index=True)
        if "in_convex_hull" in s_df.columns and not bool(s_df["in_convex_hull"].iloc[0]):
            st.caption(
                "Note: Region_1's pre-period mean lies outside the donor regions' "
                "convex hull, so a non-negative weighted average cannot match its "
                "pre-period level exactly without an intercept shift."
            )

# ---------------------------------------------------------------------
elif page == "7. Real Data (Hillstrom Email Campaign)":
    st.header("Real Open-Source Dataset: Kevin Hillstrom's Email Campaign")
    st.markdown(
        """
        Validating the experimentation pipeline on a real **64,000-customer**
        open-source email marketing RCT (**Mens E-Mail vs. No E-Mail Control**;
        the `Womens E-Mail` arm of 21,387 customers is excluded here for a
        clean two-arm comparison).
        """
    )
    hillstrom_csv_path = os.path.join(RESULTS_DIR, "hillstrom_analysis_summary.csv")
    if os.path.exists(hillstrom_csv_path):
        h_df = pd.read_csv(hillstrom_csv_path)
        row = h_df.iloc[0]
        n_t = int(row["n_treatment"])
        n_c = int(row["n_control"])
        chi2_stat, srm_p = chisquare([n_t, n_c], [(n_t + n_c) / 2, (n_t + n_c) / 2])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Two-arm Sample Size", f"{int(row['total_sample_size']):,}")
        c2.metric("Control Mean Spend", f"${row['mean_spend_control']:.2f}")
        c3.metric("Treatment Mean Spend", f"${row['mean_spend_treatment']:.2f}")
        c4.metric("Relative Lift", f"{row['raw_lift_pct']:.1f}%")

        st.info(
            f"**Two-arm SRM Check:** {'PASS' if srm_p >= 0.01 else 'FAIL'} "
            f"(Mens E-Mail: {n_t:,} vs. No E-Mail: {n_c:,}, chi2 = {chi2_stat:.4f}, "
            f"p = {srm_p:.4f}). Notice why CUPED barely helps here "
            f"({row.get('raw_cuped_var_reduction_pct', 0.0):.2f}% raw / "
            f"{row.get('clean_cuped_var_reduction_pct', 0.0):.2f}% cleaned vs. "
            f"{results['cuped_stats']['variance_reduction_pct']:.1f}% in the simulated test): "
            f"historical spend weakly predicts post-email spend under heavy zero-inflation."
        )

        st.subheader("Full Summary Statistics")
        summary_rows = [
            ("Dataset", str(row.get("dataset_name", "Hillstrom MineThatData"))),
            ("Total sample size (2-arm)", f"{int(row['total_sample_size']):,}"),
            ("Treatment count (Mens E-Mail)", f"{n_t:,}"),
            ("Control count (No E-Mail)", f"{n_c:,}"),
            ("Control mean spend", f"${row['mean_spend_control']:.4f}"),
            ("Treatment mean spend", f"${row['mean_spend_treatment']:.4f}"),
            ("Absolute lift", f"+${row['raw_lift_abs']:.4f}"),
            ("Relative lift", f"{row['raw_lift_pct']:.2f}%"),
            ("Raw Welch p-value", fmt_pval(float(row["raw_p_value"]))),
        ]
        if "raw_cuped_var_reduction_pct" in h_df.columns:
            summary_rows.append(
                ("CUPED variance reduction (raw)", f"{float(row['raw_cuped_var_reduction_pct']):.4f}%")
            )
        if "winsor_99th_pre_spend_cap" in h_df.columns:
            summary_rows.append(
                ("99th-pct pre-spend cap", f"${float(row['winsor_99th_pre_spend_cap']):,.2f}")
            )
        if "winsor_99th_post_spend_cap" in h_df.columns:
            summary_rows.append(
                ("99th-pct post-spend cap", f"${float(row['winsor_99th_post_spend_cap']):,.2f}")
            )
        if "clean_cuped_var_reduction_pct" in h_df.columns:
            summary_rows.append(
                ("CUPED variance reduction (Winsorized)", f"{float(row['clean_cuped_var_reduction_pct']):.4f}%")
            )
        if "clean_cuped_p_value" in h_df.columns:
            summary_rows.append(
                ("Cleaned CUPED p-value", fmt_pval(float(row["clean_cuped_p_value"])))
            )

        summary_display = pd.DataFrame(summary_rows, columns=["Metric", "Value"])
        st.dataframe(summary_display, width="stretch", hide_index=True)