"""
run_all.py
----------
Orchestrates the full workbench pipeline and writes all outputs (figures,
CSVs, a JSON results summary) that the dashboard reads from. Run this
script first: `python3 run_all.py`
"""

import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analysis import cuped_adjust, guardrail_test, power_analysis, subgroup_analysis, welch_ttest
from causal_quasi_exp import run_quasi_exp_pipeline
from peeking_simulation import monte_carlo_peeking
from real_data_pipeline import run_dirty_data_pipeline
from run_hillstrom_experiment import analyze_hillstrom_dataset
from simulate import simulate_experiment
from sql_layer import build_customer_level_table

sns.set_theme(style="whitegrid", palette="deep")
FIG_DIR = "../figures"
RESULTS_DIR = "../results"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

results = {}

print("=" * 70)
print("1. MAIN EXPERIMENT: simulate a real (non-zero) effect, end to end")
print("=" * 70)

daily_panel, customers = simulate_experiment(
    n_customers=34_000,   # sized to meet the 80%-power requirement computed below with margin
    true_lift_pct=0.08,   # ground truth: treatment lifts revenue 8%
    seed=42,
)
cust_table = build_customer_level_table(daily_panel, customers)
cust_table["guardrail_latency_ms"] = np.random.default_rng(1).normal(
    loc=np.where(cust_table["treatment"], 305, 300), scale=40
)  # simulated guardrail metric: page latency -- INTENTIONALLY simulated as
   # ~5ms worse in treatment, to demonstrate the guardrail catching a real regression

# --- Power analysis ---
baseline_std = cust_table.loc[~cust_table["treatment"], "outcome"].std()
mde_abs = 0.05 * cust_table.loc[~cust_table["treatment"], "outcome"].mean()  # 5% relative MDE
power_result = power_analysis(baseline_std=baseline_std, mde_abs=mde_abs)

actual_n_per_arm = int(cust_table["treatment"].sum())  # will compare to required n_per_arm below
power_result["actual_n_per_arm"] = actual_n_per_arm
power_result["is_adequately_powered"] = actual_n_per_arm >= power_result["n_per_arm"]
results["power_analysis"] = power_result
print("Power analysis:", power_result)
if not power_result["is_adequately_powered"]:
    print(
        f"WARNING: experiment is UNDERPOWERED for the pre-specified 5% MDE. "
        f"Need {power_result['n_per_arm']:,} per arm, have {actual_n_per_arm:,}."
    )

# --- Naive (uncorrected) analysis ---
naive_result = welch_ttest(
    cust_table.loc[cust_table["treatment"], "outcome"].values,
    cust_table.loc[~cust_table["treatment"], "outcome"].values,
)
results["naive_ttest"] = naive_result
print("\nNaive t-test:", naive_result)

# --- CUPED ---
cust_cuped, cuped_stats = cuped_adjust(
    cust_table, outcome_col="outcome", covariate_col="pre_period_covariate"
)
cuped_result = welch_ttest(
    cust_cuped.loc[cust_cuped["treatment"], "outcome_cuped"].values,
    cust_cuped.loc[~cust_cuped["treatment"], "outcome_cuped"].values,
)
results["cuped_stats"] = cuped_stats
results["cuped_ttest"] = cuped_result
print("\nCUPED variance reduction:", cuped_stats)
print("CUPED-adjusted t-test:", cuped_result)

# --- Guardrail ---
guardrail_result = guardrail_test(cust_table, guardrail_col="guardrail_latency_ms")
results["guardrail_latency"] = guardrail_result
print("\nGuardrail (latency) test:", guardrail_result)

# --- Pre-registered subgroup analysis ---
subgroup_df = subgroup_analysis(cust_table, outcome_col="outcome")
subgroup_df["experiment_id"] = "EXP001"
subgroup_df["segment_id"] = subgroup_df["segment"]
subgroup_df["segment_name"] = subgroup_df["segment"].str.replace("_", " ").str.title()
results["subgroup_analysis"] = subgroup_df.to_dict(orient="records")
print("\nSubgroup analysis:\n", subgroup_df)

# Add arm_id, experiment_id, and cuped_spend to cust_table for fact table exports
cust_table["experiment_id"] = "EXP001"
cust_table["arm_id"] = np.where(cust_table["treatment"], 1, 0)
cust_table["segment_id"] = cust_table["segment"]
cust_table["experiment_day"] = 14
cust_table["pre_period_spend"] = cust_table["pre_period_covariate"]
cust_table["treatment_spend"] = cust_table["outcome"]
cust_table["cuped_spend"] = cust_cuped["outcome_cuped"]
cust_table["delta"] = cust_table["treatment_spend"] - cust_table["pre_period_spend"]

cust_table.to_csv(f"{RESULTS_DIR}/customer_level_table.csv", index=False)
subgroup_df.to_csv(f"{RESULTS_DIR}/subgroup_analysis.csv", index=False)

# Export Fact & Dimension Tables for Power BI
# --- Dimensions ---
dim_exp = pd.DataFrame([{
    "experiment_id": "EXP001",
    "experiment_name": "E-commerce Revenue Lift & CUPED Optimization",
    "baseline_days": 30,
    "experiment_days": 14,
    "target_mde_pct": 0.05,
    "target_power": 0.80,
    "alpha": 0.05,
}])
dim_exp.to_csv(f"{RESULTS_DIR}/dim_experiment.csv", index=False)

dim_arm = pd.DataFrame([
    {"experiment_id": "EXP001", "arm_id": 0, "arm_name": "Control", "is_treatment": False},
    {"experiment_id": "EXP001", "arm_id": 1, "arm_name": "Treatment", "is_treatment": True},
])
dim_arm.to_csv(f"{RESULTS_DIR}/dim_arm.csv", index=False)

dim_segment = pd.DataFrame([
    {"experiment_id": "EXP001", "segment_id": "low_value", "segment_name": "Low Value", "description": "Bottom 33% pre-period daily spend"},
    {"experiment_id": "EXP001", "segment_id": "mid_value", "segment_name": "Mid Value", "description": "Middle 33% pre-period daily spend"},
    {"experiment_id": "EXP001", "segment_id": "high_value", "segment_name": "High Value", "description": "Top 34% pre-period daily spend"},
])
dim_segment.to_csv(f"{RESULTS_DIR}/dim_segment.csv", index=False)

dim_date = pd.DataFrame([
    {"experiment_id": "EXP001", "experiment_day": d, "day_label": f"Day {d}"}
    for d in range(1, 15)
])
dim_date.to_csv(f"{RESULTS_DIR}/dim_date.csv", index=False)

# --- Fact Tables ---
fact_exp = cust_table[[
    "experiment_id", "customer_id", "arm_id", "segment_id", "experiment_day",
    "pre_period_spend", "treatment_spend", "cuped_spend", "delta"
]]
fact_exp.to_csv(f"{RESULTS_DIR}/fact_experiment.csv", index=False)

fact_guardrails = cust_table[[
    "experiment_id", "customer_id", "arm_id", "guardrail_latency_ms"
]]
fact_guardrails.to_csv(f"{RESULTS_DIR}/fact_guardrails.csv", index=False)

fact_subgroups = cust_table[[
    "experiment_id", "customer_id", "arm_id", "segment_id",
    "pre_period_spend", "treatment_spend"
]]
fact_subgroups.to_csv(f"{RESULTS_DIR}/fact_subgroups.csv", index=False)

print("\n" + "=" * 70)
print("2. HETEROGENEOUS EFFECT DEMO (for subgroup chart honesty check)")
print("=" * 70)
daily_het, cust_het = simulate_experiment(
    n_customers=20_000,
    heterogeneous_segment_lift={"high_value": 0.15, "mid_value": 0.03, "low_value": 0.0},
    seed=7,
)
cust_het_table = build_customer_level_table(daily_het, cust_het)
het_subgroup_df = subgroup_analysis(cust_het_table, outcome_col="outcome")
het_subgroup_df["experiment_id"] = "EXP001"
het_subgroup_df["segment_id"] = het_subgroup_df["segment"]
het_subgroup_df["segment_name"] = het_subgroup_df["segment"].str.replace("_", " ").str.title()
results["heterogeneous_effect_subgroup_check"] = het_subgroup_df.to_dict(orient="records")
het_subgroup_df.to_csv(f"{RESULTS_DIR}/heterogeneous_subgroup_analysis.csv", index=False)
print(het_subgroup_df)

print("\n" + "=" * 70)
print("3. MONTE CARLO PEEKING SIMULATION (true null effect)")
print("=" * 70)
peeking_result = monte_carlo_peeking(n_trials=2000, n_customers=2000, experiment_days=14, seed=99)
results["peeking_simulation"] = {
    "n_trials": peeking_result["n_trials"],
    "alpha": peeking_result["alpha"],
    "planned_single_look_fp_rate": peeking_result["planned_single_look_fp_rate"],
    "planned_single_look_fp_ci95": list(peeking_result["planned_single_look_fp_ci95"]),
    "naive_daily_peeking_fp_rate": peeking_result["naive_daily_peeking_fp_rate"],
    "naive_daily_peeking_fp_ci95": list(peeking_result["naive_daily_peeking_fp_ci95"]),
    "inflation_factor": peeking_result["inflation_factor"],
    "cum_fp_rate_by_day": peeking_result["cum_fp_rate_by_day"],
}
print(results["peeking_simulation"])

# Export Peeking Fact & Summary Exports for Power BI + Raw Monte Carlo Log
raw_p = peeking_result["raw_pvalues"]
n_trials, n_days = raw_p.shape

# Raw Monte Carlo simulation log for research/debugging
raw_rows = []
for t in range(n_trials):
    for d in range(n_days):
        pval = raw_p[t, d]
        raw_rows.append({
            "experiment_id": "EXP001",
            "trial_id": t + 1,
            "day": d + 1,
            "p_value": pval,
            "is_significant": pval < peeking_result["alpha"],
        })
raw_peeking_df = pd.DataFrame(raw_rows)
raw_peeking_df.to_csv(f"{RESULTS_DIR}/raw_peeking_simulations.csv", index=False)

# Summarized Peeking Fact Table for Power BI
from statsmodels.stats.proportion import proportion_confint

daily_peeking_summary_rows = []
for d in range(n_days):
    fp_mask = (raw_p[:, :d+1] < peeking_result["alpha"]).any(axis=1)
    fp_count = int(fp_mask.sum())
    fp_rate = fp_count / n_trials
    ci_low, ci_high = proportion_confint(fp_count, n_trials, alpha=0.05, method="wilson")
    daily_peeking_summary_rows.append({
        "experiment_id": "EXP001",
        "experiment_day": d + 1,
        "trials": n_trials,
        "false_positives": fp_count,
        "false_positive_rate": fp_rate,
        "ci_lower": ci_low,
        "ci_upper": ci_high,
    })
fact_peeking_daily = pd.DataFrame(daily_peeking_summary_rows)
fact_peeking_daily.to_csv(f"{RESULTS_DIR}/fact_peeking_daily_summary.csv", index=False)

# Additional Summaries
power_summary = pd.DataFrame([{
    "experiment_id": "EXP001",
    "original_n_per_arm": power_result["n_per_arm"],
    "cuped_n_per_arm": int(np.ceil(power_result["n_per_arm"] * (1 - cuped_stats["variance_reduction_pct"] / 100))),
    "actual_n_per_arm": actual_n_per_arm,
    "target_power": power_result["target_power"],
    "alpha": power_result["alpha"],
    "mde_pct": 0.05,
    "is_adequately_powered": power_result["is_adequately_powered"],
}])
power_summary.to_csv(f"{RESULTS_DIR}/power_analysis_summary.csv", index=False)

cuped_summary = pd.DataFrame([{
    "experiment_id": "EXP001",
    "variance_before": cuped_stats["variance_before"],
    "variance_after": cuped_stats["variance_after"],
    "variance_reduction_pct": cuped_stats["variance_reduction_pct"],
    "sample_savings_pct": cuped_stats["approx_sample_size_savings_pct"],
    "theta": cuped_stats["theta"],
}])
cuped_summary.to_csv(f"{RESULTS_DIR}/cuped_summary.csv", index=False)

lat_diff_pct = guardrail_result["rel_diff_pct"]
lat_p = guardrail_result["p_value"]
status_str = "BREACH" if (lat_diff_pct > 5.0 and lat_p < 0.05) else ("WARNING" if (lat_diff_pct > 3.0 and lat_p < 0.05) else "NORMAL")

guardrail_summary = pd.DataFrame([{
    "experiment_id": "EXP001",
    "latency_mean_control": guardrail_result["mean_control"],
    "latency_mean_treatment": guardrail_result["mean_treatment"],
    "latency_delta_ms": guardrail_result["abs_diff"],
    "latency_delta_pct": lat_diff_pct,
    "p_value": lat_p,
    "status": status_str,
}])
guardrail_summary.to_csv(f"{RESULTS_DIR}/guardrail_summary.csv", index=False)

peeking_summary = pd.DataFrame([{
    "experiment_id": "EXP001",
    "planned_fp_rate": peeking_result["planned_single_look_fp_rate"],
    "planned_ci_low": peeking_result["planned_single_look_fp_ci95"][0],
    "planned_ci_high": peeking_result["planned_single_look_fp_ci95"][1],
    "naive_fp_rate": peeking_result["naive_daily_peeking_fp_rate"],
    "naive_ci_low": peeking_result["naive_daily_peeking_fp_ci95"][0],
    "naive_ci_high": peeking_result["naive_daily_peeking_fp_ci95"][1],
    "inflation_factor": peeking_result["inflation_factor"],
}])
peeking_summary.to_csv(f"{RESULTS_DIR}/peeking_summary.csv", index=False)

first_sig_day = np.array([
    (np.argmax(row < 0.05) + 1) if (row < 0.05).any() else np.nan
    for row in raw_p
])
counts_by_day = pd.Series(first_sig_day[~np.isnan(first_sig_day)]).value_counts().sort_index()
hist_rows = [{"experiment_id": "EXP001", "experiment_day": int(d), "trial_count": int(counts_by_day.get(d, 0))} for d in range(1, 15)]
peeking_first_day_hist = pd.DataFrame(hist_rows)
peeking_first_day_hist.to_csv(f"{RESULTS_DIR}/peeking_first_day_hist.csv", index=False)


# ============== FIGURES ==============

# Fig 1: outcome distribution treatment vs control (raw)
fig, ax = plt.subplots(figsize=(7, 4.5))
sns.kdeplot(cust_table.loc[cust_table["treatment"] & (cust_table["outcome"] > 0), "outcome"],
            label="Treatment", fill=True, alpha=0.4, ax=ax, clip=(0, 300))
sns.kdeplot(cust_table.loc[~cust_table["treatment"] & (cust_table["outcome"] > 0), "outcome"],
            label="Control", fill=True, alpha=0.4, ax=ax, clip=(0, 300))
ax.set_title("Distribution of 14-day revenue per customer (purchasers only)")
ax.set_xlabel("Revenue ($)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/01_outcome_distribution.png", dpi=150)
plt.close()

# Fig 2: CUPED variance reduction (before/after)
fig, ax = plt.subplots(figsize=(6, 4.5))
vars_vals = [cuped_stats["variance_before"], cuped_stats["variance_after"]]
bars = ax.bar(["Raw outcome", "CUPED-adjusted"], vars_vals, color=["#888888", "#2b6cb0"])
for bar, val in zip(bars, vars_vals):
    ax.text(bar.get_x() + bar.get_width() / 2, val * 1.015, f"{val:,.1f}",
            ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylim(0, max(vars_vals) * 1.15)
ax.set_ylabel("Variance")
ax.set_title(f"CUPED variance reduction: {cuped_stats['variance_reduction_pct']:.1f}%")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/02_cuped_variance_reduction.png", dpi=150)
plt.close()

# Fig 3: naive vs CUPED confidence intervals
fig, ax = plt.subplots(figsize=(6.5, 4))
labels = ["Naive t-test", "CUPED-adjusted"]
means = [naive_result["abs_diff"], cuped_result["abs_diff"]]
ci_lows = [naive_result["ci_low"], cuped_result["ci_low"]]
ci_highs = [naive_result["ci_high"], cuped_result["ci_high"]]
errs = [[m - lo for m, lo in zip(means, ci_lows)], [hi - m for m, hi in zip(means, ci_highs)]]
ax.errorbar(means, labels, xerr=errs, fmt="o", capsize=6, markersize=8, color="#2b6cb0")
ax.axvline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel("Estimated treatment effect on revenue ($, 95% CI)")
ax.set_title("Tighter CI from CUPED at the same sample size")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/03_ci_comparison.png", dpi=150)
plt.close()

# Fig 4: subgroup effects (pre-registered, Bonferroni-adjusted CIs)
from scipy.stats import norm
fig, ax = plt.subplots(figsize=(7.5, 4.5))
plot_df = subgroup_df.copy()
m_segs = len(plot_df)
z_bonf = norm.ppf(1 - 0.05 / (2 * m_segs))
se_sub = (plot_df["ci_high"] - plot_df["ci_low"]) / (2 * 1.96)
plot_df["bonf_half"] = z_bonf * se_sub
plot_df["segment"] = pd.Categorical(
    plot_df["segment"], ["low_value", "mid_value", "high_value"], ordered=True
)
plot_df = plot_df.sort_values("segment")
seg_order = plot_df["segment"].astype(str).tolist()
ax.errorbar(
    plot_df["abs_diff"], seg_order,
    xerr=plot_df["bonf_half"],
    fmt="o", capsize=6, color="#2b6cb0",
)
for _, r in plot_df.iterrows():
    tag = "sig" if r["significant_bonferroni_0.05"] else "NS"
    ax.text(
        r["abs_diff"], str(r["segment"]),
        f"  +${r['abs_diff']:.2f} (p_bonf={r['p_value_bonferroni']:.3f}, {tag})",
        va="bottom", ha="center", fontsize=8,
    )
ax.axvline(0, color="gray", linestyle="--", linewidth=1)
ax.set_xlabel(f"Estimated treatment effect on revenue ($, Bonferroni {100 * (1 - 0.05 / m_segs):.2f}% CI)")
ax.set_title("Pre-registered subgroup effects (Bonferroni-adjusted CIs)")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/04_subgroup_effects.png", dpi=150)
plt.close()

# Fig 5: peeking simulation - cumulative false positive rate by day
fig, ax = plt.subplots(figsize=(7.5, 4.5))
days = list(range(1, len(peeking_result["cum_fp_rate_by_day"]) + 1))
ax.plot(days, peeking_result["cum_fp_rate_by_day"], marker="o", color="#c53030",
        label="Naive peeking: cumulative false-positive rate")
naive_ci = results["peeking_simulation"]["naive_daily_peeking_fp_ci95"]
ax.axhspan(naive_ci[0], naive_ci[1], color="#c53030", alpha=0.08,
           label="95% CI on final naive peeking rate")
ax.axhline(0.05, color="gray", linestyle="--", label="Nominal alpha = 0.05")
ax.axhline(peeking_result["planned_single_look_fp_rate"], color="#2b6cb0", linestyle=":",
           label=f"Planned single look (day {len(days)} only)")
ax.set_xlabel("Day of monitoring (stopped peeking after this day)")
ax.set_ylabel("False-positive rate (true effect = 0)")
ax.set_title(f"False-positive inflation from repeated daily peeking (n={peeking_result['n_trials']:,} trials)")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/05_peeking_false_positive_rate.png", dpi=150)
plt.close()

# Fig 6: distribution of "day first crossed significance" under the null
fig, ax = plt.subplots(figsize=(7, 4.5))
raw_p = peeking_result["raw_pvalues"]
first_sig_day = np.array([
    (np.argmax(row < 0.05) + 1) if (row < 0.05).any() else np.nan
    for row in raw_p
])
sns.histplot(first_sig_day[~np.isnan(first_sig_day)], bins=np.arange(0.5, 15.5, 1), ax=ax, color="#c53030")
ax.set_xticks(range(1, 15))
ax.set_xlabel("Day a false positive first appeared (null effect)")
ax.set_ylabel("Number of simulated trials")
ax.set_title("When naive peeking gets fooled")
plt.tight_layout()
plt.savefig(f"{FIG_DIR}/06_first_false_positive_day.png", dpi=150)
plt.close()

with open(f"{RESULTS_DIR}/results_summary.json", "w") as f:
    json.dump(results, f, indent=2, default=float)

print("\n" + "=" * 70)
print("4. QUASI-EXPERIMENTAL CAUSAL INFERENCE (DiD & Synthetic Control)")
print("=" * 70)
run_quasi_exp_pipeline()

print("\n" + "=" * 70)
print("5. REAL-WORLD DIRTY DATA PREPROCESSING & ROBUST CUPED")
print("=" * 70)
run_dirty_data_pipeline()

print("\n" + "=" * 70)
print("6. REAL OPEN-SOURCE DATASET (Kevin Hillstrom MineThatData Email Test)")
print("=" * 70)
analyze_hillstrom_dataset()

print("\nAll figures written to", FIG_DIR)
print("Results summary written to", f"{RESULTS_DIR}/results_summary.json")
