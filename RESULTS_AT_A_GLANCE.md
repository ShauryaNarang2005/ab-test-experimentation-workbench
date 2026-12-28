# A/B Test Experimentation Workbench — Verified Results

Verified summary generated from the local Python (`SciPy` / `Statsmodels`) + DuckDB SQL pipeline (`src/run_all.py`) and cross-checked against `results/`, `src/srm_check.py`, and the 10-test `pytest` suite (`10 passed`, `0` warnings).

*(Based on the open-source [`Madhusudhan9191/AB-Test-Analysis-Workbench`](https://github.com/Madhusudhan9191/AB-Test-Analysis-Workbench) codebase, audited, bug-fixed, and extended with automated SRM checks and Synthetic Control diagnostics.)*

---

## Executive Summary & Randomization Check

| Metric | Control | Treatment | Abs Lift | Rel Lift | Statistical Result |
|---|---|---|---|---|---|
| **14-Day Spend / Customer** | **$20.75** | **$22.42** | **+$1.67** | **+8.04%** | **p = 3.76e-06 (Significant)** |
| **Sample Size** | 16,957 | 17,043 | — | — | **Power >= 80% (N_req = 15,031/arm)** |
| **SRM Check (chi-square)** | Expected: 17,000 | Expected: 17,000 | — | — | **PASS (chi2 = 0.2175, p = 0.6409)** |

*Unit of analysis:* Cumulative 14-day spend per eligible customer (including `$0` non-purchasers), avoiding order-level independence violations.

---

## 1. CUPED Variance Reduction

Using 30-day pre-period spend (`X`) via `Y_CUPED = Y - theta * (X - X_bar)` with `theta = 5.34`:

| Metric | Raw Outcome | CUPED-Adjusted | Change |
|---|---|---|---|
| **Variance** | 1,106.95 | 1,021.15 | **-7.75%** |
| **Required N / Arm (80% Power)** | 15,031 | 13,866 | **-7.75% sample savings** |
| **Estimated Lift (95% CI)** | +$1.67 [$0.96, $2.38] | +$1.60 [$0.93, $2.28] | **Tighter CI; p = 3.66e-06** |

---

## 2. Operational Guardrail (Page Latency)

| Metric | Control | Treatment | Difference | Statistical Result | Status |
|---|---|---|---|---|---|
| **Page Latency (ms)** | 299.95 | 304.29 | **+4.34 ms (+1.45%)** | **t = 10.10, p = 6.04e-24** | **WARNING** |

**Rollout decision:** Conditional hold — verify mobile and p95 tail latency impact with engineering before shipping to 100% of users.

---

## 3. Pre-Registered Subgroup Analysis (Main Experiment, N = 34,000)

Segments defined strictly from pre-period daily revenue before examining outcomes. Multiple comparisons controlled via Bonferroni (`p_bonf = min(p * 3, 1.0)`). Both Dashboard Page 4 and `figures/04_subgroup_effects.png` plot Bonferroni-adjusted 98.33% confidence intervals so `low_value` visually crosses zero, matching `significant_bonferroni_0.05 = False`.

| Segment | N Control | N Treatment | Mean C | Mean T | Abs Lift | Rel Lift | Raw 95% CI | Raw p | Bonferroni p | Sig (0.05) |
|---|---|---|---|---|---|---|---|---|---|---|
| `low_value` | 5,660 | 5,674 | $11.47 | $12.52 | +$1.05 | +9.16% | [$0.18, $1.92] | 0.0180 | **0.0541** | **NO** |
| `mid_value` | 5,713 | 5,620 | $19.39 | $21.18 | +$1.79 | +9.24% | [$0.65, $2.94] | 0.0021 | **0.0064** | **YES** |
| `high_value` | 5,584 | 5,749 | $31.56 | $33.41 | +$1.85 | +5.85% | [$0.38, $3.31] | 0.0134 | **0.0403** | **YES** |

*Check:* Weighted averages match the top table (`$20.75` Control, `$22.42` Treatment).

*Separate Heterogeneous-Effect Demo (N = 20,000):* Only `high_value` is significant (`$30.76 -> $34.78`, `+$4.02`, `+13.07%`, `p_bonf = 0.0003`); `low_value` (`-$0.52`, `p_bonf = 1.00`) and `mid_value` (`-$0.38`, `p_bonf = 1.00`) show no significant lift.

---

## 4. Sequential Peeking Risk (2,000 A/A Null Trials)

- **Planned single look (Day 14 only):** **5.3%** false-positive rate (95% Wilson CI `[4.4%, 6.4%]`).
- **Naive daily peeking (Days 1–14):** **21.1%** false-positive rate (95% Wilson CI `[19.3%, 22.9%]`).
- **Inflation factor:** **4.21x** vs. the nominal 5.0% alpha target (**3.97x** vs. the simulated 5.3% single-look baseline).

---

## 5. Quasi-Experimental Causal Inference (Regional Rollout Simulation)

- **Difference-in-Differences (full-rank TWFE):** `+$148.72` (SE `8.34`, 95% CI `[132.32, 165.11]`), pre-period parallel trends test `p = 0.7227` (holds).
- **Synthetic Control (scaled SLSQP with analytic gradient):**
  - Pre-period RMSE: **$24.44** (in convex hull: `True`)
  - Post-treatment average effect: **+$152.03**
  - Active donor weights: `Region_6: 0.345`, `Region_10: 0.193`, `Region_8: 0.164`, `Region_4: 0.151`, `Region_7: 0.094`, `Region_3: 0.053`

---

## 6. When CUPED Works vs. Fails (Dirty Data & Real Hillstrom RCT)

- **Dirty Data Sensitivity:** Uncleaned outliers suppressed CUPED to **0.17%** variance reduction; after Winsorization, CUPED recovered to **7.59%**.
- **Real Dataset — Kevin Hillstrom MineThatData (64,000 rows; 3-arm SRM PASS, p = 0.9037):**
  - Slice: `Mens E-Mail` (`21,307`) vs. `No E-Mail` (`21,306`) = `42,613` customers (2-arm SRM `p = 0.9961`; `Womens E-Mail` of `21,387` excluded for a two-arm test).
  - Spend: **$0.65 -> $1.42** (`+$0.77`, **+117.93%**, `p = 1.16e-07`).
  - CUPED variance reduction: **0.04%** raw -> **0.05%** after 99th-percentile Winsorization (`$1,209.48` pre / `$233.30` post). Because most email recipients spend `$0`, historical spend weakly predicts post-email spend—highlighting when CUPED provides minimal value.

---

## 7. Fixes Implemented During Audit

1. **Dashboard rendering & formatting (`dashboard/app.py`):** Escaped `$` delimiters on Page 1, replaced `0.0000` p-values with scientific notation, fixed the `17,043 / 16,957` sample-size label, clarified the purchaser-only density plot and real-data Page 7 subtitle, added SRM checks on Pages 1 and 7, filled out Page 3 with raw latency means and a rollout recommendation, switched Page 7 to a clean key/value table (removing the Arrow serialization warning), and replaced deprecated `use_container_width=True` with `width="stretch"`.
2. **Plot accuracy (`src/run_all.py`):** Added variance labels to Fig 2, replaced unadjusted 95% CIs with Bonferroni-adjusted 98.33% CIs + ordered y-axis (`low_value -> mid_value -> high_value`) on Fig 4, and centered Fig 6's histogram bars over integer days `1–14`.
3. **Full-rank TWFE & Synthetic Control optimizer (`src/causal_quasi_exp.py`):** Removed collinear main-effect terms absorbed by region/day fixed effects (eliminating both `SingularMatrixWarning` messages) and scaled the Synthetic Control objective with an analytic gradient, bringing pre-period RMSE to `$24.44` (`in_convex_hull: True`).