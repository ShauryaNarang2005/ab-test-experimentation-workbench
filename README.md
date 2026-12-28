# A/B Test Experimentation Workbench

An audited, bug-fixed, end-to-end A/B testing workbench in **Python (`SciPy`, `Statsmodels`)**, **DuckDB SQL**, and **Streamlit**, covering randomization validation (SRM), power analysis, CUPED variance reduction, operational guardrails, pre-registered subgroup testing, dirty-data sensitivity, quasi-experimental DiD/Synthetic Control, and sequential peeking risk—tested on both a simulated customer-day panel (`N = 34,000`) and Kevin Hillstrom's real MineThatData email campaign (`N = 64,000`).

> **Attribution:** Cloned locally from [`Madhusudhan9191/AB-Test-Analysis-Workbench`](https://github.com/Madhusudhan9191/AB-Test-Analysis-Workbench), then audited against exported CSVs, extended with automated Sample Ratio Mismatch checks (`src/srm_check.py`), patched to fix Bonferroni CI plotting, Synthetic Control optimization, TWFE collinearity warnings, and Streamlit rendering bugs, and verified with `pytest` (**10 passed, 0 warnings**).

---

## Verified Headline Results

Full tables and breakdowns live in **[`RESULTS_AT_A_GLANCE.md`](RESULTS_AT_A_GLANCE.md)**.

| Check / Finding | Key Numbers | Takeaway |
|---|---|---|
| **SRM Validation (`src/srm_check.py`)** | Main 2-arm: `p = 0.6409` \| Hillstrom 3-arm: `p = 0.9037` \| 2-arm slice: `p = 0.9961` | All splits pass chi-square randomization checks (`alpha = 0.01`) |
| **Primary Metric (14-Day Spend)** | Control `$20.75` (`16,957`) vs. Treatment `$22.42` (`17,043`) — `+$1.67` (`+8.04%`, `p = 3.76e-06`) | Powered at `>= 80%` (`N_req = 15,031/arm` at 5% relative MDE) |
| **CUPED Variance Reduction** | Variance `1,106.95 -> 1,021.15` (`-7.75%`); lift `+$1.67 [$0.96, $2.38] -> +$1.60 [$0.93, $2.28]` (`p = 3.66e-06`) | Removes pre-period noise (`theta = 5.34`), saving ~7.8% sample size |
| **Guardrail (Page Latency)** | `299.95 ms -> 304.29 ms` (`+4.34 ms`, `+1.45%`, `t = 10.10`, `p = 6.04e-24`) | **Conditional hold** — check mobile/p95 tail latency before shipping |
| **Pre-Registered Subgroups** | `mid_value`: `p_bonf = 0.0064` (YES) \| `high_value`: `0.0403` (YES) \| `low_value`: `0.0541` (NO) | Plot displays Bonferroni-adjusted 98.33% CIs matching decisions |
| **Daily Peeking (2,000 A/A Trials)** | Single Day-14 look: `5.3%` `[4.4%, 6.4%]` vs. daily peeking: `21.1%` `[19.3%, 22.9%]` | `4.21x` nominal `5.0%` alpha (`3.97x` simulated `5.3%` baseline) |
| **DiD & Synthetic Control** | DiD: `+$148.72` (parallel trends `p = 0.7227`) \| Synth Control: `+$152.03` (pre-RMSE `$24.44`) | Both quasi-experimental methods closely recover regional lift |
| **When CUPED Works vs. Fails** | Dirty data: `0.17% -> 7.59%` after Winsorization \| Hillstrom (`42,613`): `+$0.77` (`+117.93%`, `p = 1.16e-07`), CUPED `0.04% -> 0.05%` | Outliers break raw CUPED; weak pre/post correlation gives minimal gain |

![CUPED Variance Reduction](figures/02_cuped_variance_reduction.png)
![Pre-registered Subgroup Effects](figures/04_subgroup_effects.png)
![Peeking False-Positive Rate](figures/05_peeking_false_positive_rate.png)
![Synthetic Control Fit](figures/08_synthetic_control.png)

---

## Key Audit & Engineering Fixes

1. **Bonferroni CI alignment (`src/run_all.py`, `dashboard/app.py`):** Replaced unadjusted 95% CIs on the Bonferroni-labeled forest plot with true Bonferroni-adjusted 98.33% CIs (`low_value` now crosses zero, matching `p_bonf = 0.0541`) and sorted segments `low_value -> mid_value -> high_value`.
2. **Full-rank TWFE & Synthetic Control (`src/causal_quasi_exp.py`):** Removed collinear main-effect terms already absorbed by region/day fixed effects (eliminating both `SingularMatrixWarning` messages) and scaled the SLSQP Synthetic Control objective with an analytic gradient (`pre-RMSE = $24.44`, `in_convex_hull = True`).
3. **Streamlit UI & data integrity (`dashboard/app.py`):** Escaped `$` delimiters on Page 1, replaced rounded `0.0000` p-values with scientific notation, corrected `17,043 / 16,957` arm labels, added automated SRM checks on Pages 1 & 7, added raw latency means and rollout recommendation on Page 3, fixed the Arrow serialization warning on Page 7, and updated `use_container_width` to `width="stretch"`.
4. **Verified reporting (`RESULTS_AT_A_GLANCE.md`):** Replaced stale subgroup figures from the original repo with exact verified values from `results/subgroup_analysis.csv`.

---

## Unit of Analysis & Datasets

* **Simulated Customer-Day Panel (`N = 34,000`):** Zero-inflated lognormal revenue generated in `src/simulate.py` and aggregated via DuckDB SQL (`src/sql_layer.py`) to **one row per eligible customer** (cumulative 14-day spend, including `$0` non-purchasers) so repeat orders do not violate independence. Pre-period covariate `X` (prior 30 days) and tercile segments (`low_value`, `mid_value`, `high_value`) are fixed before treatment assignment.
* **Real Dataset — Kevin Hillstrom MineThatData (`N = 64,000`):** Three-arm email campaign (`Womens E-Mail`: `21,387`, `Mens E-Mail`: `21,307`, `No E-Mail`: `21,306`) located in `data/`. `src/run_hillstrom_experiment.py` evaluates `Mens E-Mail` vs. `No E-Mail` (`42,613` customers) to validate robustness under real zero-inflated spend.

---

## Key Files

| Component | File | Purpose |
|---|---|---|
| SRM validation *(added)* | `src/srm_check.py` | Chi-square randomization balance checks (main + Hillstrom) |
| Data simulation | `src/simulate.py` | Customer-day panel with known injected lift |
| SQL layer | `src/sql_layer.py` | DuckDB aggregation from daily panel to customer level |
| Statistical engine | `src/analysis.py` | Power analysis, Welch's t-test, CUPED, guardrails, Bonferroni subgroups |
| Peeking simulation | `src/peeking_simulation.py` | 2,000-trial A/A Monte Carlo daily peeking inflation check |
| Dirty-data pipeline | `src/real_data_pipeline.py` | Outlier capping (Winsorization) & robust CUPED recovery |
| Hillstrom validation | `src/run_hillstrom_experiment.py` | Real 64,000-row email RCT analysis |
| Generic CLI analyzer | `src/generic_ab_analyzer.py` | Configurable analyzer for custom A/B CSVs |
| Quasi-experimental *(fixed)* | `src/causal_quasi_exp.py` | Full-rank TWFE DiD & scaled Synthetic Control with diagnostics |
| Pipeline runner *(updated)* | `src/run_all.py` | Runs core + extension modules, writes `figures/` and `results/` |
| Interactive walkthrough | `notebooks/workbench_walkthrough.ipynb` | Step-by-step core notebook |
| Local viewer *(fixed)* | `dashboard/app.py` | 7-page Streamlit app reading generated outputs |
| Power BI templates | `powerbi/DAX_Measures.dax`, `powerbi/PowerBI_Setup_Guide.md` | Star-schema CSV exports in `results/` + DAX formulas (`.pbix` not yet built) |
| Automated tests | `tests/test_workbench.py` | 10 `pytest` checks covering stats, schema integrity, and extensions |
| Executive summary | `RESULTS_AT_A_GLANCE.md` | Full verified tables and change log |

---

## How to Run (Windows CMD)

```cmd
REM 1. Create and activate virtual environment
python -m venv venv
venv\Scripts\activate.bat

REM 2. Install dependencies
pip install -r requirements.txt

REM 3. Run full pipeline (regenerates figures/ and results/)
cd src && python run_all.py && cd ..

REM 4. Run SRM randomization checks
python src\srm_check.py

REM 5. Run the 10 automated tests (10 passed, 0 warnings)
python -m pytest tests\test_workbench.py -v

REM 6. Launch Streamlit viewer
streamlit run dashboard\app.py
```

---

## Tech Stack

`Python`, `pandas`, `NumPy`, `DuckDB` (SQL), `SciPy`, `Statsmodels`, `Matplotlib` / `Seaborn`, `Streamlit`, `pytest`, and Power BI star-schema CSV / DAX exports. No cloud services, paid APIs, or frontend build steps required.

## Limitations

* The core pipeline (`N = 34,000`) uses simulated data rather than live production traffic, so real-world challenges such as novelty decay, household/network interference (SUTVA), and bot filtering are discussed conceptually in `docs/PRODUCTION_FAILURE_MODES.md` rather than simulated.
* The Hillstrom dataset validates the workflow on real historical data, though weak pre/post spend correlation limits CUPED gains (`0.05%`).
* Bonferroni correction is conservative and best suited for a small, pre-registered set of subgroup comparisons.