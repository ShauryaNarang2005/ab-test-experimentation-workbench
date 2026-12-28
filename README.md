# A/B Test Analysis Workbench

A reproducible workbench for analyzing e-commerce A/B tests correctly:
power analysis, CUPED variance reduction, guardrail testing, pre-registered
subgroup analysis, and a Monte Carlo demonstration of false-positive
inflation from repeated peeking.

**One-line summary:** Built a reproducible A/B-test analysis workbench using
simulated e-commerce experiments with known ground truth; implemented power
analysis, CUPED variance reduction, guardrail testing, pre-registered
subgroup analysis, and a Monte Carlo demonstration of false-positive
inflation from repeated peeking.

## Why this project exists

Most A/B testing analyses stop at "run a t-test, get a p-value." In
practice, that leaves several real problems unaddressed:

1. Tests take longer than necessary to reach significance → **variance reduction (CUPED)**
2. Checking results daily and stopping as soon as they look significant silently inflates the false-positive rate → **peeking simulation**
3. A metric can "win" while a secondary metric quietly regresses → **guardrail testing**
4. An average effect can hide the fact that only some customer segments respond → **pre-registered subgroup analysis**
5. Nobody checks upfront whether the test was even sized to detect the effect being tested for → **power analysis**

This project builds and validates each of these pieces against **simulated
data with a known, injected ground-truth effect**, so every method's output
can be checked against the truth rather than just trusted at face value.

## Unit of analysis (read this before anything else)

This project does **not** use raw Olist order-level data. Olist (and most
public e-commerce datasets) contains completed orders only — there's no
visitor exposure, no randomization, and no record of customers who didn't
purchase. A true conversion funnel can't be reconstructed from it.

Instead, the data is **explicitly simulated**: a customer-day revenue panel
calibrated to look like realistic e-commerce behavior (zero-inflated,
right-skewed purchase amounts, a persistent per-customer purchase
propensity). This is stated clearly here, in the code (`src/simulate.py`),
and in the dashboard — nothing in this project claims to be real production
data.

**Primary outcome (Y):** cumulative revenue per eligible customer over a
14-day experiment window. This is customer-level, not order-level — a
customer who orders three times isn't accidentally treated as three
independent samples, which would violate the assumptions behind a standard
two-sample test.

**Pre-period covariate (X):** each customer's average daily revenue over the
30 days *before* the experiment starts (and before random assignment), used
only as the CUPED covariate. Because it's measured before treatment is
applied, it cannot itself be affected by treatment.

**Segments:** customers are split into pre-period average-daily-revenue
terciles (`low_value` / `mid_value` / `high_value`), computed from pre-period
data only — so segment membership is fixed before any outcome is observed
(a pre-registration requirement for the subgroup analysis to be valid).

## Executive Artifacts & Quick Links

- **[Executive Results Summary](RESULTS_AT_A_GLANCE.md)**: one-page summary of the headline figures and metrics.
- **[Interactive Walkthrough Notebook](notebooks/workbench_walkthrough.ipynb)**: executable Jupyter notebook demonstrating data simulation, SQL aggregations, CUPED, and Monte Carlo peeking.
- **[Quasi-Experimental Causal Inference Module](src/causal_quasi_exp.py)**: Difference-in-Differences (DiD) and Synthetic Control estimators for non-randomized regional rollouts.
- **[Generic Configurable A/B Analyzer (CLI & Module)](src/generic_ab_analyzer.py)**: analyzes any custom A/B dataset CSV without hardcoded columns.
- **[Dirty Data Preprocessing Module](src/real_data_pipeline.py)**: heavy-tailed outlier handling via quantile Winsorization and missing-data imputation.
- **[Production Failure Modes & Engineering Guide](docs/PRODUCTION_FAILURE_MODES.md)**: write-up on SUTVA/network interference, mSPRT sequential testing, Bayesian A/B testing, and novelty decay.

## What's in this project

| Component | File | What it validates against ground truth |
|---|---|---|
| Data simulation | `src/simulate.py` | Injected treatment effect is known exactly |
| SQL aggregation layer | `src/sql_layer.py` | DuckDB query builds the customer-level table from the daily panel |
| Power analysis | `src/analysis.py::power_analysis` | Standard `statsmodels` two-sample power formula |
| Naive & CUPED t-tests | `src/analysis.py::welch_ttest`, `cuped_adjust` | CUPED's point estimate ≈ naive estimate; only the variance shrinks |
| Guardrail testing | `src/analysis.py::guardrail_test` | Same testing logic on a secondary (latency) metric |
| Subgroup analysis | `src/analysis.py::subgroup_analysis` | Validated on a second simulation with a *known* segment-specific effect — the method correctly isolates it |
| Peeking simulation | `src/peeking_simulation.py` | Run under a **true null effect**, so any "significant" result is a known false positive |
| Generic A/B Dataset CLI | `src/generic_ab_analyzer.py` | Ingests **ANY** user CSV dataset with dynamic column mapping & CUPED |
| Causal Inference (DiD / Synth) | `src/causal_quasi_exp.py` | Evaluates regional rollouts with Two-Way Fixed Effects & Synthetic Control |
| Dirty Data Preprocessing | `src/real_data_pipeline.py` | Quantile Winsorization capping prevents whale outliers from distorting CUPED |
| Dashboard | `dashboard/app.py` | Streamlit app reading from pipeline outputs |

## Key results (from the last pipeline run — see `results/results_summary.json`)

- **CUPED reduced outcome variance by ~7.8%**, at no extra sample cost —
  this translates to an approximately equivalent reduction in the sample
  size (or test duration) needed to detect the same effect. CUPED preserves
  the treatment-effect estimate *in expectation* under randomization; in
  this specific run the raw and CUPED-adjusted point estimates differ
  slightly ($1.67 vs. $1.60), which is expected finite-sample noise in the
  theta estimate, not a bias in the method.
- The experiment is sized at **17,043 customers per arm**, which **meets**
  the 15,031 per arm required for 80% power at the pre-specified 5%
  relative MDE (this is checked programmatically each run and surfaced as
  a pass/fail banner on the dashboard, rather than stated as a fixed claim).
- **Naive daily peeking inflated the false-positive rate from ~5.3% (95% CI
  [4.4%, 6.4%], matching the planned single-look analysis) to ~21.1% (95%
  CI [19.3%, 22.9%]) — a ~4.2x inflation** — under 2,000 Monte Carlo trials
  with a true treatment effect of exactly zero.
- The guardrail check correctly flagged a simulated latency regression in
  the treatment group (deliberately built into the simulation — see
  Limitations) that the primary revenue metric alone would have missed.
- The subgroup analysis method was validated against a second simulation
  with a known, segment-specific effect (injected only in `high_value`
  customers) and correctly recovered it as significant while correctly
  finding no effect in the other segments.

*(Exact figures will vary slightly by random seed — rerun `src/run_all.py`
to regenerate. The `results/results_summary.json` produced by the last run
is committed for reference.)*

## A note on CUPED's guarantee

CUPED is unbiased *in expectation* under randomization — it does not
guarantee the adjusted point estimate will exactly match the raw one in any
single sample. Because theta (the regression coefficient on the pre-period
covariate) is itself estimated from finite data, the adjusted estimate can
shift slightly from the raw one, purely from sampling noise. What CUPED
reliably delivers is lower variance around whatever the estimate is — a
tighter confidence interval, not an identical point estimate every run. The
dashboard and code comments reflect this precisely rather than overclaiming
"the estimate stays the same."

## Architecture & Separation of Concerns

```text
                        run_all.py (Python Pipeline)
                                     │
              ┌──────────────────────┴──────────────────────┐
              │                                             │
              ▼                                             ▼
     Statistical Engine                             Data Export Layer
(Welch / CUPED / Wilson / MC)                           (CSV Tables)
              │                                             │
    ┌─────────┼──────────┐                          ┌───────┴────────┐
    │         │          │                          │                │
 Welch      CUPED    Monte Carlo                  Facts          Dimensions
    │         │          │                          │                │
    └─────────┴──────────┘                          └───────┬────────┘
                                                            │
                                                            ▼
                                                     Power BI Model
                                                            │
        ┌───────────────┬───────────────────┬───────────────┴────────────────┐
        ▼               ▼                   ▼                                ▼
    Executive       CUPED/Stats        Guardrails                       Subgroups
        │               │                   │                                │
        └───────────────┴───────────────────┴────────────────────────────────┘
                                            │
                                            ▼
                                      Peeking Risk
                                            │
                                            ▼
                                      Methodology
```

**Core Principle:** *Python computes the statistical truth; Power BI makes that truth explorable.*

### Dual Presentation Layer
- **Power BI (Primary Business Intelligence Interface)**: A 6-page interactive report powered by a star schema data model (`dim_experiment`, `dim_arm`, `dim_segment`, `dim_date`, `fact_experiment`, `fact_guardrails`, `fact_subgroups`, `fact_peeking_daily_summary`). Uses pre-crafted DAX measures (`powerbi/DAX_Measures.dax`) and follows the step-by-step [Power BI Setup Guide](powerbi/PowerBI_Setup_Guide.md).
- **Streamlit (Developer / Research Viewer)**: Interactive Python viewer (`dashboard/app.py`) for rapid local inspection of pipeline results.

## Testing

`tests/test_workbench.py` contains six checks, run with:

```bash
cd src && python3 -m pytest ../tests/test_workbench.py -v
```

- **Randomization balance** — 50/50 assignment lands close to 50/50 at scale.
- **CUPED variance reduction** — guards against regression where pre/post revenue are uncorrelated.
- **Known treatment-effect recovery** — confirms confidence interval contains true injected effect.
- **Null-effect peeking inflation** — confirms naive daily peeking inflates false-positive rate vs single look.
- **Guardrail direction** — confirms latency guardrail is generated as worse in treatment.
- **Relational schema & export integrity** — validates primary key uniqueness, foreign key integrity, non-null constraints, and file completeness across all Power BI CSV exports.

## How to run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full analysis pipeline (simulates data, runs analyses,
#    writes figures, JSON summaries, and Power BI relational CSVs)
cd src
python3 run_all.py

# 3. (Optional) run the additional real-data / causal-inference modules
python3 run_hillstrom_experiment.py
python3 causal_quasi_exp.py
python3 real_data_pipeline.py

# 4. Run the test suite
cd ..
python3 -m pytest tests/test_workbench.py -v

# 5. View results via Power BI or the optional Streamlit viewer
# - Power BI: follow instructions in powerbi/PowerBI_Setup_Guide.md
# - Streamlit: run `streamlit run dashboard/app.py` from project root
```

## Project structure

```
ab_workbench/
├── README.md
├── RESULTS_AT_A_GLANCE.md      # one-page summary of headline numbers
├── LICENSE
├── requirements.txt
├── .gitignore
├── data/
│   └── Kevin_Hillstrom_...csv  # real public dataset (MineThatData email test)
├── src/
│   ├── simulate.py               # customer-day panel simulation
│   ├── sql_layer.py               # DuckDB aggregation: daily panel -> customer table
│   ├── analysis.py                # power analysis, CUPED, guardrails, subgroup tests
│   ├── peeking_simulation.py      # Monte Carlo false-positive-rate demonstration
│   ├── causal_quasi_exp.py        # Difference-in-Differences & Synthetic Control
│   ├── generic_ab_analyzer.py     # generic CLI analyzer for any A/B dataset CSV
│   ├── real_data_pipeline.py      # dirty-data preprocessing & robust CUPED
│   ├── run_hillstrom_experiment.py# analysis of the real Hillstrom dataset in data/
│   └── run_all.py                 # orchestrates the core pipeline, writes figures/results/CSVs
├── tests/
│   └── test_workbench.py       # pytest suite: statistical & relational schema tests
├── notebooks/
│   └── workbench_walkthrough.ipynb
├── docs/
│   └── PRODUCTION_FAILURE_MODES.md  # SUTVA, mSPRT, alpha-spending -- what a production version would add
├── powerbi/
│   ├── DAX_Measures.dax        # DAX measure definitions for Power BI
│   └── PowerBI_Setup_Guide.md  # step-by-step Power BI model & report setup guide
├── figures/                    # generated PNGs (populated by run_all.py)
├── results/                    # relational CSV facts, dimensions & JSON outputs
└── dashboard/
    └── app.py                  # optional local Streamlit viewer
```

## Tech stack

`pandas`, `NumPy`, `SQL` (via `DuckDB`), `statsmodels`, `scipy.stats`,
`matplotlib`/`seaborn`, `Streamlit` (optional local viewer). Deliberately no
`scikit-learn` — see above.

## Limitations (stated honestly)

- The core experimentation-workbench pipeline (`run_all.py`) uses simulated
  data, not a real experimentation platform. Real experiments have messier
  randomization, novelty effects, and interference between units (e.g. two
  customers in the same household) that this simulation doesn't capture.
  The Hillstrom email dataset analysis (`run_hillstrom_experiment.py`) is
  real data, but it's an already-completed historical experiment, not a
  live one — it validates the methods against real-world data, it doesn't
  demonstrate running a live test.
- The revenue-generating process (zero-inflated lognormal with a single
  latent propensity parameter) is a simplification of real purchase
  behavior, chosen for interpretability rather than maximum realism.
- The Bonferroni correction used for subgroup analysis is conservative by
  design — appropriate for a small, fixed number of pre-registered
  comparisons, but not the right tool for open-ended segment discovery
  across many candidate splits.

## Data source

`data/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv`
is Kevin Hillstrom's publicly available MineThatData email marketing test
dataset (64,000 customers, three-arm A/B/C test), widely used for
experimentation-methodology teaching and demos. It's included here for
reproducibility; see `src/run_hillstrom_experiment.py` for how it's used.
