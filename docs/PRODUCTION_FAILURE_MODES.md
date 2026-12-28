# Production Failure Modes & Advanced Experimentation Engineering

A technical architecture guide discussing production failure modes, SUTVA violations, valid sequential testing boundaries, Bayesian alternatives, and quasi-experimental fallbacks for real-world experimentation platforms.

---

## 1. Unit of Analysis & SUTVA / Network Interference

### SUTVA (Stable Unit Treatment Value Assumption)
SUTVA requires that:
1. **No Interference**: The treatment assignment of one unit does not affect the outcome of any other unit.
2. **Single Version of Treatment**: There are no hidden variations in the treatment applied across units.

### Real-World Violations in Production
- **Two-Sided Marketplaces (Uber, Airbnb, DoorDash)**: If treatment drivers receive higher dispatch priority or subsidies, control drivers experience reduced trip availability (cannibalization). Treatment and control units compete for the same supply/demand pool.
- **Social Networks & Messaging Platforms**: Treating a user with a new communication feature (e.g. video filters) influences untreated friends who receive those messages.

### Engineering Mitigations
- **Cluster-Randomized Trials (CRTs)**: Randomization is performed at a higher geographic or network cluster grain (e.g. city-level or graph community level) rather than individual user level.
- **Ego-Network Randomization**: Randomize ego networks and measure direct vs spillover effects.
- **Switchback Experiments**: Alternating treatment and control time windows (e.g. 30-minute intervals) for a single market unit.

---

## 2. Valid Sequential Testing (mSPRT & $\alpha$-Spending)

### The Problem with Naive Peeking
As demonstrated in our Monte Carlo simulation (`peeking_simulation.py`), checking $p$-values daily and stopping as soon as $p < 0.05$ inflates the false-positive rate from **$5.3\%$ to $21.1\%$** ($\sim 4.2\times$ inflation) under a true null effect ($H_0$).

```text
False Positive Rate
 ^
 |                               ╭──── 21.1% Naive Peeking Risk
 |                          ╭────╯
 |                     ╭────╯
 |                ╭────╯
 |───────────────┼──────────────────── 5.0% Nominal Alpha
 |
 +----------------------------------> Day of Monitoring
       1   2   3   ...   14
```

### Production Solutions

#### 1. Always-Valid $p$-values via mSPRT (mixture Sequential Probability Ratio Test)
mSPRT constructs a likelihood ratio test comparing $H_0: \theta = 0$ against $H_1: \theta \sim \text{Normal}(0, \tau^2)$:

$$\Lambda_n = \int \prod_{i=1}^n \frac{f(Y_i \mid \theta)}{f(Y_i \mid 0)} dH(\theta)$$

By Ville's inequality for nonnegative supermartingales, $\Lambda_n$ satisfies:

$$P_{H_0} \left( \exists n \ge 1 : \Lambda_n \ge \frac{1}{\alpha} \right) \le \alpha$$

This provides an **always-valid $p$-value** $p_n = \min(1, 1/\Lambda_n)$ that allows continuous monitoring and early stopping at any time while guaranteeing the family-wise type I error rate stays $\le \alpha$.

#### 2. Group Sequential Boundaries ($\alpha$-Spending Functions)
For fixed interim look schedules (e.g. 3 planned looks at Day 4, 8, 14), $\alpha$-spending functions dynamically allocate cumulative false-positive budget:
- **O'Brien-Fleming Boundary**: Highly conservative at early looks ($p < 0.0005$), reserving most $\alpha$ budget for final looks.
- **Pocock Boundary**: Equal $p$-value threshold across all interim looks.

---

## 3. Bayesian A/B Testing Alternatives

When business stakeholders require continuous risk monitoring without rigid fixed-sample hypothesis testing, **Bayesian Decision-Theoretic A/B Testing** replaces $p$-values with expected loss:

### Prior & Posterior Specification
Specify a conjugate prior on baseline spend and lift $\theta \sim \mathcal{N}(\mu_0, \sigma_0^2)$. Upon observing data $D_n$, compute the posterior distribution $P(\theta \mid D_n)$.

### Expected Loss & Stopping Rules
Define the decision loss of declaring arm $B$ as the winner when true effect is $\theta$:

$$\text{Loss}(B) = \max(0, -\theta)$$

Stop the test when the expected loss of shipping treatment falls below a pre-specified threshold $\varepsilon$:

$$\mathbb{E}_{\theta \mid D_n} [\text{Loss}(B)] \le \varepsilon$$

This provides intuitive business metrics: *"We have a 96% probability that Treatment is better than Control, and if we are wrong, our expected loss is less than $0.02 per user."*

---

## 4. Non-Stationarity, Outliers, & Novelty Effects

### Outlier Distortion in CUPED
In skewed e-commerce spend distributions, extreme whale purchases ($> \$10,000$) severely distort the CUPED slope $\theta = \frac{\text{Cov}(Y,X)}{\text{Var}(X)}$, reducing variance reduction performance from $7.6\%$ down to $0.17\%$.
- **Fix**: Apply top 99th percentile quantile Winsorization capping (`real_data_pipeline.py`) prior to computing $\theta$.

### Novelty & Primacy Effects
- **Novelty Effect**: Users temporarily increase engagement due to feature visual novelty, which decays back to baseline over 2–3 weeks.
- **Primacy Effect**: Users temporarily resist UI changes due to disruption of muscle memory.
- **Mitigation**: Exclude the first 3–7 days of experiment data from primary outcome aggregation, or measure retention slope over time.

---

## 5. Quasi-Experimental Fallbacks (DiD & Synthetic Control)

When feature launches occur at a regional level (e.g. launch in New York, control in rest of US), unit-level randomization is impossible.
- **Difference-in-Differences (DiD)**: Controls for unobserved time-invariant region fixed effects and time-varying common shocks (`causal_quasi_exp.py`).
- **Synthetic Control**: Constructs an optimal weighted convex combination of donor regions matching pre-launch trajectory.
