# Customer Lifetime Value: UCI Online Retail II

[![CI](https://github.com/abhirammv2000/customer-lifetime-value/actions/workflows/ci.yml/badge.svg)](https://github.com/abhirammv2000/customer-lifetime-value/actions/workflows/ci.yml)

Predict the revenue each customer generates over the **next 365 days**, decide
who to contact with it, and check whether any of it beats the trivial thing a
business already does. RFM segmentation is included as a *component*, not a
standalone deliverable; see [Segmentation](#segmentation-as-a-component).

**Dataset:** UCI Online Retail II, a UK online gift retailer, 1,067,371 line
items, Dec 2009 to Dec 2011. Chosen over Olist because it has a repeat-purchase
rate worth modelling: **63% of the cohort buys again in the holdout year**,
versus Olist's ~3%, which makes buy-till-you-die modelling meaningless there.

---

## The short version

1. **BG/NBD + Gamma-Gamma loses to "assume next year looks like last year."** Not
   marginally, and not by chance: it loses at **7 of 7** rolling origins (sign
   test p=0.016).
2. **The GBM's win over that same baseline is not statistically established.** It
   wins 5 of 7 origins (p=0.45) and *loses* at two. The single-split headline
   below overstates it.
3. **None of it matters much economically.** Under a realistic campaign, the best
   model earns **£9 more** than the naive baseline on a £41.8k campaign.
4. **Where models differ is calibration, not ranking**, and that only shows up
   once you make a decision.

---

## Headline leaderboard (single split)

| Model | MAE | RMSE | Spearman | Top-10% capture | Pred/Actual |
|---|---|---|---|---|---|
| GBM Tweedie (+ segments) | 987 | 5106 | **0.642** | **0.619** | **0.89** |
| GBM Tweedie (no segments) | 989 | 5138 | 0.639 | 0.618 | 0.89 |
| **baseline: past 12m revenue** | 1156 | 4462 | 0.615 | 0.607 | 1.34 |
| baseline: RFM freq × monetary | 1266 | 4409 | 0.603 | 0.602 | 1.41 |
| BG/NBD + Gamma-Gamma | 1248 | 4013 | 0.602 | 0.601 | 1.38 |
| baseline: annualised run-rate | 2728 | 8508 | 0.493 | 0.535 | 2.59 |
| baseline: predict zero | 1523 | 8092 | n/a | 0.133 | 0.00 |

Perfect-foresight top-decile capture (the ceiling) is **0.692**. Past revenue
alone already reaches 0.607 of it, so the available headroom is small.

## Rolling-origin validation: where the headline gets corrected

One split cannot distinguish a 0.027 Spearman edge from noise, so the whole
comparison is re-run at 7 origin dates (`python run_validation.py`). Because
origins differ in difficulty, models are compared **paired within each origin**.

**365-day horizon:**

| Challenger vs `past 12m revenue` | mean Δ Spearman | range | wins | sign-test p |
|---|---|---|---|---|
| GBM Tweedie | +0.0094 | −0.0031 … +0.0259 | 5/7 | 0.45 |
| BG/NBD + Gamma-Gamma | −0.0181 | −0.0274 … −0.0130 | **0/7** | **0.016** |

Two things follow, and they point in opposite directions:

- **BG/NBD's deficit is consistent.** It never once beat the naive baseline. That
  is a much firmer claim than the single split supported.
- **The GBM's edge is not.** Its single-split advantage of +0.027 sits at the
  very top of the rolling range (max +0.0259), so the headline split happens to
  be the *most favourable origin the GBM gets*. The GBM is probably a little
  better, but the data cannot presently prove it.

At a **180-day horizon** BG/NBD recovers (mean +0.0105, 3/7 wins). Its
over-forecasting bias compounds with horizon length, consistent with the
immortality artifact described below.

> **Read these numbers with this caveat:** with a 365-day horizon and
> origins 32 days apart, adjacent holdout windows share **333 of 365 days**. The
> origins are nowhere near independent, so the effective sample size is far below
> 7 and the sign-test p-values are optimistic. This is a stability check, not a
> confidence interval. Two years of data cannot support a better one.

## Why BG/NBD over-forecasts

Mean P(alive) is 0.967 against an actual 62.9% return rate, and it predicts
**21,233 transactions against 13,754 actual (1.54×)**. The cause is structural:

> **BG/NBD only permits dropout immediately after a purchase.** A customer with
> zero repeat purchases has never had an opportunity to drop out, so the model
> assigns them **P(alive) = 1.0 exactly**, all 1,417 of them, 33% of the cohort.
> (`reports/figures/03_palive_limitation.png`)

Two further caveats:

- **Gamma-Gamma's independence assumption is violated.** It requires spend to be
  independent of purchase frequency; measured Spearman correlation is **+0.194**,
  well above the ~0.1 rule of thumb. Spend is biased upward for frequent buyers.
- **`penalizer_coef` must be 0.** `lifetimes` shrinks *all* parameters toward
  zero, including `b`. Any penalizer > 0 drives `b` below 1, making the
  hypergeometric term's `c` parameter (`a + b + x − 1`) negative for `x = 0` and
  **silently returning NaN for every one-time buyer**. The `penalizer_coef=0.01`
  used in most tutorials NaNs a third of this cohort. There is a regression test
  pinning this.

## The decision: who do we contact?

A Spearman score is not a decision. Scenario: 40% gross margin, £3.00 per
contact, 2% assumed uplift, so **break-even at £375 of predicted value**.

**Threshold rule:** contact iff `predicted × margin × uplift > cost`. This
consumes the *level* of predictions, so miscalibration is punished:

| Policy | Contacted | Profit | Oracle profit | Cost of miscalibration |
|---|---|---|---|---|
| GBM Tweedie | **57.3%** | £41,679 | £41,820 | £141 |
| past 12m revenue | 68.5% | £41,563 | £41,811 | £249 |
| BG/NBD + Gamma-Gamma | **82.5%** | £40,985 | £41,257 | £273 |

BG/NBD's 1.38× over-forecast makes it mail **82.5% of the cohort** when the
profit-optimal depth is 56%. That is the over-forecasting bias converted into
wasted postage, and it is the only place in this project where the models
differ in a way anyone would notice.

**Top-k rule** (ranking only) shows how little separates them otherwise: GBM
£41,820 vs past-revenue £41,811. **A £9 difference on a £41.8k campaign.**
Targeting at all is worth ~£2.3k over contacting everyone; choosing the
sophisticated model over the naive one is worth almost nothing.

A `value-at-risk` policy (predicted value × P(churn), AUC 0.786) is included
and **earns less** (£40,723) on purpose. It concentrates budget on likely
churners, which is where a retention campaign *should* act, but the evaluation
rewards realised revenue, and churners by definition generate little. Resolving
that tension needs uplift, not value.

### The causal limitation, stated plainly

This is **not uplift modelling**. Uplift is the *incremental* revenue caused by
contacting someone, identifiable only with a randomised treatment arm. Online
Retail II has no treatment variable, so no method applied to it can recover
uplift. Margin, cost, and uplift are **assumed scenario parameters**; only the
realised revenue inside the contacted set is measured. `sensitivity()` sweeps
them, and the optimal contact depth ranges from **40% to 98%** across plausible
values. The unmeasured parameters move the decision far more than the model
choice does. Run an experiment before spending.

## Method

**Temporal split, not random.** Calibration is all history to **2010-12-09**;
holdout is the following **365 days**. Features come strictly from inside the
calibration window, the target strictly from outside. Cohort = the 4,299
customers with ≥1 calibration purchase. One-time buyers are deliberately kept:
dropping them inflates every metric by removing the hardest customers.

**Cleaning** (797,700 of 1,067,371 rows kept): 34,335 exact duplicates, 235,151
rows with no customer ID, admin/fee stock codes, and non-positive prices are
dropped. Returns are **kept** and net revenue down (−£1,083,170) rather than
dropped, since a customer who returns everything has no lifetime value; they are
flagged so they never count as purchase events.

**Metrics.** The target is zero-inflated and severely right-skewed (the top
decile holds 69% of holdout revenue), so RMSE alone is dominated by whales.
Reported together: MAE/RMSE, Spearman (ranking), top-decile capture (what a
budget cares about), Pred/Actual (level calibration).

**One asymmetry.** BG/NBD and Gamma-Gamma never see a holdout label. The GBM is
supervised and evaluated out-of-fold. The comparison is **generous to the GBM**:
in production it needs a prior period's labels; the probabilistic model does not.

## Segmentation as a component

Pure unsupervised segmentation is weak standalone: silhouette says clusters are
tidy, not that they mean anything. Here it is judged by an external criterion:
**do segments built on calibration data separate on holdout outcomes they never
saw?**

| Cluster | n | Recency | Orders | Retention (holdout) | % of future revenue |
|---|---|---|---|---|---|
| C0 | 719 | 8d | 10 | **95.3%** | 66.4% |
| C1 | 1221 | 61d | 4 | 73.6% | 21.5% |
| C2 | 897 | 17d | 2 | 62.9% | 6.9% |
| C3 | 1462 | 175d | 1 | **38.0%** | 5.2% |

The separation holds up (ANOVA F=103.1, p≈2e-64; **57.2 pp** retention spread),
but **η² on holdout revenue is only 0.067**: segment alone explains under 7% of
future-revenue variance. The test that settles it: **adding cluster labels and RFM
scores to the GBM moved Spearman from 0.639 to 0.642.** That is almost nothing.

Segmentation here is a *communication* device. "C0 is 17% of customers and 66%
of next year's revenue" is a sentence an executive can act on, not a source of
predictive signal beyond the features it is derived from. So it gets a section, not
a repo.

## Running it

```bash
pip install -r requirements.txt

python run_pipeline.py      # research: clean -> segment -> model -> evaluate -> decide
python run_validation.py    # rolling-origin stability check (~4 min)
python train.py             # fit and persist a scoring artifact
python score.py --as-of 2011-12-09   # score a cohort, no labels needed
pytest                      # 41 tests; -m "not slow" skips the dataset-backed ones
```

The raw `.xlsx` (45 MB) auto-downloads on first run and is cached as parquet.

## Layout

```
src/config.py         paths, split dates, cleaning rules
src/data.py           load + clean, with a per-rule drop log
src/features.py       temporal split, BG/NBD summary table, 34 ML features
src/segmentation.py   RFM scoring, k-means, holdout-based validation
src/models.py         baselines, BG/NBD + Gamma-Gamma, Tweedie GBM, churn model
src/evaluate.py       metrics, leaderboard, gains tables
src/validation.py     rolling-origin, paired per-origin comparison
src/economics.py      campaign profit, threshold rule, sensitivity
src/viz.py            report figures
run_pipeline.py       research entrypoint (needs labels; looks backwards)
run_validation.py     rolling-origin entrypoint
train.py / score.py   production entrypoints (score needs no labels)
tests/                41 tests, leakage-focused
```

`train.py` / `score.py` are deliberately split from `run_pipeline.py`: the
research path can only look backwards because it needs labels, while the scoring
path must work on customers whose future has not happened. `score.py` enforces
the persisted feature schema and fails loudly on mismatch, which is the classic
silent train/serve skew bug.

## Two implementation details

**Gamma-Gamma's `monetary_value` must be the mean of *repeat* transactions**, not
all transactions. The model conditions on repeat purchases; including the first
order biases the spend estimate. It is easy to get wrong, and there is a test for it.

**CLV is computed as `E[transactions] × E[order value]` directly**, over a
horizon matching the holdout exactly, rather than via `customer_lifetime_value()`,
which works in months with an implied discount rate and would silently misalign
the prediction window against the evaluation window.

## What I chose not to build

No Docker, Airflow, MLflow, feature store, or serving API. This is a batch model
scoring ~4,300 customers against a monthly campaign cycle; a scheduled job writing
a CSV *is* the correct architecture, and more infrastructure
would add nothing. The real production gaps are a scoring-time data-quality contract
and drift monitoring on the feature distributions, both absent here, and both
worth more than a container would be.

## Known limitations

- **Rolling origins overlap heavily** (333/365 days at the headline horizon), so
  the stability check is weaker than the 7-origin count suggests. Two years of
  data cannot do better.
- **No margin data.** "Value" is revenue, not profit. Real CLV needs COGS.
- **No experiment, so no uplift.** The campaign analysis prices a decision under
  assumed parameters; it does not estimate causal effect.
- **22% of raw rows have no customer ID** and are dropped. If those skew toward
  one-time guest buyers, the cohort is biased toward loyal customers.
- **Gamma-Gamma is used despite its independence assumption failing** (ρ=+0.194),
  reported rather than silently accepted. A fix would model spend with frequency
  as a covariate.
- **The holdout year contains a seasonal peak** the calibration window covers only
  once.

## Source

Chen, D. (2019). *Online Retail II*. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5CG6D>
