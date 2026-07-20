# Customer Lifetime Value — UCI Online Retail II

Predict the revenue each customer generates over the **next 365 days**, and check
whether the standard CLV toolkit actually beats the trivial thing a business
already does. RFM segmentation is included as a *component* of this project, not
as a standalone deliverable — the reasoning is in [Segmentation](#segmentation-as-a-component).

**Dataset:** UCI Online Retail II — a UK online gift retailer, 1,067,371 line
items, Dec 2009 → Dec 2011. Chosen over Olist specifically because it has a real
repeat-purchase rate: **63% of the cohort buys again in the holdout year**, versus
Olist's ~3%, which makes buy-till-you-die modelling meaningless there.

## Headline result

| Model | MAE | RMSE | Spearman | Top-10% capture | Pred/Actual |
|---|---|---|---|---|---|
| GBM Tweedie (+ segments) | 987 | 5106 | **0.642** | **0.619** | 0.89 |
| GBM Tweedie (no segments) | 989 | 5138 | 0.639 | 0.618 | 0.89 |
| **baseline: past 12m revenue** | 1156 | 4462 | **0.615** | **0.607** | 1.34 |
| baseline: RFM freq × monetary | 1266 | 4409 | 0.603 | 0.602 | 1.41 |
| BG/NBD + Gamma-Gamma | 1248 | 4013 | 0.602 | 0.601 | 1.38 |
| baseline: annualised run-rate | 2728 | 8508 | 0.493 | 0.535 | 2.59 |
| baseline: predict zero | 1523 | 8092 | — | 0.133 | 0.00 |

Perfect-foresight top-decile capture (the ceiling) is **0.692**.

**BG/NBD + Gamma-Gamma does not beat "assume next year looks like last year."**
It ranks customers slightly *worse* (Spearman 0.602 vs 0.615) and captures
marginally less revenue in the top decile (0.601 vs 0.607). The supervised GBM
wins, but by 0.027 Spearman over a one-line baseline — and it needs labels the
probabilistic model never sees.

The honest read: on this dataset, **ranking headroom above "past revenue" is
small**. Past revenue already captures 0.607 of a 0.692 ceiling. Where the models
earn their keep is *calibration of level*, not ranking — see below.

## Where the models actually differ

Ranking is nearly tied; absolute accuracy is not.

- **Past-12m-revenue over-forecasts by 34%** (Pred/Actual 1.34). It has no concept
  of churn, so it bills every lapsed customer at full historical value.
- **BG/NBD over-forecasts by 38%**, and predicts **21,233 transactions against
  13,754 actual (1.54×)**.
- **The GBM lands at 0.89** — the only model roughly calibrated in absolute terms.

If you need a number to put in a budget, that gap matters more than the Spearman
tie. If you only need a ranked contact list, the baseline is genuinely competitive
and the extra machinery is hard to justify.

### Why BG/NBD over-forecasts here

Mean P(alive) is 0.967, against an actual 62.9% return rate. The cause is
structural, not a fitting error:

> **BG/NBD only permits dropout immediately after a purchase.** A customer with
> zero repeat purchases has therefore never had an opportunity to drop out, and
> the model assigns them **P(alive) = 1.0 exactly** — all 1,417 of them, 33% of
> the cohort. See `reports/figures/03_palive_limitation.png`.

Two further caveats worth stating plainly:

- **Gamma-Gamma's independence assumption is violated.** It requires spend to be
  independent of purchase frequency; measured Spearman correlation is **+0.194**,
  well above the ~0.1 rule of thumb. Spend estimates are biased upward for
  frequent buyers.
- **`penalizer_coef` must be 0.** `lifetimes` shrinks *all* parameters toward
  zero, including `b`. Any penalizer > 0 drives `b` below 1, which makes the
  hypergeometric term's `c` parameter (`a + b + x − 1`) negative for `x = 0` and
  silently returns **NaN for every one-time buyer**. This is a real trap — the
  default `penalizer_coef=0.01` used in most tutorials produces NaN for a third
  of this cohort.

## Method

**Temporal split, not a random one.** Calibration is all history up to
**2010-12-09**; the holdout is the following **365 days**. Every feature is
computed strictly inside the calibration window; the target is strictly outside
it. Cohort = the 4,299 customers with ≥1 calibration purchase. One-time buyers are
deliberately kept — dropping them would inflate every metric by removing the
customers who are hardest to predict.

**Cleaning** (797,700 of 1,067,371 rows kept): drop 34,335 exact duplicates,
235,151 rows with no customer ID, admin/fee stock codes, and non-positive prices.
Returns are **kept** and net revenue down (−1,083,170 total) rather than being
dropped, since a customer who returns everything has no lifetime value; they are
flagged so they never count as purchase events.

**Metrics.** The target is zero-inflated and severely right-skewed — the top decile
holds 69% of holdout revenue — so RMSE alone is dominated by a handful of whales.
Reported together: MAE/RMSE (absolute error), Spearman (ranking, which drives
targeting), top-decile capture (the metric a marketing budget cares about), and
Pred/Actual (level calibration).

**One asymmetry to keep in mind.** BG/NBD and Gamma-Gamma are fit on calibration
data only and never see a holdout label. The GBM is supervised, so it is evaluated
out-of-fold on 5-fold CV. The comparison is therefore *generous to the GBM* — in
production it would need a prior period's labels to train on, while the
probabilistic model would not.

## Segmentation as a component

Pure unsupervised segmentation is weak as a standalone project: silhouette scores
tell you clusters are geometrically tidy, not that they mean anything. Here it is
subordinate to the LTV task and judged by an external criterion — **do segments
formed on calibration data separate on holdout outcomes they never saw?**

k-means (k=4) on log-transformed RFM:

| Cluster | n | Recency | Orders | Retention (holdout) | % of future revenue |
|---|---|---|---|---|---|
| C0 | 719 | 8d | 10 | **95.3%** | 66.4% |
| C1 | 1221 | 61d | 4 | 73.6% | 21.5% |
| C2 | 897 | 17d | 2 | 62.9% | 6.9% |
| C3 | 1462 | 175d | 1 | **38.0%** | 5.2% |

The separation is real (ANOVA F=103.1, p≈2e-64; a **57.2 pp** retention spread
between best and worst segment) but **η² on holdout revenue is only 0.067** —
segment membership alone explains under 7% of future-revenue variance.

And the decisive test: **adding cluster labels and RFM scores to the GBM moved
Spearman from 0.639 to 0.642.** Essentially nothing. Segmentation here is a useful
*communication* device — "C0 is 17% of customers and 66% of next year's revenue"
is a sentence an executive can act on — but it is not a source of predictive
signal beyond the raw behavioural features it is derived from. That is the honest
finding, and it is why this is a section rather than a repo.

## Running it

```bash
pip install -r requirements.txt
python run_pipeline.py
```

The raw `.xlsx` (45 MB) auto-downloads on first run to `data/raw/` and is cached
as parquet. Full run takes ~2 minutes.

## Layout

```
src/config.py         paths, split dates, cleaning rules
src/data.py           load + clean, with a per-rule drop log
src/features.py       temporal split, BG/NBD summary table, 34 ML features
src/segmentation.py   RFM scoring, k-means, holdout-based validation
src/models.py         baselines, BG/NBD + Gamma-Gamma, Tweedie GBM
src/evaluate.py       metrics, leaderboard, gains tables
src/viz.py            report figures
run_pipeline.py       end-to-end entrypoint
reports/              leaderboard, per-customer predictions, segment profile
reports/figures/      4 figures
```

`reports/customer_predictions.csv` carries per-customer `clv_btyd`, `clv_gbm`,
`p_alive`, `cluster`, `rfm_segment`, and the realised holdout revenue.

## Two implementation details worth flagging

**Gamma-Gamma's `monetary_value` must be the mean of *repeat* transactions**, not
all transactions. The model conditions on repeat purchases; including the first
order biases the spend estimate. Commonly botched.

**CLV is computed as `E[transactions] × E[order value]` directly**, over a horizon
that exactly matches the 365-day holdout, rather than via
`customer_lifetime_value()`. That function works in months with an implied
discount rate, which would silently misalign the prediction window against the
evaluation window.

## Known limitations

- **Single split.** One calibration/holdout boundary means no confidence interval
  on the leaderboard gaps. The 0.027 Spearman gap between GBM and the baseline is
  within what a different cut-off date could plausibly move.
- **The holdout year contains a seasonal peak** the calibration window covers only
  once; a rolling-origin evaluation would be more robust.
- **No margin data.** "Value" is revenue, not profit. Real CLV needs COGS.
- **22% of raw rows have no customer ID** and are dropped. If those skew toward
  one-time guest buyers, the cohort is biased toward loyal customers.
- **Gamma-Gamma is used despite its independence assumption failing** (ρ=+0.194).
  It is reported rather than silently accepted; a fix would be a spend model with
  frequency as a covariate.

## Source

Chen, D. (2019). *Online Retail II*. UCI Machine Learning Repository.
<https://doi.org/10.24432/C5CG6D>
