"""Turn predictions into a targeting decision, and price it.

A CLV model that stops at Spearman has not made a decision. This module asks
the question a budget owner actually asks: *we can afford to contact k
customers — which ones, and what is it worth?*

## What is measured vs. what is assumed

MEASURED: the realised holdout revenue sitting inside the contacted set. That
is a fact in the data, and it is what separates one ranking policy from
another.

ASSUMED: gross margin, cost per contact, and campaign uplift. These are
scenario parameters applied uniformly, not estimates from this dataset.

## The causal limitation, stated plainly

This is NOT uplift modelling and must not be read as such. Uplift is the
*incremental* revenue caused by contacting someone, which is only identifiable
with a randomised treatment arm. Online Retail II has no treatment variable —
every customer in it was subject to whatever marketing the business actually
did — so no method applied to this data can recover it. (`scikit-uplift` is
installed in the environment; it cannot be used here for exactly this reason.)

The practical consequence is a real bias: ranking by predicted value targets
customers who would have returned anyway, where a campaign has the least room
to act. `value_at_risk_score` offers the opposite policy for comparison, and
the honest result is that it captures LESS realised revenue — which is the
genuine tension in retention marketing, not a defect in the code.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Scenario defaults: a physical catalogue/offer mailing. Gift retail runs a
# gross margin near 40%; print + postage lands around GBP 3; and published
# retention-campaign uplifts are typically low single digits, not the 5-10%
# that makes any campaign look good on a slide.
#
# These numbers matter more than they look. At GBP 1.50 cost and 5% uplift the
# expected gain exceeds the cost for ~all 4,299 customers, "contact everyone"
# is optimal, and the targeting decision evaporates. Parameters where the
# marginal customer is genuinely marginal are what make the model worth
# having — see `sensitivity` for how hard that conclusion is leaned on.
GROSS_MARGIN = 0.40
CONTACT_COST = 3.00
UPLIFT = 0.02


def campaign_profit(y_actual, score, k: int, margin: float = GROSS_MARGIN,
                    uplift: float = UPLIFT, cost: float = CONTACT_COST) -> float:
    """Profit from contacting the top-k customers by `score`.

    revenue_in_contacted_set x margin x uplift  -  k x cost_per_contact

    The first term uses ACTUAL holdout revenue, so a policy is rewarded only
    for putting genuinely valuable customers in the contacted set.
    """
    y_actual = np.asarray(y_actual, float)
    if k <= 0:
        return 0.0
    idx = np.argsort(-np.asarray(score, float))[:k]
    return float(y_actual[idx].sum() * margin * uplift - k * cost)


def profit_curve(y_actual, score, margin: float = GROSS_MARGIN, uplift: float = UPLIFT,
                 cost: float = CONTACT_COST, step: int = 25) -> pd.DataFrame:
    n = len(y_actual)
    ks = list(range(step, n + 1, step))
    return pd.DataFrame({
        "k": ks,
        "contact_pct": [k / n * 100 for k in ks],
        "profit": [campaign_profit(y_actual, score, k, margin, uplift, cost) for k in ks],
    })


def optimal_policy(y_actual, score, **kw) -> dict:
    """Best contact depth for one ranking, and the profit there."""
    curve = profit_curve(y_actual, score, **kw)
    best = curve.loc[curve.profit.idxmax()]
    return {
        "optimal_k": int(best.k),
        "contact_pct": float(best.contact_pct),
        "profit": float(best.profit),
        "profit_contact_all": float(curve.profit.iloc[-1]),
    }


def compare_policies(y_actual, preds: dict, **kw) -> pd.DataFrame:
    """Rank competing policies by the profit they actually realise.

    `random` is included as the do-nothing-clever floor: any model that cannot
    beat it is not earning its maintenance cost.
    """
    rng = np.random.default_rng(0)
    preds = {**preds, "random targeting": rng.permutation(len(y_actual)).astype(float)}
    rows = []
    for name, s in preds.items():
        r = optimal_policy(y_actual, s, **kw)
        r["policy"] = name
        rows.append(r)
    out = pd.DataFrame(rows).set_index("policy").sort_values("profit", ascending=False)
    out["uplift_vs_random"] = out.profit - out.loc["random targeting", "profit"]
    return out.round(0)


def breakeven_value(margin: float = GROSS_MARGIN, uplift: float = UPLIFT,
                    cost: float = CONTACT_COST) -> float:
    """Predicted revenue at which contacting a customer washes its face."""
    return cost / (margin * uplift)


def threshold_policy(y_actual, pred_value, margin: float = GROSS_MARGIN,
                     uplift: float = UPLIFT, cost: float = CONTACT_COST) -> dict:
    """Contact customer i iff  pred_value_i x margin x uplift > cost.

    This is the economically correct rule, and it is the point where model
    CALIBRATION starts to matter rather than ranking alone. Top-k targeting
    only ever consumes the ORDER of predictions, so a model that over-forecasts
    by 40% is unpunished. A threshold rule consumes the LEVEL: over-forecast
    and you mail people who will never pay for the stamp.

    Reported against `oracle_profit` — the best any depth could have done with
    the same ranking — so the gap isolates the cost of miscalibration from the
    cost of poor ranking.
    """
    y_actual = np.asarray(y_actual, float)
    pred_value = np.asarray(pred_value, float)
    contact = pred_value * margin * uplift > cost
    k = int(contact.sum())
    profit = float(y_actual[contact].sum() * margin * uplift - k * cost)

    oracle = optimal_policy(y_actual, pred_value, margin=margin, uplift=uplift, cost=cost)
    return {
        "threshold_value": breakeven_value(margin, uplift, cost),
        "n_contacted": k,
        "contact_pct": k / len(y_actual) * 100,
        "profit": profit,
        "oracle_profit": oracle["profit"],
        "oracle_contact_pct": oracle["contact_pct"],
        "calibration_cost": oracle["profit"] - profit,
    }


def compare_threshold_policies(y_actual, preds: dict, **kw) -> pd.DataFrame:
    rows = []
    for name, p in preds.items():
        r = threshold_policy(y_actual, p, **kw)
        r["policy"] = name
        rows.append(r)
    return pd.DataFrame(rows).set_index("policy").sort_values("profit", ascending=False).round(1)


def value_at_risk_score(pred_value, p_churn) -> np.ndarray:
    """Alternative policy: predicted value weighted by churn probability.

    A retention budget arguably belongs where value is BOTH high and likely to
    be lost. This scores that intent. It is offered for comparison, not as a
    recommendation — see the module docstring on why its realised revenue is
    expected to be lower.
    """
    return np.asarray(pred_value, float) * np.asarray(p_churn, float)


def sensitivity(y_actual, score, margins=(0.25, 0.40, 0.55),
                uplifts=(0.02, 0.05, 0.10), cost: float = CONTACT_COST) -> pd.DataFrame:
    """Does the decision survive the assumptions being wrong?

    If the optimal contact depth swings wildly across plausible margin/uplift
    values, the model is not the binding constraint — the unmeasured
    parameters are, and the honest recommendation is to run an experiment
    before spending anything.
    """
    rows = []
    for m in margins:
        for u in uplifts:
            r = optimal_policy(y_actual, score, margin=m, uplift=u, cost=cost)
            rows.append({"margin": m, "uplift": u, "optimal_contact_pct": r["contact_pct"],
                         "profit": r["profit"]})
    out = pd.DataFrame(rows)
    # Round per column: a blanket round(1) would flatten uplift (0.02, 0.05)
    # to 0.0 and make the table unreadable.
    return out.astype({"margin": float, "uplift": float}).round(
        {"margin": 2, "uplift": 3, "optimal_contact_pct": 1, "profit": 0}
    )


def breakeven_uplift(y_actual, score, k: int, margin: float = GROSS_MARGIN,
                     cost: float = CONTACT_COST) -> float:
    """Minimum uplift for a k-customer campaign to wash its face.

    Often the most useful number in the whole analysis: it is a testable
    hypothesis a marketing team can accept or reject from experience, with no
    model required.
    """
    y_actual = np.asarray(y_actual, float)
    idx = np.argsort(-np.asarray(score, float))[:k]
    revenue = y_actual[idx].sum()
    return float(k * cost / (revenue * margin)) if revenue > 0 else np.inf
