"""RFM segmentation as a component of the LTV project.

Unsupervised segmentation is hard to validate on its own terms: silhouette
scores tell you the clusters are geometrically tidy, not that they mean
anything. Here segmentation is deliberately subordinate to the LTV task, and
is judged by an external criterion instead:

  1. Do segments formed on CALIBRATION data separate on HOLDOUT outcomes they
     never saw (future revenue, retention rate)?
  2. Does segment membership add predictive signal to the LTV model?

(1) is the test that matters. A clustering that scores well on silhouette but whose
segments all show the same future retention rate is decoration.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from . import config as C

RFM_COLS = ["recency_days", "frequency_total", "monetary_total"]


def rfm_table(summary: pd.DataFrame, calib_end: pd.Timestamp) -> pd.DataFrame:
    """Standard marketing RFM (total orders/spend), distinct from the BG/NBD table."""
    return pd.DataFrame(
        {
            "recency_days": (calib_end - summary.last_purchase).dt.days.astype(float),
            "frequency_total": summary.n_orders_cal,
            "monetary_total": summary.revenue_cal.clip(lower=0),
        },
        index=summary.index,
    )


def rfm_scores(rfm: pd.DataFrame) -> pd.DataFrame:
    """Quintile 1-5 scores and the conventional named segments.

    Recency is reversed: more recent = higher score.
    """
    out = rfm.copy()
    out["R"] = pd.qcut(rfm.recency_days.rank(method="first", ascending=False), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["F"] = pd.qcut(rfm.frequency_total.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["M"] = pd.qcut(rfm.monetary_total.rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
    out["rfm_score"] = out.R + out.F + out.M
    out["rfm_segment"] = [_name_segment(r, f) for r, f in zip(out.R, out.F)]
    return out


def _name_segment(r: int, f: int) -> str:
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal"
    if r >= 4 and f <= 2:
        return "New / Promising"
    if r == 3 and f <= 2:
        return "Needs Attention"
    if r <= 2 and f >= 4:
        return "At Risk (high value)"
    if r <= 2 and f >= 2:
        return "Hibernating"
    return "Lost"


def _prepare(rfm: pd.DataFrame) -> np.ndarray:
    """Log-transform then standardise.

    RFM columns are heavily right-skewed; without log1p, k-means chases a
    handful of whales and produces one giant cluster plus several singletons.
    """
    X = np.log1p(rfm[RFM_COLS].clip(lower=0))
    return StandardScaler().fit_transform(X)


def choose_k(rfm: pd.DataFrame, k_range=range(2, 9)) -> pd.DataFrame:
    X = _prepare(rfm)
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=C.RANDOM_STATE).fit(X)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X, km.labels_, sample_size=4000, random_state=C.RANDOM_STATE),
        })
    return pd.DataFrame(rows).set_index("k").round(4)


def fit_kmeans(rfm: pd.DataFrame, k: int) -> pd.Series:
    X = _prepare(rfm)
    km = KMeans(n_clusters=k, n_init=20, random_state=C.RANDOM_STATE).fit(X)
    labels = pd.Series(km.labels_, index=rfm.index, name="cluster")
    # Relabel clusters by mean monetary value so cluster 0 is always the most
    # valuable. Otherwise labels shuffle between runs and profiles are unreadable.
    order = rfm.groupby(labels).monetary_total.mean().sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order)}
    return labels.map(remap)


def profile(rfm: pd.DataFrame, labels: pd.Series, target: pd.DataFrame) -> pd.DataFrame:
    """Segment profile joining calibration behaviour to holdout outcomes.

    The right-hand columns are the validation: they were never available to
    the clustering.
    """
    d = rfm.join(labels).join(target)
    g = d.groupby("cluster")
    prof = pd.DataFrame({
        "n": g.size(),
        "pct_customers": g.size() / len(d) * 100,
        "recency_days": g.recency_days.median(),
        "orders": g.frequency_total.median(),
        "spend_cal": g.monetary_total.median(),
        # --- holdout, unseen by the clustering ---
        "retention_rate_%": g.active_holdout.mean() * 100,
        "mean_holdout_rev": g.revenue_holdout.mean(),
        "total_holdout_rev": g.revenue_holdout.sum(),
    })
    prof["pct_of_future_rev"] = prof.total_holdout_rev / prof.total_holdout_rev.sum() * 100
    return prof.round(1)


def separation_score(labels: pd.Series, target: pd.DataFrame) -> dict:
    """How much holdout variance do the segments actually explain?

    eta_sq is the between-segment share of variance in holdout revenue. A
    silhouette-optimal clustering with near-zero eta_sq is not useful for LTV.
    """
    from scipy.stats import f_oneway

    d = target.join(labels)
    groups = [g.revenue_holdout.values for _, g in d.groupby("cluster")]
    f, p = f_oneway(*groups)

    grand = d.revenue_holdout.mean()
    ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ss_total = ((d.revenue_holdout - grand) ** 2).sum()

    ret = d.groupby("cluster").active_holdout.mean()
    return {
        "anova_F": float(f),
        "anova_p": float(p),
        "eta_sq_revenue": float(ss_between / ss_total),
        "retention_spread_pp": float((ret.max() - ret.min()) * 100),
    }
