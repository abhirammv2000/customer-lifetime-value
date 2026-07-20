"""Calibration/holdout split, RFM summary, and ML feature engineering.

Every feature here is computed strictly from transactions on or before
CALIB_END. The holdout target is computed strictly after it. No feature ever
reads a timestamp from the holdout window.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def split_windows(df: pd.DataFrame, calib_end=None, horizon_days: int | None = None):
    """Split into calibration (<= calib_end) and a horizon-length holdout.

    Parameterised rather than reading the global constant so the same code
    path serves both the headline split and rolling-origin validation.
    """
    calib_end = pd.Timestamp(calib_end or C.CALIB_END)
    horizon = horizon_days or C.HOLDOUT_DAYS
    holdout_end = calib_end + pd.Timedelta(days=horizon)
    cal = df[df.invoice_date <= calib_end].copy()
    hold = df[(df.invoice_date > calib_end) & (df.invoice_date <= holdout_end)].copy()
    return cal, hold, calib_end


def _purchases(df: pd.DataFrame) -> pd.DataFrame:
    """Purchase events only (returns excluded), one row per invoice."""
    p = df[~df.is_return]
    return (
        p.groupby(["customer_id", "invoice"], as_index=False)
        .agg(invoice_date=("invoice_date", "min"), order_value=("revenue", "sum"))
    )


def rfm_summary(cal: pd.DataFrame, calib_end: pd.Timestamp) -> pd.DataFrame:
    """Build the BG/NBD + Gamma-Gamma summary table from calibration data.

    Columns follow the `lifetimes` convention, in days:
      frequency      = number of REPEAT purchases (n_orders - 1)
      recency        = age of customer at their last purchase
      T              = age of customer at the end of the calibration window
      monetary_value = mean order value of REPEAT purchases only

    The monetary_value definition matters: Gamma-Gamma conditions on repeat
    transactions, so including the first order biases the spend estimate.
    """
    orders = _purchases(cal)
    g = orders.groupby("customer_id")

    first = g.invoice_date.min()
    last = g.invoice_date.max()
    n_orders = g.invoice.nunique()

    # Mean value of repeat orders: total value minus the first order's value,
    # divided by the number of repeat orders.
    first_order_value = (
        orders.sort_values("invoice_date").groupby("customer_id").order_value.first()
    )
    total_value = g.order_value.sum()
    n_repeat = n_orders - 1
    monetary = np.where(n_repeat > 0, (total_value - first_order_value) / n_repeat.clip(lower=1), 0.0)

    s = pd.DataFrame(
        {
            "frequency": n_repeat.astype(float),
            "recency": (last - first).dt.days.astype(float),
            "T": (calib_end - first).dt.days.astype(float),
            "monetary_value": monetary,
            "n_orders_cal": n_orders.astype(float),
            "revenue_cal": total_value,
            "first_purchase": first,
            "last_purchase": last,
        }
    )
    return s


def holdout_target(hold: pd.DataFrame, index: pd.Index) -> pd.DataFrame:
    """Actual holdout-window value per calibration customer.

    Net revenue includes returns booked in the holdout window. It is floored
    at 0 for modelling (a negative target is undefined for Gamma-Gamma and
    Tweedie); `revenue_holdout_raw` preserves the unfloored figure.
    """
    net = hold.groupby("customer_id").revenue.sum()
    orders = _purchases(hold).groupby("customer_id").invoice.nunique()

    out = pd.DataFrame(index=index)
    out["revenue_holdout_raw"] = net.reindex(index).fillna(0.0)
    out["revenue_holdout"] = out.revenue_holdout_raw.clip(lower=0.0)
    out["orders_holdout"] = orders.reindex(index).fillna(0).astype(int)
    out["active_holdout"] = (out.orders_holdout > 0).astype(int)
    return out


def ml_features(cal: pd.DataFrame, summary: pd.DataFrame, calib_end: pd.Timestamp) -> pd.DataFrame:
    """Behavioural features for the supervised model, calibration window only."""
    orders = _purchases(cal).sort_values(["customer_id", "invoice_date"])
    g = orders.groupby("customer_id")

    f = pd.DataFrame(index=summary.index)
    f["frequency"] = summary.frequency
    f["recency"] = summary.recency
    f["T"] = summary["T"]
    f["monetary_value"] = summary.monetary_value
    f["revenue_cal"] = summary.revenue_cal
    f["n_orders_cal"] = summary.n_orders_cal

    # Days since last purchase — the single strongest churn signal.
    f["days_since_last"] = (calib_end - summary.last_purchase).dt.days.astype(float)
    # Fraction of their observed life the customer has been dormant.
    f["dormancy_ratio"] = f.days_since_last / f["T"].clip(lower=1)
    f["purchase_rate"] = f.n_orders_cal / f["T"].clip(lower=1)

    aov = g.order_value.agg(["mean", "std", "max", "min"])
    f["aov_mean"], f["aov_std"] = aov["mean"], aov["std"].fillna(0.0)
    f["aov_max"], f["aov_min"] = aov["max"], aov["min"]
    f["aov_cv"] = (f.aov_std / f.aov_mean.abs().clip(lower=1e-6)).clip(0, 10)

    # Inter-purchase timing.
    gaps = g.invoice_date.diff().dt.days
    gap_stats = gaps.groupby(orders.customer_id).agg(["mean", "std"])
    f["ipt_mean"] = gap_stats["mean"].fillna(-1.0)
    f["ipt_std"] = gap_stats["std"].fillna(-1.0)
    # Is the customer's cadence slowing? >1 means the last gap is longer than typical.
    last_gap = gaps.groupby(orders.customer_id).last()
    f["gap_ratio"] = (last_gap / gap_stats["mean"].clip(lower=1)).fillna(-1.0)

    # Recent-window activity (recency-weighted volume).
    for days in (30, 90, 180):
        w = cal[cal.invoice_date > calib_end - pd.Timedelta(days=days)]
        wp = _purchases(w).groupby("customer_id")
        f[f"revenue_last_{days}d"] = w.groupby("customer_id").revenue.sum().reindex(f.index).fillna(0.0)
        f[f"orders_last_{days}d"] = wp.invoice.nunique().reindex(f.index).fillna(0).astype(float)
    # Share of lifetime spend that happened recently: trend, not level.
    f["revenue_share_last_90d"] = f.revenue_last_90d / f.revenue_cal.abs().clip(lower=1e-6)

    # Basket composition.
    line = cal[~cal.is_return].groupby("customer_id")
    f["n_distinct_products"] = line.stock_code.nunique().reindex(f.index).fillna(0).astype(float)
    f["total_items"] = line.quantity.sum().reindex(f.index).fillna(0).astype(float)
    f["avg_basket_size"] = f.total_items / f.n_orders_cal.clip(lower=1)
    f["avg_unit_price"] = (f.revenue_cal / f.total_items.clip(lower=1)).clip(0, 1000)

    # Returns behaviour.
    ret = cal[cal.is_return].groupby("customer_id")
    f["n_return_lines"] = ret.size().reindex(f.index).fillna(0).astype(float)
    f["return_revenue"] = ret.revenue.sum().reindex(f.index).fillna(0.0).abs()
    f["return_rate"] = f.return_revenue / f.revenue_cal.abs().clip(lower=1e-6)

    # Geography and seasonality of acquisition.
    country = cal.groupby("customer_id").country.agg(lambda s: s.mode().iat[0])
    f["is_uk"] = (country.reindex(f.index) == "United Kingdom").astype(float)
    f["tenure_months"] = f["T"] / 30.44
    f["first_purchase_month"] = summary.first_purchase.dt.month.astype(float)

    return f.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_dataset(df: pd.DataFrame, calib_end=None, horizon_days: int | None = None):
    """End-to-end: returns (summary, features, target) aligned on customer_id.

    Cohort = every customer with at least one purchase in the calibration
    window. One-time buyers are deliberately retained: excluding them would
    inflate every metric by removing the customers who are hardest to predict.
    """
    cal, hold, calib_end = split_windows(df, calib_end, horizon_days)
    summary = rfm_summary(cal, calib_end)
    target = holdout_target(hold, summary.index)
    feats = ml_features(cal, summary, calib_end)
    return summary, feats, target
