"""Rolling-origin (walk-forward) validation.

The headline leaderboard rests on a single calibration/holdout boundary, which
gives no way to tell a real 0.027 Spearman edge from noise. This module re-runs
the whole comparison at several origin dates and looks at the PAIRED
per-origin difference between models.

Why paired: origins differ in difficulty (cohort size, seasonality, how much
history exists). Comparing marginal distributions of a metric across origins
mostly measures origin difficulty. Differencing two models within the same
origin cancels that out, which is the comparison we actually care about.

A caveat that must be stated with any result from this module: consecutive
holdout windows OVERLAP heavily. With a 365-day horizon and origins 30 days
apart, adjacent holdouts share 335 of 365 days. The origins are therefore far
from independent samples, so the spread here is a LOWER BOUND on true
uncertainty and the paired sign test's n is effectively much smaller than the
origin count. It is a sanity check on stability, not a confidence interval.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import config as C
from . import evaluate as ev
from . import models as M
from . import segmentation as seg
from .features import build_dataset


def default_origins(df: pd.DataFrame, horizon_days: int = C.HOLDOUT_DAYS,
                    n: int = 7, min_history_days: int = 180) -> list[pd.Timestamp]:
    """Evenly spaced origins that leave a full horizon of holdout data.

    Bounded below by needing enough calibration history to fit anything, and
    above by needing `horizon_days` of future data to score against.
    """
    start = df.invoice_date.min() + pd.Timedelta(days=min_history_days)
    end = df.invoice_date.max() - pd.Timedelta(days=horizon_days)
    if end <= start:
        raise ValueError(
            f"No valid origins: a {horizon_days}-day horizon leaves no room "
            f"after {min_history_days} days of required history."
        )
    return list(pd.date_range(start, end, periods=n))


def run_origin(df: pd.DataFrame, calib_end, horizon_days: int, k_clusters: int = 4) -> pd.DataFrame:
    """Fit every model at one origin and return its leaderboard."""
    summary, feats, target = build_dataset(df, calib_end, horizon_days)
    y = target.revenue_holdout.to_numpy()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bgf = M.fit_bgnbd(summary)
        ggf, _, _ = M.fit_gamma_gamma(summary)
        btyd = M.predict_bgnbd_gg(summary, bgf, ggf, horizon=horizon_days)

        rfm = seg.rfm_table(summary, pd.Timestamp(calib_end))
        labels = seg.fit_kmeans(rfm, k_clusters)
        X = feats.copy()
        X["cluster"] = labels.reindex(X.index).astype(float)
        X["rfm_score"] = seg.rfm_scores(rfm).rfm_score.reindex(X.index).astype(float)
        oof, _ = M.fit_predict_gbm_oof(X, y)

    preds = {
        "past 12m revenue": M.baseline_past_revenue(summary),
        "RFM freq x monetary": M.baseline_freq_x_monetary(summary, horizon_days),
        "BG/NBD + Gamma-Gamma": btyd.clv.to_numpy(),
        "GBM Tweedie": oof,
    }
    rows = [ev.evaluate(y, p, name) for name, p in preds.items()]
    out = pd.DataFrame(rows)
    out["origin"] = pd.Timestamp(calib_end).date()
    out["n_customers"] = len(summary)
    out["actual_revenue"] = y.sum()
    return out


def rolling_origin(df: pd.DataFrame, origins=None, horizon_days: int = C.HOLDOUT_DAYS) -> pd.DataFrame:
    origins = origins or default_origins(df, horizon_days)
    frames = []
    for i, o in enumerate(origins, 1):
        print(f"  origin {i}/{len(origins)}: {pd.Timestamp(o).date()} ", end="", flush=True)
        f = run_origin(df, o, horizon_days)
        best = f.loc[f.spearman.idxmax(), "model"]
        print(f"-> {int(f.n_customers.iloc[0]):,} customers, best: {best}")
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def paired_comparison(results: pd.DataFrame, challenger: str, champion: str,
                      metric: str = "spearman") -> dict:
    """Per-origin difference between two models on one metric.

    `champion` is the incumbent to beat (here: the naive past-revenue
    baseline). A challenger that only wins on average, but loses at some
    origins, has not established anything.
    """
    wide = results.pivot(index="origin", columns="model", values=metric)
    diff = wide[challenger] - wide[champion]
    n_win = int((diff > 0).sum())

    # Two-sided sign test. With overlapping holdout windows the effective n is
    # smaller than len(diff), so this p-value is optimistic by construction.
    from scipy.stats import binomtest
    p = binomtest(n_win, len(diff), 0.5).pvalue if len(diff) else np.nan

    return {
        "metric": metric,
        "challenger": challenger,
        "champion": champion,
        "n_origins": len(diff),
        "mean_diff": float(diff.mean()),
        "std_diff": float(diff.std()),
        "min_diff": float(diff.min()),
        "max_diff": float(diff.max()),
        "wins": n_win,
        "sign_test_p": float(p),
        "per_origin": diff,
    }


def summarise(results: pd.DataFrame, metric: str = "spearman") -> pd.DataFrame:
    g = results.groupby("model")[metric].agg(["mean", "std", "min", "max"])
    return g.sort_values("mean", ascending=False).round(4)
