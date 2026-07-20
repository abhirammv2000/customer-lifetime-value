"""Evaluation metrics for customer lifetime value predictions.

CLV targets are zero-inflated and extremely right-skewed: in this dataset the
top decile of customers holds ~69% of holdout revenue. RMSE is therefore
dominated by a handful of whales and is a poor guide on its own. The metrics
below are reported together on purpose:

  MAE / RMSE      absolute error, in currency units
  Spearman        do we RANK customers correctly? (ranking drives targeting)
  top-decile capture   share of true holdout revenue sitting in our predicted
                       top 10% — the metric a marketing budget actually cares about
  total ratio     predicted total / actual total, i.e. is the LEVEL calibrated?
                  A model can rank perfectly and still be 2x off in absolute terms.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def decile_capture(y_true: np.ndarray, y_pred: np.ndarray, q: float = 0.1) -> float:
    """Share of actual revenue captured by the top-q fraction ranked by prediction."""
    n = max(1, int(round(len(y_true) * q)))
    idx = np.argsort(-y_pred)[:n]
    total = y_true.sum()
    return float(y_true[idx].sum() / total) if total > 0 else np.nan


def evaluate(y_true, y_pred, name: str) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true

    rho = spearmanr(y_true, y_pred).statistic if np.std(y_pred) > 0 else np.nan
    # Perfect-foresight capture is the ceiling for decile capture; report the
    # achieved fraction of it so the number is interpretable.
    ceiling = decile_capture(y_true, y_true)

    return {
        "model": name,
        "MAE": float(np.abs(err).mean()),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "spearman": float(rho),
        "top10_capture": decile_capture(y_true, y_pred),
        "top20_capture": decile_capture(y_true, y_pred, 0.2),
        "top10_ceiling": ceiling,
        "pred_total": float(y_pred.sum()),
        "actual_total": float(y_true.sum()),
        "total_ratio": float(y_pred.sum() / y_true.sum()) if y_true.sum() else np.nan,
    }


def leaderboard(results: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(results).set_index("model")
    df = df.sort_values("spearman", ascending=False)
    return df


def format_leaderboard(df: pd.DataFrame) -> str:
    show = df[["MAE", "RMSE", "spearman", "top10_capture", "top20_capture", "total_ratio"]].copy()
    show.columns = ["MAE", "RMSE", "Spearman", "Top10%cap", "Top20%cap", "Pred/Actual"]
    return show.round(3).to_string()


def gains_table(y_true, y_pred, bins: int = 10) -> pd.DataFrame:
    """Revenue actually realised per predicted-value decile (decile 1 = best)."""
    d = pd.DataFrame({"y": np.asarray(y_true, float), "p": np.asarray(y_pred, float)})
    d["decile"] = pd.qcut(d.p.rank(method="first", ascending=False), bins, labels=range(1, bins + 1))
    g = d.groupby("decile", observed=True).agg(
        n=("y", "size"), actual_revenue=("y", "sum"),
        mean_actual=("y", "mean"), mean_pred=("p", "mean"),
    )
    g["pct_of_revenue"] = g.actual_revenue / g.actual_revenue.sum() * 100
    g["cum_pct_revenue"] = g.pct_of_revenue.cumsum()
    g["lift"] = g.mean_actual / d.y.mean()
    return g.round(2)
