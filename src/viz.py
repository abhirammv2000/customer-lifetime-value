"""Report figures.

Palette is the validated 3-slot categorical set (blue/green/magenta), checked
with the dataviz validator at all-pairs in light mode: worst CVD dE 13.0,
worst normal-vision dE 27.5. Magenta sits below 3:1 on the surface, so the
relief rule applies and every series carries a direct label as well as a
legend — identity is never colour-alone.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as C

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

S1, S2, S3 = "#2a78d6", "#008300", "#e87ba4"          # categorical slots
ORDINAL = ["#86b6ef", "#3987e5", "#256abf", "#104281"]  # ordinal ramp, >=2:1

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": BASELINE,
    "axes.labelcolor": INK_2,
    "text.color": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "axes.grid": True,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 130,
})


def _finish(ax, title: str, subtitle: str = "") -> None:
    ax.set_title(title, color=INK, fontsize=13, fontweight="600", loc="left", pad=18 if subtitle else 8)
    if subtitle:
        ax.text(0, 1.02, subtitle, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")
    ax.set_axisbelow(True)


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(C.FIGURES / name, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def fig_gains(y, preds: dict, name="01_cumulative_gains.png") -> None:
    """Cumulative share of actual holdout revenue captured, by targeting depth.

    The decision-relevant chart: if you can only contact the top X% of
    customers, how much of next year's revenue is in that group?
    """
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    x = np.linspace(0, 1, 101)

    ideal = np.cumsum(np.sort(y)[::-1]) / y.sum()
    ax.plot(np.linspace(0, 1, len(ideal)), ideal, color=BASELINE, lw=1.5, ls="--", zorder=1)
    ax.text(0.44, 0.995, "perfect foresight", color=MUTED, fontsize=8.5, va="bottom")
    ax.plot([0, 1], [0, 1], color=BASELINE, lw=1.5, ls=":", zorder=1)
    ax.text(0.62, 0.56, "random", color=MUTED, fontsize=8.5, rotation=31)

    # The three curves very nearly coincide, so direct labels are staggered
    # across x with leader lines — placing them all at one depth collides.
    anchors = [(0.62, (20, -26)), (0.30, (-30, 30)), (0.46, (10, -34))]
    for (label, p), col, (xi, off) in zip(preds.items(), [S1, S2, S3], anchors):
        order = np.argsort(-np.asarray(p))
        cum = np.cumsum(y[order]) / y.sum()
        xs = np.arange(1, len(y) + 1) / len(y)
        ax.plot(xs, cum, color=col, lw=2, zorder=3, label=label)
        ax.annotate(label, (xi, np.interp(xi, xs, cum)), color=col, fontsize=9,
                    fontweight="600", xytext=off, textcoords="offset points",
                    ha="center", zorder=4,
                    arrowprops=dict(arrowstyle="-", color=col, lw=1, alpha=0.65,
                                    shrinkA=1, shrinkB=2))

    ax.axvline(0.1, color=MUTED, lw=1, ls="-", alpha=0.5, zorder=1)
    ax.text(0.105, 0.04, "top decile", color=MUTED, fontsize=8.5)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("customers contacted, ranked by predicted value")
    ax.set_ylabel("share of actual holdout revenue captured")
    ax.legend(frameon=False, loc="lower right", fontsize=9, labelcolor=INK_2)
    _finish(ax, "Targeting the top decile captures ~62% of next year's revenue",
            "365-day holdout — and three very different models rank customers almost identically")
    _save(fig, name)


def fig_segments(profile: pd.DataFrame, name="02_segment_validation.png") -> None:
    """Segments formed on calibration RFM, judged on holdout outcomes."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    idx = [f"C{i}" for i in profile.index]
    # Clusters are ordered most- to least-valuable, so reverse the ramp:
    # darker must read as higher magnitude.
    cols = ORDINAL[: len(profile)][::-1]

    a1.bar(idx, profile["retention_rate_%"], color=cols, width=0.62, zorder=3)
    for i, v in enumerate(profile["retention_rate_%"]):
        a1.text(i, v + 1.5, f"{v:.0f}%", ha="center", color=INK_2, fontsize=9, fontweight="600")
    a1.set_ylabel("% returning in holdout")
    a1.set_ylim(0, max(profile["retention_rate_%"]) * 1.18)
    _finish(a1, "Retention rate by segment", "holdout window — unseen by the clustering")

    a2.bar(idx, profile["pct_of_future_rev"], color=cols, width=0.62, zorder=3)
    for i, v in enumerate(profile["pct_of_future_rev"]):
        a2.text(i, v + 1.2, f"{v:.0f}%", ha="center", color=INK_2, fontsize=9, fontweight="600")
    a2.set_ylabel("% of total holdout revenue")
    a2.set_ylim(0, max(profile["pct_of_future_rev"]) * 1.18)
    _finish(a2, "Share of future revenue", "holdout window")
    _save(fig, name)


def fig_palive(summary: pd.DataFrame, btyd: pd.DataFrame, name="03_palive_limitation.png") -> None:
    """The BG/NBD structural artifact, made visible."""
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    one = summary.frequency == 0
    bins = np.linspace(0, 1, 41)
    ax.hist(btyd.p_alive[~one], bins=bins, color=S1, alpha=0.85, label="repeat buyers", zorder=3)
    ax.hist(btyd.p_alive[one], bins=bins, color=S2, alpha=0.85, label="one-time buyers", zorder=3)
    ax.annotate(f"all {int(one.sum()):,} one-time buyers pinned at P(alive) = 1.0\n"
                "BG/NBD only allows dropout after a purchase",
                xy=(1.0, one.sum()), xytext=(0.30, one.sum() * 0.80), color=INK_2, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.2))
    ax.set_xlabel("P(alive) at end of calibration window")
    ax.set_ylabel("customers")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    _finish(ax, "A third of the cohort is assumed immortal by construction",
            "Why BG/NBD over-forecasts aggregate demand on this dataset")
    _save(fig, name)


def fig_calibration(y, preds: dict, name="04_decile_calibration.png") -> None:
    """Predicted vs actual mean revenue per predicted decile (level check)."""
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    # Axis limits come from the plotted decile means, not from raw y — a single
    # whale would otherwise stretch the scale over two empty decades.
    extent: list[float] = []
    for (label, p), col in zip(preds.items(), [S1, S2, S3]):
        d = pd.DataFrame({"y": y, "p": np.asarray(p)})
        d["dec"] = pd.qcut(d.p.rank(method="first"), 10, labels=False, duplicates="drop")
        g = d.groupby("dec").agg(pred=("p", "mean"), act=("y", "mean"))
        ax.plot(g.pred, g.act, "o-", color=col, lw=2, ms=8, label=label, zorder=3)
        extent += [g.pred.min(), g.pred.max(), g.act.min(), g.act.max()]
    # Identity is carried by the legend plus the shipped table view
    # (reports/leaderboard.csv); the decile endpoints coincide too tightly
    # for direct labels to sit without colliding.
    lims = [min(extent) * 0.6, max(extent) * 1.7]
    ax.plot(lims, lims, color=BASELINE, ls="--", lw=1.5, zorder=1)
    ax.text(lims[1] * 0.42, lims[1] * 0.52, "perfect calibration", color=MUTED, fontsize=8.5, rotation=34)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("mean predicted revenue (decile)")
    ax.set_ylabel("mean actual holdout revenue (decile)")
    ax.legend(frameon=False, loc="upper left", fontsize=9, labelcolor=INK_2)
    _finish(ax, "Points above the line = under-forecast, below = over-forecast",
            "Decile-level calibration, log scale")
    _save(fig, name)


def fig_profit(y, preds: dict, econ, name="05_campaign_profit.png") -> None:
    """Realised campaign profit against contact depth, with each model's own
    threshold-rule decision marked. The gap between a model's marker and its
    own curve peak is the money its miscalibration costs."""
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for (label, p), col in zip(preds.items(), [S1, S2, S3]):
        c = econ.profit_curve(y, p)
        ax.plot(c.contact_pct, c.profit / 1000, color=col, lw=2, zorder=3, label=label)
        t = econ.threshold_policy(y, np.asarray(p))
        ax.plot(t["contact_pct"], t["profit"] / 1000, "o", color=col, ms=9,
                markeredgecolor=SURFACE, markeredgewidth=2, zorder=5)
    ax.axhline(0, color=BASELINE, lw=1.2, zorder=1)
    # Headroom so the explanatory note clears the curves.
    top = max(econ.profit_curve(y, p).profit.max() for p in preds.values()) / 1000
    ax.set_ylim(top=top * 1.18)
    ax.set_xlabel("% of cohort contacted")
    ax.set_ylabel("realised campaign profit (GBP thousands)")
    ax.legend(frameon=False, loc="lower center", fontsize=9, labelcolor=INK_2)
    ax.text(0.02, 0.96, "markers = each model's own threshold-rule decision",
            transform=ax.transAxes, color=INK_2, fontsize=8.5, va="top")
    _finish(ax, "Targeting adds ~GBP 2.3k on a GBP 42k campaign",
            "Curves nearly coincide; where models differ is WHERE they stop")
    _save(fig, name)


def make_all(summary, target, btyd, oof, labels, rfm, y, lb) -> None:
    from . import segmentation as seg
    from . import models as M

    preds = {
        "BG/NBD + Gamma-Gamma": btyd.clv.to_numpy(),
        "GBM Tweedie": np.asarray(oof),
        "past 12m revenue": M.baseline_past_revenue(summary),
    }
    from . import economics as econ

    fig_gains(y, preds)
    fig_segments(seg.profile(rfm, labels, target))
    fig_palive(summary, btyd)
    fig_calibration(y, preds)
    fig_profit(y, preds, econ)
