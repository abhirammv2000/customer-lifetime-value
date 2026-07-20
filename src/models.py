"""CLV models: naive baselines, BG/NBD + Gamma-Gamma, and a Tweedie GBM.

An important asymmetry to keep in mind when reading the leaderboard:
BG/NBD and Gamma-Gamma are fit on calibration data ONLY and never see a
holdout label. The GBM is supervised — it needs holdout labels to train, so it
is evaluated out-of-fold. The comparison is therefore generous to the GBM, and
in a live deployment the GBM would need a prior period's labels to train on.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lifetimes import BetaGeoFitter, GammaGammaFitter
from sklearn.model_selection import KFold, StratifiedKFold

from . import config as C

HORIZON = C.HOLDOUT_DAYS


# --------------------------------------------------------------------------
# Baselines
# --------------------------------------------------------------------------
def baseline_zero(summary: pd.DataFrame) -> np.ndarray:
    """Predict nobody comes back. Sets the floor MAE that any model must beat."""
    return np.zeros(len(summary))


def baseline_past_revenue(summary: pd.DataFrame) -> np.ndarray:
    """Next 12 months = last 12 months. The default a business already has."""
    return summary.revenue_cal.clip(lower=0).to_numpy()


def baseline_annualised_rate(summary: pd.DataFrame, horizon: int = HORIZON) -> np.ndarray:
    """Spend-per-day-of-tenure, extrapolated over the horizon.

    Corrects `past_revenue` for customers observed only briefly, but has no
    concept of churn, so it wildly over-predicts recent one-time buyers.
    """
    rate = summary.revenue_cal.clip(lower=0) / summary["T"].clip(lower=1)
    return (rate * horizon).to_numpy()


def baseline_freq_x_monetary(summary: pd.DataFrame, horizon: int = HORIZON) -> np.ndarray:
    """Classic RFM expected value, ignoring the probability of churn."""
    per_day = summary.frequency / summary["T"].clip(lower=1)
    return (per_day * horizon * summary.monetary_value).to_numpy()


# --------------------------------------------------------------------------
# Buy-Till-You-Die
# --------------------------------------------------------------------------
def fit_bgnbd(summary: pd.DataFrame, penalizer: float = 0.0) -> BetaGeoFitter:
    """Fit BG/NBD.

    penalizer=0 is deliberate. lifetimes' penalizer shrinks ALL parameters
    toward zero, including b. Any penalizer > 0 here drives b below 1, which
    makes the hypergeometric term's c parameter (a + b + x - 1) negative for
    x = 0 customers and returns NaN for every one-time buyer — a third of this
    cohort. The unpenalised fit is well-conditioned (b ~ 3.06) and produces no
    NaN. See `bgnbd_diagnostics` for the fit's real weaknesses.
    """
    bgf = BetaGeoFitter(penalizer_coef=penalizer)
    bgf.fit(summary.frequency, summary.recency, summary["T"])
    if bgf.params_["a"] + bgf.params_["b"] <= 1:
        warnings.warn(
            "BG/NBD fit has a + b <= 1; expected-purchase calculations will "
            "return NaN for one-time buyers. Lower the penalizer.",
            RuntimeWarning,
        )
    return bgf


def bgnbd_diagnostics(summary: pd.DataFrame, bgf, btyd: pd.DataFrame, target: pd.DataFrame) -> dict:
    """Aggregate calibration checks. These are the model's honest weak points.

    P(alive) is reported split by one-time vs repeat buyers because BG/NBD
    assigns P(alive) = 1.0 to EVERY one-time buyer by construction: the model
    only allows dropout immediately after a purchase, so a customer with zero
    repeats has never had an opportunity to drop out. With ~33% one-time
    buyers, this structurally inflates aggregate demand forecasts.
    """
    onetime = summary.frequency == 0
    implied_return_rate = float((1 - np.exp(-btyd.exp_transactions)).mean())
    return {
        "p_alive_onetime_mean": float(btyd.p_alive[onetime].mean()),
        "p_alive_repeat_mean": float(btyd.p_alive[~onetime].mean()),
        "pct_onetime": float(onetime.mean()),
        "pred_transactions": float(btyd.exp_transactions.sum()),
        "actual_transactions": float(target.orders_holdout.sum()),
        "txn_ratio": float(btyd.exp_transactions.sum() / max(1, target.orders_holdout.sum())),
        "implied_return_rate": implied_return_rate,
        "actual_return_rate": float(target.active_holdout.mean()),
    }


def fit_gamma_gamma(summary: pd.DataFrame, penalizer: float = 0.0):
    """Fit Gamma-Gamma on repeat buyers with positive spend.

    Also returns the frequency/monetary correlation, which is the model's key
    assumption: Gamma-Gamma requires spend to be independent of purchase
    frequency. |rho| well above ~0.1 means the spend estimates are suspect.
    """
    rep = summary[(summary.frequency > 0) & (summary.monetary_value > 0)]
    ggf = GammaGammaFitter(penalizer_coef=penalizer)
    ggf.fit(rep.frequency, rep.monetary_value)
    rho = float(rep.frequency.corr(rep.monetary_value, method="spearman"))
    return ggf, rho, rep


def predict_bgnbd_gg(summary: pd.DataFrame, bgf, ggf, horizon: int = HORIZON) -> pd.DataFrame:
    """Expected transactions x expected order value over the horizon.

    Computed directly rather than via `customer_lifetime_value` so the horizon
    lines up exactly with the holdout window and no discounting is implied.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exp_tx = bgf.conditional_expected_number_of_purchases_up_to_time(
            horizon, summary.frequency, summary.recency, summary["T"]
        )
        p_alive = bgf.conditional_probability_alive(
            summary.frequency, summary.recency, summary["T"]
        )
        exp_value = ggf.conditional_expected_average_profit(
            summary.frequency, summary.monetary_value
        )

    out = pd.DataFrame(
        {"exp_transactions": exp_tx, "p_alive": p_alive, "exp_order_value": exp_value},
        index=summary.index,
    )
    # For one-time buyers Gamma-Gamma cannot condition on repeat spend and
    # falls back to the population mean; use their single observed order value
    # instead, which is strictly more informative.
    onetime = summary.frequency == 0
    observed_first = summary.revenue_cal.where(onetime).clip(lower=0)
    out.loc[onetime, "exp_order_value"] = np.where(
        observed_first[onetime] > 0, observed_first[onetime], out.loc[onetime, "exp_order_value"]
    )
    out["clv"] = (out.exp_transactions * out.exp_order_value).clip(lower=0)
    return out


# --------------------------------------------------------------------------
# Supervised GBM
# --------------------------------------------------------------------------
def fit_predict_gbm_oof(
    X: pd.DataFrame, y: np.ndarray, n_splits: int = 5, seed: int = C.RANDOM_STATE
):
    """Out-of-fold predictions from a Tweedie-objective LightGBM.

    Tweedie is the natural fit for CLV: a continuous target with a point mass
    at zero (37% of customers here spend nothing in the holdout). Training on
    log1p with L2 loss is the common alternative but systematically
    under-predicts the whales that dominate total revenue.
    """
    import lightgbm as lgb

    oof = np.zeros(len(X))
    importances = np.zeros(X.shape[1])
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for tr, va in kf.split(X):
        model = lgb.LGBMRegressor(
            objective="tweedie",
            tweedie_variance_power=1.5,
            n_estimators=600,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=seed,
            verbose=-1,
        )
        model.fit(
            X.iloc[tr], y[tr],
            eval_set=[(X.iloc[va], y[va])],
            eval_metric="rmse",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        oof[va] = model.predict(X.iloc[va]).clip(min=0)
        importances += model.feature_importances_ / n_splits

    imp = pd.Series(importances, index=X.columns).sort_values(ascending=False)
    return oof, imp


def fit_predict_churn_oof(X: pd.DataFrame, y_active: np.ndarray, n_splits: int = 5,
                          seed: int = C.RANDOM_STATE):
    """Out-of-fold P(customer does NOT return in the holdout window).

    A second model answering a different question from the value regressor:
    not "how much will they spend" but "will they come back at all". The
    targeting layer needs both, because a retention budget belongs where value
    is high AND at risk.
    """
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score

    oof = np.zeros(len(X))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for tr, va in skf.split(X, y_active):
        model = lgb.LGBMClassifier(
            n_estimators=600, learning_rate=0.03, num_leaves=15,
            min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=5.0, random_state=seed, verbose=-1,
        )
        model.fit(X.iloc[tr], y_active[tr], eval_set=[(X.iloc[va], y_active[va])],
                  eval_metric="auc", callbacks=[lgb.early_stopping(50, verbose=False)])
        oof[va] = model.predict_proba(X.iloc[va])[:, 1]

    auc = float(roc_auc_score(y_active, oof))
    return 1.0 - oof, auc  # return P(churn), not P(active)
