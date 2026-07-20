"""Fit models on all data up to a reference date and persist a scoring artifact.

Separate from `run_pipeline.py` on purpose. That script is the RESEARCH
entrypoint: it needs labels, so it can only ever look backwards. This one is
the PRODUCTION entrypoint: it trains on everything available up to
`--as-of` and writes an artifact that `score.py` can apply to customers whose
future has not happened yet.

    python train.py --as-of 2010-12-09
    python train.py --as-of 2010-12-09 --horizon 180

The supervised models need labels, so training necessarily uses a window one
horizon BEHIND `--as-of`: we fit on (as_of - horizon) -> as_of, then score the
cohort as of `as_of`. The probabilistic models have no such constraint but are
fit on the same window for consistency.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle
from datetime import datetime, timezone

import pandas as pd

from src import config as C
from src import models as M
from src import segmentation as seg
from src.data import get_clean
from src.features import build_dataset

log = logging.getLogger("train")


def train(as_of: str, horizon: int = C.HOLDOUT_DAYS, k_clusters: int = 4) -> dict:
    df = get_clean()
    as_of_ts = pd.Timestamp(as_of)
    fit_end = as_of_ts - pd.Timedelta(days=horizon)

    # Training needs a full horizon of labels AFTER the fit window, so the fit
    # window ends `horizon` days before `as_of`. With a 365-day horizon and
    # `as_of` early in the data this can silently collapse to a few days of
    # history, which shows up as an opaque BG/NBD ConvergenceError rather than
    # a useful message. Check it explicitly.
    MIN_HISTORY = 180
    history_days = (fit_end - df.invoice_date.min()).days
    if history_days < MIN_HISTORY:
        raise ValueError(
            f"--as-of {as_of} with --horizon {horizon} leaves only {history_days} "
            f"days of training history (need >= {MIN_HISTORY}).\n"
            f"Labels must come from the {horizon} days BEFORE --as-of, so the fit "
            f"window ends {fit_end.date()} while data starts "
            f"{df.invoice_date.min().date()}.\n"
            f"Use --as-of >= "
            f"{(df.invoice_date.min() + pd.Timedelta(days=horizon + MIN_HISTORY)).date()} "
            f"or a shorter --horizon."
        )

    log.info("Fitting on %s .. %s, labels from the %d days after",
             df.invoice_date.min().date(), fit_end.date(), horizon)
    summary, feats, target = build_dataset(df, fit_end, horizon)
    y = target.revenue_holdout.to_numpy()

    bgf = M.fit_bgnbd(summary)
    ggf, rho, _ = M.fit_gamma_gamma(summary)

    rfm = seg.rfm_table(summary, fit_end)
    kmeans_labels = seg.fit_kmeans(rfm, k_clusters)
    X = feats.copy()
    X["cluster"] = kmeans_labels.reindex(X.index).astype(float)
    X["rfm_score"] = seg.rfm_scores(rfm).rfm_score.reindex(X.index).astype(float)

    # Refit on ALL rows for the shipped model. The out-of-fold predictions are
    # for honest evaluation; a deployed model should use every label it has.
    import lightgbm as lgb
    value_model = lgb.LGBMRegressor(
        objective="tweedie", tweedie_variance_power=1.5, n_estimators=600,
        learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
        random_state=C.RANDOM_STATE, verbose=-1,
    ).fit(X, y)
    churn_model = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
        random_state=C.RANDOM_STATE, verbose=-1,
    ).fit(X, target.active_holdout.to_numpy())

    # The feature schema is part of the artifact. Scoring must reproduce these
    # columns in this order, or predictions are silently wrong.
    # `lifetimes` fitters hold a closure from .fit() that plain pickle cannot
    # serialise, so they use their own dill-based save with the generated-data
    # method stripped. The sklearn-style models pickle normally.
    artifact = {
        "value_model": value_model, "churn_model": churn_model,
        "k_clusters": k_clusters, "feature_names": list(X.columns),
    }
    meta = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "as_of": str(as_of_ts.date()),
        "fit_window_end": str(fit_end.date()),
        "horizon_days": horizon,
        "n_train_customers": len(summary),
        "gg_freq_monetary_rho": round(rho, 4),
        "bgnbd_params": {k: round(float(v), 4) for k, v in bgf.params_.items()},
        "data_rows": len(df),
    }

    C.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with open(C.ARTIFACTS / "model.pkl", "wb") as f:
        pickle.dump(artifact, f)
    bgf.save_model(str(C.ARTIFACTS / "bgnbd.pkl"), save_generate_data_method=False)
    ggf.save_model(str(C.ARTIFACTS / "gamma_gamma.pkl"), save_generate_data_method=False)
    (C.ARTIFACTS / "metadata.json").write_text(json.dumps(meta, indent=2))
    log.info("Wrote model.pkl, bgnbd.pkl, gamma_gamma.pkl, metadata.json to %s", C.ARTIFACTS)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--as-of", default=C.HOLDOUT_END, help="scoring reference date (YYYY-MM-DD)")
    ap.add_argument("--horizon", type=int, default=C.HOLDOUT_DAYS, help="prediction horizon in days")
    ap.add_argument("--clusters", type=int, default=4)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    meta = train(args.as_of, args.horizon, args.clusters)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
