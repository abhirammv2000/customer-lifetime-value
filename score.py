"""Score a customer cohort as of a date, using a persisted artifact.

No labels required — this is the path that would run on a schedule in
production, against customers whose future has not happened yet.

    python score.py --as-of 2011-12-09
    python score.py --as-of 2011-12-09 --out reports/scores_2011-12-09.csv

Output is one row per customer with predicted value, churn probability,
segment, and the resulting contact decision under the campaign economics in
`src/economics.py`.
"""
from __future__ import annotations

import argparse
import json
import logging
import pickle

import pandas as pd

from src import config as C
from src import economics as econ
from src import models as M
from src import segmentation as seg
from src.data import get_clean
from src.features import ml_features, rfm_summary, split_windows

log = logging.getLogger("score")


def load_artifact(path=None) -> tuple[dict, dict]:
    path = path or C.ARTIFACTS / "model.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No artifact at {path}. Run `python train.py` first.")
    with open(path, "rb") as f:
        artifact = pickle.load(f)

    # The two lifetimes fitters were saved separately (see train.py).
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    bgf, ggf = BetaGeoFitter(), GammaGammaFitter()
    bgf.load_model(str(path.parent / "bgnbd.pkl"))
    ggf.load_model(str(path.parent / "gamma_gamma.pkl"))
    artifact["bgf"], artifact["ggf"] = bgf, ggf

    meta_path = path.parent / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return artifact, meta


def score(as_of: str, artifact: dict, horizon: int | None = None) -> pd.DataFrame:
    """Build features as of `as_of` and apply the trained models.

    Note the asymmetry with training: everything up to `as_of` is calibration
    data here, and there is no holdout at all. That is the whole point — this
    path never sees a label.
    """
    df = get_clean()
    as_of_ts = pd.Timestamp(as_of)
    cal, _, _ = split_windows(df, as_of_ts, horizon_days=0)
    if cal.empty:
        raise ValueError(f"No transactions on or before {as_of_ts.date()}.")

    summary = rfm_summary(cal, as_of_ts)
    feats = ml_features(cal, summary, as_of_ts)

    rfm = seg.rfm_table(summary, as_of_ts)
    scored_rfm = seg.rfm_scores(rfm)
    X = feats.copy()
    X["cluster"] = seg.fit_kmeans(rfm, artifact["k_clusters"]).reindex(X.index).astype(float)
    X["rfm_score"] = scored_rfm.rfm_score.reindex(X.index).astype(float)

    # Enforce the training schema. A missing or reordered column here is the
    # classic silent train/serve skew bug, so fail loudly instead.
    expected = artifact["feature_names"]
    missing = set(expected) - set(X.columns)
    if missing:
        raise ValueError(f"Feature schema mismatch; missing: {sorted(missing)}")
    X = X[expected]

    horizon = horizon or C.HOLDOUT_DAYS
    btyd = M.predict_bgnbd_gg(summary, artifact["bgf"], artifact["ggf"], horizon=horizon)

    out = pd.DataFrame({
        "predicted_value": artifact["value_model"].predict(X).clip(min=0),
        "p_churn": 1.0 - artifact["churn_model"].predict_proba(X)[:, 1],
        "clv_btyd": btyd.clv,
        "p_alive_btyd": btyd.p_alive,
        "cluster": X["cluster"].astype(int),
        "rfm_segment": scored_rfm.rfm_segment,
        "rfm_score": scored_rfm.rfm_score,
        "recency_days": rfm.recency_days,
        "orders": rfm.frequency_total,
        "spend_to_date": rfm.monetary_total,
    }, index=X.index)

    threshold = econ.breakeven_value()
    out["contact"] = out.predicted_value > threshold
    out["value_at_risk"] = econ.value_at_risk_score(out.predicted_value, out.p_churn)
    return out.sort_values("predicted_value", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--as-of", default=C.HOLDOUT_END, help="scoring reference date (YYYY-MM-DD)")
    ap.add_argument("--horizon", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    artifact, meta = load_artifact()
    if meta:
        log.info("Artifact trained %s (as-of %s, horizon %sd)",
                 meta.get("trained_at"), meta.get("as_of"), meta.get("horizon_days"))

    out = score(args.as_of, artifact, args.horizon)
    dest = args.out or C.REPORTS / f"scores_{pd.Timestamp(args.as_of).date()}.csv"
    out.to_csv(dest)

    n = len(out)
    contacted = int(out.contact.sum())
    log.info("Scored %d customers as of %s", n, args.as_of)
    print(f"\nScored {n:,} customers as of {args.as_of}")
    print(f"  predicted value: total GBP {out.predicted_value.sum():,.0f}, "
          f"median GBP {out.predicted_value.median():,.0f}")
    print(f"  contact list   : {contacted:,} ({contacted / n:.1%}) above the "
          f"GBP {econ.breakeven_value():.0f} break-even")
    print(f"  written to {dest}")


if __name__ == "__main__":
    main()
