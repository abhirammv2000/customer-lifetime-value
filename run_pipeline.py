"""End-to-end CLV pipeline: clean -> split -> segment -> model -> evaluate.

Run:  python run_pipeline.py
Writes tables to reports/ and figures to reports/figures/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config as C
from src import economics as econ
from src import evaluate as ev
from src import models as M
from src import segmentation as seg
from src.data import get_clean
from src.features import build_dataset, split_windows

pd.set_option("display.width", 200)


def banner(t: str) -> None:
    print(f"\n{'=' * 78}\n{t}\n{'=' * 78}")


def main() -> None:
    banner("1. LOAD & CLEAN")
    df = get_clean()

    banner("2. TEMPORAL SPLIT")
    cal, hold, calib_end = split_windows(df)
    print(f"Calibration : {cal.invoice_date.min().date()} .. {calib_end.date()}  "
          f"({cal.customer_id.nunique():,} customers, {len(cal):,} lines)")
    print(f"Holdout     : {calib_end.date()} .. {C.HOLDOUT_END}  "
          f"({C.HOLDOUT_DAYS} days, {hold.customer_id.nunique():,} customers)")

    summary, feats, target = build_dataset(df)
    y = target.revenue_holdout.to_numpy()
    print(f"\nCohort: {len(summary):,} customers with >=1 calibration purchase")
    print(f"  one-time buyers      : {(summary.frequency == 0).mean() * 100:.1f}%")
    print(f"  return in holdout    : {target.active_holdout.mean() * 100:.1f}%")
    print(f"  holdout revenue      : {y.sum():,.0f}  (mean {y.mean():,.0f}, median {np.median(y):,.0f})")
    print(f"  top decile holds     : {ev.decile_capture(y, y) * 100:.1f}% of holdout revenue")

    # ---------------------------------------------------------------- 3
    banner("3. SEGMENTATION (component of the LTV model)")
    rfm = seg.rfm_table(summary, calib_end)
    scored = seg.rfm_scores(rfm)

    print("\nk selection:")
    print(seg.choose_k(rfm).to_string())
    K = 4
    labels = seg.fit_kmeans(rfm, K)
    print(f"\nk-means profile (k={K}); right-hand columns are HOLDOUT, unseen by clustering:")
    print(seg.profile(rfm, labels, target).to_string())

    sep = seg.separation_score(labels, target)
    print(f"\nSegment validation against holdout:")
    print(f"  ANOVA F={sep['anova_F']:.1f}  p={sep['anova_p']:.2e}")
    print(f"  eta^2 on holdout revenue : {sep['eta_sq_revenue']:.3f}  "
          f"(share of future-revenue variance explained by segment alone)")
    print(f"  retention spread         : {sep['retention_spread_pp']:.1f} pp "
          f"between best and worst segment")

    print("\nNamed RFM segments (holdout columns unseen at scoring time):")
    named = (
        scored.join(target).groupby("rfm_segment")
        .agg(n=("R", "size"), retention_pct=("active_holdout", lambda s: s.mean() * 100),
             mean_holdout_rev=("revenue_holdout", "mean"),
             total_holdout_rev=("revenue_holdout", "sum"))
        .sort_values("total_holdout_rev", ascending=False)
    )
    named["pct_of_future_rev"] = named.total_holdout_rev / named.total_holdout_rev.sum() * 100
    print(named.round(1).to_string())

    # ---------------------------------------------------------------- 4
    banner("4. BG/NBD + GAMMA-GAMMA")
    bgf = M.fit_bgnbd(summary)
    print(bgf.summary.round(3).to_string())

    ggf, rho, rep = M.fit_gamma_gamma(summary)
    print(f"\nGamma-Gamma fit on {len(rep):,} repeat buyers")
    print(ggf.summary.round(3).to_string())
    print(f"\nAssumption check - Spearman corr(frequency, monetary_value) = {rho:+.3f}")
    print("  Gamma-Gamma assumes these are independent; |rho| < ~0.1 is acceptable.")

    btyd = M.predict_bgnbd_gg(summary, bgf, ggf)
    dg = M.bgnbd_diagnostics(summary, bgf, btyd, target)
    print("\n--- BG/NBD calibration diagnostics (the model's weak points) ---")
    print(f"  P(alive), repeat buyers   : {dg['p_alive_repeat_mean']:.3f}")
    print(f"  P(alive), one-time buyers : {dg['p_alive_onetime_mean']:.3f}  "
          f"<- exactly 1.0 by construction, for {dg['pct_onetime'] * 100:.0f}% of the cohort.")
    print("    BG/NBD only allows dropout right after a purchase, so a customer")
    print("    with zero repeats is assumed immortal. This inflates demand.")
    print(f"  predicted transactions    : {dg['pred_transactions']:,.0f} "
          f"vs {dg['actual_transactions']:,.0f} actual  ({dg['txn_ratio']:.2f}x)")
    print(f"  implied return rate       : {dg['implied_return_rate'] * 100:.1f}% "
          f"vs {dg['actual_return_rate'] * 100:.1f}% actual")

    # ---------------------------------------------------------------- 5
    banner("5. SUPERVISED GBM (Tweedie, out-of-fold)")
    X = feats.copy()
    X["cluster"] = labels.reindex(X.index).astype(float)
    X["rfm_score"] = scored.rfm_score.reindex(X.index).astype(float)
    oof, imp = M.fit_predict_gbm_oof(X, y)
    print("Top 15 features by gain:")
    print(imp.head(15).to_string())

    # Does segmentation add anything on top of raw behaviour?
    X_nc = X.drop(columns=["cluster", "rfm_score"])
    oof_nc, _ = M.fit_predict_gbm_oof(X_nc, y)

    # ---------------------------------------------------------------- 6
    banner("6. LEADERBOARD")
    results = [
        ev.evaluate(y, M.baseline_zero(summary), "baseline: predict zero"),
        ev.evaluate(y, M.baseline_past_revenue(summary), "baseline: past 12m revenue"),
        ev.evaluate(y, M.baseline_annualised_rate(summary), "baseline: annualised run-rate"),
        ev.evaluate(y, M.baseline_freq_x_monetary(summary), "baseline: RFM freq x monetary"),
        ev.evaluate(y, btyd.clv.to_numpy(), "BG/NBD + Gamma-Gamma"),
        ev.evaluate(y, oof_nc, "GBM Tweedie (no segments)"),
        ev.evaluate(y, oof, "GBM Tweedie (+ segments)"),
    ]
    lb = ev.leaderboard(results)
    print(ev.format_leaderboard(lb))
    print(f"\nTop-decile capture ceiling (perfect foresight): {results[0]['top10_ceiling']:.3f}")
    print("Pred/Actual is a LEVEL check: 1.0 = correctly calibrated in absolute terms.")

    print("\nGains table - BG/NBD + Gamma-Gamma:")
    print(ev.gains_table(y, btyd.clv.to_numpy()).to_string())
    print("\nGains table - GBM Tweedie (+ segments):")
    print(ev.gains_table(y, oof).to_string())

    # ---------------------------------------------------------------- 7
    banner("7. THE DECISION: WHO DO WE CONTACT, AND IS IT WORTH IT?")
    p_churn, auc = M.fit_predict_churn_oof(X, target.active_holdout.to_numpy())
    print(f"Churn propensity model (needed for the value-at-risk policy): AUC {auc:.3f}")
    print(f"\nScenario: {econ.GROSS_MARGIN:.0%} margin, GBP {econ.CONTACT_COST:.2f} per contact, "
          f"{econ.UPLIFT:.0%} assumed uplift")
    print(f"  -> break-even predicted value = GBP {econ.breakeven_value():.0f}")
    print("  Margin/cost/uplift are ASSUMED scenario parameters, not estimated from")
    print("  this data. Realised revenue inside the contacted set is measured.")

    econ_preds = {
        "GBM Tweedie": oof,
        "past 12m revenue": M.baseline_past_revenue(summary),
        "BG/NBD + Gamma-Gamma": btyd.clv.to_numpy(),
    }
    print("\n--- Threshold rule: contact iff pred x margin x uplift > cost ---")
    print("(consumes the LEVEL of predictions, so miscalibration is punished)")
    print(econ.compare_threshold_policies(y, econ_preds).to_string())

    print("\n--- Top-k rule: contact the best k (consumes ranking only) ---")
    print(econ.compare_policies(
        y, {**econ_preds, "value-at-risk": econ.value_at_risk_score(oof, p_churn)}
    ).to_string())

    print("\n--- Sensitivity of the GBM policy to the assumed parameters ---")
    print(econ.sensitivity(y, oof).to_string(index=False))

    # ---------------------------------------------------------------- 8
    banner("8. PERSIST")
    preds = pd.DataFrame({
        "clv_btyd": btyd.clv, "p_alive": btyd.p_alive,
        "exp_transactions": btyd.exp_transactions, "exp_order_value": btyd.exp_order_value,
        "clv_gbm": oof, "p_churn": p_churn, "cluster": labels, "rfm_segment": scored.rfm_segment,
        "rfm_score": scored.rfm_score,
        "actual_holdout_revenue": target.revenue_holdout,
        "returned_in_holdout": target.active_holdout,
    })
    preds.to_csv(C.REPORTS / "customer_predictions.csv")
    lb.to_csv(C.REPORTS / "leaderboard.csv")
    seg.profile(rfm, labels, target).to_csv(C.REPORTS / "segment_profile.csv")
    imp.to_csv(C.REPORTS / "feature_importance.csv", header=["gain"])
    print(f"Wrote 4 files to {C.REPORTS}")

    try:
        from src.viz import make_all
        make_all(summary, target, btyd, oof, labels, rfm, y, lb)
        print(f"Wrote figures to {C.FIGURES}")
    except Exception as e:  # plotting is optional, never fail the pipeline on it
        print(f"(figures skipped: {type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
