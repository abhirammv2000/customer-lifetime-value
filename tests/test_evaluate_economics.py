"""Metrics and campaign economics, checked against hand-computed answers."""
from __future__ import annotations

import numpy as np
import pytest

from src import economics as econ
from src.evaluate import decile_capture, evaluate, gains_table


class TestDecileCapture:
    def test_perfect_ranking_captures_the_ceiling(self):
        y = np.array([100.0, 50, 25, 10, 5, 4, 3, 2, 1, 0])
        # Top 10% = 1 customer = the 100, out of 200 total.
        assert decile_capture(y, y) == pytest.approx(0.5)

    def test_inverted_ranking_captures_the_least(self):
        y = np.array([100.0, 50, 25, 10, 5, 4, 3, 2, 1, 0])
        assert decile_capture(y, -y) == pytest.approx(0.0)

    def test_handles_all_zero_revenue(self):
        y = np.zeros(10)
        assert np.isnan(decile_capture(y, np.arange(10.0)))


class TestEvaluate:
    def test_perfect_prediction(self):
        y = np.array([10.0, 20, 30, 40])
        r = evaluate(y, y, "perfect")
        assert r["MAE"] == 0.0
        assert r["RMSE"] == 0.0
        assert r["spearman"] == pytest.approx(1.0)
        assert r["total_ratio"] == pytest.approx(1.0)

    def test_mae_and_rmse_are_hand_checkable(self):
        y = np.array([0.0, 0.0, 0.0])
        p = np.array([3.0, 4.0, 0.0])
        r = evaluate(y, p, "x")
        assert r["MAE"] == pytest.approx(7 / 3)
        assert r["RMSE"] == pytest.approx(np.sqrt(25 / 3))

    def test_total_ratio_detects_systematic_over_forecast(self):
        y = np.array([100.0, 100.0])
        r = evaluate(y, y * 1.5, "over")
        assert r["total_ratio"] == pytest.approx(1.5)

    def test_spearman_is_nan_for_constant_prediction(self):
        r = evaluate(np.array([1.0, 2, 3]), np.zeros(3), "flat")
        assert np.isnan(r["spearman"])

    def test_ranking_is_scale_invariant(self):
        """Spearman and capture must not move when predictions are rescaled."""
        rng = np.random.default_rng(0)
        y, p = rng.gamma(2, 100, 200), rng.gamma(2, 100, 200)
        a, b = evaluate(y, p, "a"), evaluate(y, p * 7.5, "b")
        assert a["spearman"] == pytest.approx(b["spearman"])
        assert a["top10_capture"] == pytest.approx(b["top10_capture"])
        assert a["total_ratio"] != pytest.approx(b["total_ratio"])


class TestGainsTable:
    def test_deciles_partition_the_revenue(self):
        rng = np.random.default_rng(1)
        y, p = rng.gamma(2, 100, 500), rng.gamma(2, 100, 500)
        g = gains_table(y, p)
        assert g.n.sum() == 500
        assert g.actual_revenue.sum() == pytest.approx(y.sum())
        assert g.cum_pct_revenue.iloc[-1] == pytest.approx(100.0)


class TestEconomics:
    def test_breakeven_value_matches_the_formula(self):
        # cost 3, margin 0.4, uplift 0.02 -> 3 / 0.008 = 375
        assert econ.breakeven_value(0.40, 0.02, 3.00) == pytest.approx(375.0)

    def test_campaign_profit_is_hand_checkable(self):
        y = np.array([1000.0, 500.0, 0.0, 0.0])
        # Contact top 2 by score: revenue 1500 x 0.4 x 0.02 = 12, minus 2 x 3 = 6.
        p = econ.campaign_profit(y, np.array([4.0, 3, 2, 1]), k=2,
                                 margin=0.4, uplift=0.02, cost=3.0)
        assert p == pytest.approx(6.0)

    def test_contacting_nobody_earns_nothing(self):
        y = np.array([100.0, 200.0])
        assert econ.campaign_profit(y, y, k=0) == 0.0

    def test_threshold_rule_punishes_over_forecasting(self):
        """Two models with IDENTICAL ranking but different levels: the
        over-forecaster contacts more people and earns less. This is the
        distinction the whole economics section rests on."""
        rng = np.random.default_rng(2)
        y = rng.gamma(1.5, 400, 1000)
        calibrated = y.copy()
        inflated = y * 3.0

        good = econ.threshold_policy(y, calibrated)
        bad = econ.threshold_policy(y, inflated)

        assert bad["n_contacted"] > good["n_contacted"]
        assert bad["profit"] < good["profit"]
        # Ranking is identical, so the oracle profit must match.
        assert bad["oracle_profit"] == pytest.approx(good["oracle_profit"])
        assert bad["calibration_cost"] > good["calibration_cost"]

    def test_optimal_policy_never_beaten_by_arbitrary_depth(self):
        rng = np.random.default_rng(3)
        y = rng.gamma(1.5, 400, 500)
        best = econ.optimal_policy(y, y)
        for k in (50, 100, 250, 400):
            assert econ.campaign_profit(y, y, k) <= best["profit"] + 1e-6

    def test_value_at_risk_reweights_toward_churners(self):
        value = np.array([100.0, 100.0])
        p_churn = np.array([0.1, 0.9])
        s = econ.value_at_risk_score(value, p_churn)
        assert s[1] > s[0]
