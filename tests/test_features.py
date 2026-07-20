"""Feature-engineering correctness, with leakage as the headline concern.

The leakage tests are the most valuable in the suite. Every result in this
project rests on the claim that no feature can see past the calibration
boundary; if that breaks, the leaderboard is meaningless and nothing else
would fail loudly enough to notice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_dataset, holdout_target, ml_features, rfm_summary, split_windows
from tests.conftest import CALIB_END


class TestRFMSummary:
    def test_frequency_is_repeat_count_not_order_count(self, toy_transactions):
        cal, _, _ = split_windows(toy_transactions, CALIB_END, 365)
        s = rfm_summary(cal, CALIB_END)
        # A made 3 calibration orders -> 2 repeats. BG/NBD wants repeats.
        assert s.loc["A", "frequency"] == 2
        assert s.loc["B", "frequency"] == 0
        assert s.loc["C", "frequency"] == 1

    def test_monetary_value_excludes_first_order(self, toy_transactions):
        """Gamma-Gamma conditions on REPEAT spend; including the first order
        biases it. A: orders 100/200/300 -> (200+300)/2 = 250, not 200."""
        cal, _, _ = split_windows(toy_transactions, CALIB_END, 365)
        s = rfm_summary(cal, CALIB_END)
        assert s.loc["A", "monetary_value"] == pytest.approx(250.0)
        assert s.loc["C", "monetary_value"] == pytest.approx(600.0)

    def test_monetary_value_is_zero_for_one_time_buyers(self, toy_transactions):
        cal, _, _ = split_windows(toy_transactions, CALIB_END, 365)
        s = rfm_summary(cal, CALIB_END)
        assert s.loc["B", "monetary_value"] == 0.0

    def test_recency_and_T_are_ages_in_days(self, toy_transactions):
        cal, _, _ = split_windows(toy_transactions, CALIB_END, 365)
        s = rfm_summary(cal, CALIB_END)
        # A: first Jan 1, last May 1 -> recency 120; T to Jun 30 -> 180.
        assert s.loc["A", "recency"] == 120
        assert s.loc["A", "T"] == 180
        # A one-time buyer has recency 0 by definition, not T.
        assert s.loc["B", "recency"] == 0


class TestHoldoutTarget:
    def test_returns_net_revenue_down(self, toy_transactions):
        """C buys 100 then returns 900 in the holdout -> raw -800."""
        cal, hold, _ = split_windows(toy_transactions, CALIB_END, 365)
        s = rfm_summary(cal, CALIB_END)
        t = holdout_target(hold, s.index)
        assert t.loc["C", "revenue_holdout_raw"] == pytest.approx(-800.0)

    def test_target_is_floored_at_zero_but_raw_is_kept(self, toy_transactions):
        cal, hold, _ = split_windows(toy_transactions, CALIB_END, 365)
        t = holdout_target(hold, rfm_summary(cal, CALIB_END).index)
        assert t.loc["C", "revenue_holdout"] == 0.0
        assert t.loc["C", "revenue_holdout_raw"] < 0

    def test_absent_customers_get_zero_not_nan(self, toy_transactions):
        cal, hold, _ = split_windows(toy_transactions, CALIB_END, 365)
        t = holdout_target(hold, rfm_summary(cal, CALIB_END).index)
        assert t.loc["B", "revenue_holdout"] == 0.0
        assert t.loc["B", "active_holdout"] == 0
        assert not t.isna().any().any()

    def test_returns_do_not_count_as_purchase_events(self, toy_transactions):
        """C has one holdout purchase and one holdout return -> 1 order."""
        cal, hold, _ = split_windows(toy_transactions, CALIB_END, 365)
        t = holdout_target(hold, rfm_summary(cal, CALIB_END).index)
        assert t.loc["C", "orders_holdout"] == 1


class TestNoLeakage:
    """Features must be invariant to anything after the calibration boundary."""

    def test_features_ignore_holdout_transactions(self, toy_transactions):
        cal, _, _ = split_windows(toy_transactions, CALIB_END, 365)
        s = rfm_summary(cal, CALIB_END)
        baseline = ml_features(cal, s, CALIB_END)

        # Inflate every holdout transaction wildly. If any feature reads the
        # future, this moves it.
        tampered = toy_transactions.copy()
        post = tampered.invoice_date > CALIB_END
        tampered.loc[post, "revenue"] *= 1000
        cal2, _, _ = split_windows(tampered, CALIB_END, 365)
        after = ml_features(cal2, rfm_summary(cal2, CALIB_END), CALIB_END)

        pd.testing.assert_frame_equal(baseline, after)

    def test_adding_future_customers_does_not_change_cohort(self, toy_transactions):
        s1, f1, _ = build_dataset(toy_transactions, CALIB_END, 365)
        extra = toy_transactions.copy()
        new = extra.iloc[[0]].copy()
        new["customer_id"] = "ZZZ"
        new["invoice_date"] = pd.Timestamp("2010-09-20")  # holdout only
        s2, f2, _ = build_dataset(pd.concat([extra, new]), CALIB_END, 365)

        assert "ZZZ" not in s2.index, "holdout-only customer leaked into the cohort"
        pd.testing.assert_frame_equal(f1, f2)

    def test_split_windows_boundary_is_inclusive_left(self, toy_transactions):
        """A transaction exactly at calib_end belongs to calibration."""
        df = toy_transactions.copy()
        df.loc[0, "invoice_date"] = CALIB_END
        cal, hold, _ = split_windows(df, CALIB_END, 365)
        assert (cal.invoice_date <= CALIB_END).all()
        assert (hold.invoice_date > CALIB_END).all()

    def test_horizon_bounds_the_holdout(self, toy_transactions):
        """A 30-day horizon must exclude the September transactions."""
        _, hold, _ = split_windows(toy_transactions, CALIB_END, 30)
        assert (hold.invoice_date <= CALIB_END + pd.Timedelta(days=30)).all()
        assert len(hold) == 0  # nothing falls in July


class TestFeatureHygiene:
    def test_no_nan_or_inf(self, toy_transactions):
        _, f, _ = build_dataset(toy_transactions, CALIB_END, 365)
        assert np.isfinite(f.to_numpy()).all()

    def test_features_align_with_cohort(self, toy_transactions):
        s, f, t = build_dataset(toy_transactions, CALIB_END, 365)
        assert list(s.index) == list(f.index) == list(t.index)
