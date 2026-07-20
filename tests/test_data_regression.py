"""Cleaning rules, plus an end-to-end regression guard on the headline numbers.

The regression test is the one that catches "harmless" refactors that quietly
move results. It needs the real dataset and is marked `slow`; run the fast
suite with `-m "not slow"`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.data import clean

pytestmark = pytest.mark.filterwarnings("ignore")


def _raw(rows):
    return pd.DataFrame(rows).astype({"Invoice": "string", "StockCode": "string",
                                      "Description": "string", "Country": "string"})


def _row(invoice="A1", code="85048", qty=1, price=10.0, cust=123.0, date="2010-01-01"):
    return {"Invoice": invoice, "StockCode": code, "Description": "thing",
            "Quantity": qty, "InvoiceDate": pd.Timestamp(date), "Price": price,
            "Customer ID": cust, "Country": "United Kingdom"}


class TestCleaning:
    def test_drops_rows_without_customer_id(self):
        out = clean(_raw([_row(), _row(cust=np.nan)]), verbose=False)
        assert len(out) == 1

    def test_drops_exact_duplicates(self):
        out = clean(_raw([_row(), _row()]), verbose=False)
        assert len(out) == 1

    def test_drops_admin_stock_codes_but_keeps_postage(self):
        out = clean(_raw([_row(code="BANK CHARGES"), _row(code="POST"),
                          _row(code="AMAZONFEE")]), verbose=False)
        assert set(out.stock_code) == {"POST"}

    def test_drops_non_positive_prices(self):
        out = clean(_raw([_row(price=10.0), _row(price=0.0, invoice="A2")]), verbose=False)
        assert len(out) == 1

    def test_flags_returns_without_dropping_them(self):
        out = clean(_raw([_row(), _row(invoice="C1", qty=-1)]), verbose=False)
        assert len(out) == 2
        assert out.is_return.sum() == 1
        assert (out.loc[out.is_return, "revenue"] < 0).all()

    def test_customer_id_is_stable_string_not_float(self):
        """A float id would render as '123.0' and break joins between runs."""
        out = clean(_raw([_row(cust=123.0)]), verbose=False)
        assert out.customer_id.iloc[0] == "123"

    def test_revenue_is_quantity_times_price(self):
        out = clean(_raw([_row(qty=3, price=7.0)]), verbose=False)
        assert out.revenue.iloc[0] == pytest.approx(21.0)


@pytest.mark.slow
class TestHeadlineRegression:
    """Pin the numbers the README quotes. Tolerances are deliberately tight:
    these should only move when a modelling decision changes, and then the
    README must change with them."""

    @pytest.fixture(scope="class")
    def built(self):
        if not C.CLEAN_PARQUET.exists() and not C.RAW_PARQUET.exists():
            pytest.skip("dataset not present; run `python run_pipeline.py` first")
        from src.data import get_clean
        from src.features import build_dataset
        df = get_clean()
        return build_dataset(df)

    def test_cohort_shape(self, built):
        summary, feats, target = built
        assert len(summary) == 4299
        assert feats.shape[1] == 34

    def test_cohort_composition(self, built):
        summary, _, target = built
        assert (summary.frequency == 0).mean() == pytest.approx(0.330, abs=0.005)
        assert target.active_holdout.mean() == pytest.approx(0.629, abs=0.005)

    def test_top_decile_ceiling(self, built):
        from src.evaluate import decile_capture
        _, _, target = built
        y = target.revenue_holdout.to_numpy()
        assert decile_capture(y, y) == pytest.approx(0.692, abs=0.005)

    def test_bgnbd_assigns_p_alive_one_to_all_one_time_buyers(self, built):
        """The structural artifact the README leads on. If this ever stops
        being exactly 1.0, the claim needs rewriting."""
        from src import models as M
        summary, _, _ = built
        bgf = M.fit_bgnbd(summary)
        ggf, _, _ = M.fit_gamma_gamma(summary)
        btyd = M.predict_bgnbd_gg(summary, bgf, ggf)
        onetime = summary.frequency == 0
        assert (btyd.p_alive[onetime] == 1.0).all()
        assert btyd.clv.notna().all(), "penalizer regression: NaN for one-time buyers"

    def test_naive_baseline_is_hard_to_beat(self, built):
        """The project's central claim. If a change makes the baseline weak,
        it is far more likely a leak was introduced than that the model got
        good."""
        from src import models as M
        from src.evaluate import evaluate
        summary, _, target = built
        y = target.revenue_holdout.to_numpy()
        r = evaluate(y, M.baseline_past_revenue(summary), "past")
        assert r["spearman"] == pytest.approx(0.615, abs=0.01)
        assert r["top10_capture"] == pytest.approx(0.607, abs=0.01)
