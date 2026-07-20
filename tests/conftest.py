"""Shared fixtures.

`toy_transactions` is a hand-built log with known answers, so the RFM maths can
be checked against arithmetic done by hand rather than against the pipeline's
own output.
"""
from __future__ import annotations

import pandas as pd
import pytest

CALIB_END = pd.Timestamp("2010-06-30")


def _line(invoice, date, customer, revenue, is_return=False):
    return {
        "invoice": invoice, "invoice_date": pd.Timestamp(date),
        "customer_id": customer, "stock_code": "X1", "description": "thing",
        "quantity": -1 if is_return else 1, "price": abs(revenue),
        "revenue": revenue, "is_return": is_return, "country": "United Kingdom",
    }


@pytest.fixture
def toy_transactions() -> pd.DataFrame:
    """Three customers with deliberately different shapes.

    A: 3 calibration orders (100, 200, 300) on Jan 1 / Mar 1 / May 1, plus a
       holdout order. frequency=2, monetary=(200+300)/2=250, recency=120,
       T=180.
    B: 1 calibration order only. frequency=0, monetary=0. Never returns.
    C: 2 calibration orders and a holdout RETURN that nets revenue negative.
    """
    rows = [
        _line("A1", "2010-01-01", "A", 100.0),
        _line("A2", "2010-03-01", "A", 200.0),
        _line("A3", "2010-05-01", "A", 300.0),
        _line("A4", "2010-08-01", "A", 500.0),          # holdout
        _line("B1", "2010-02-01", "B", 50.0),
        _line("C1", "2010-01-15", "C", 400.0),
        _line("C2", "2010-04-15", "C", 600.0),
        _line("C3", "2010-09-01", "C", 100.0),          # holdout purchase
        _line("C4", "2010-09-15", "C", -900.0, True),   # holdout return
    ]
    return pd.DataFrame(rows).sort_values("invoice_date").reset_index(drop=True)
