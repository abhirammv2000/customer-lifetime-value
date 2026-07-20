"""Load and clean the UCI Online Retail II transaction log."""
from __future__ import annotations

import pandas as pd

from . import config as C


def load_raw() -> pd.DataFrame:
    """Read both Excel sheets once, then cache as parquet."""
    if C.RAW_PARQUET.exists():
        return pd.read_parquet(C.RAW_PARQUET)

    sheets = ["Year 2009-2010", "Year 2010-2011"]
    df = pd.concat(
        [pd.read_excel(C.RAW_XLSX, sheet_name=s) for s in sheets],
        ignore_index=True,
    )
    for col in ["Invoice", "StockCode", "Description", "Country"]:
        df[col] = df[col].astype("string")
    df.to_parquet(C.RAW_PARQUET, index=False)
    return df


def clean(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Apply cleaning rules, logging how many rows each one removes.

    Returns a tidy transaction log with one row per line item and a
    `revenue` column. Return/cancellation lines are KEPT (they net revenue
    down, which is the honest treatment for lifetime value) but flagged via
    `is_return` so they are never counted as purchase events.
    """
    log: list[tuple[str, int]] = []
    n0 = len(df)

    df = df.rename(columns={"Customer ID": "customer_id"}).copy()
    df.columns = [c.strip() for c in df.columns]

    def drop(mask: pd.Series, label: str) -> pd.DataFrame:
        nonlocal df
        removed = int(mask.sum())
        log.append((label, removed))
        return df.loc[~mask]

    df = drop(df.duplicated(), "exact duplicate rows")
    df = drop(df["customer_id"].isna(), "missing customer_id (unattributable)")
    df = drop(df["StockCode"].str.upper().isin(C.ADMIN_STOCK_CODES), "admin/fee stock codes")
    df = drop(df["Price"] <= 0, "non-positive unit price")
    df = drop(df["Quantity"] == 0, "zero quantity")

    df["customer_id"] = df["customer_id"].astype(int).astype(str)
    df["is_return"] = df["Quantity"] < 0
    df["revenue"] = df["Quantity"] * df["Price"]

    df = df.rename(
        columns={
            "Invoice": "invoice",
            "StockCode": "stock_code",
            "Description": "description",
            "Quantity": "quantity",
            "InvoiceDate": "invoice_date",
            "Price": "price",
            "Country": "country",
        }
    )
    df = df[
        ["invoice", "invoice_date", "customer_id", "stock_code", "description",
         "quantity", "price", "revenue", "is_return", "country"]
    ].sort_values("invoice_date").reset_index(drop=True)

    if verbose:
        print(f"Cleaning: {n0:,} raw rows")
        for label, n in log:
            print(f"  - {n:>7,} dropped: {label}")
        print(f"  = {len(df):,} rows kept ({df.customer_id.nunique():,} customers, "
              f"{df.invoice_date.min().date()} .. {df.invoice_date.max().date()})")
        print(f"    of which {df.is_return.sum():,} return lines "
              f"(net revenue impact {df.loc[df.is_return, 'revenue'].sum():,.0f})")
    return df


def get_clean(force: bool = False) -> pd.DataFrame:
    if C.CLEAN_PARQUET.exists() and not force:
        return pd.read_parquet(C.CLEAN_PARQUET)
    df = clean(load_raw())
    df.to_parquet(C.CLEAN_PARQUET, index=False)
    return df
