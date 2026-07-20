"""Central configuration: paths, split dates, cleaning rules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
FIGURES = REPORTS / "figures"

RAW_XLSX = DATA_RAW / "online_retail_II.xlsx"
RAW_PARQUET = DATA_RAW / "online_retail_II.parquet"
CLEAN_PARQUET = DATA_PROC / "transactions_clean.parquet"

for _p in (DATA_RAW, DATA_PROC, REPORTS, FIGURES, ARTIFACTS):
    _p.mkdir(parents=True, exist_ok=True)

# --- Temporal split -------------------------------------------------------
# Dataset spans 2009-12-01 .. 2011-12-09.
# Calibration: all history up to CALIB_END. Holdout: the following 365 days.
# Every model sees ONLY calibration data; the holdout is the ground truth for
# "revenue this customer generates over the next 12 months".
CALIB_END = "2010-12-09"
HOLDOUT_END = "2011-12-09"
HOLDOUT_DAYS = 365

# --- Cleaning -------------------------------------------------------------
# Stock codes that are accounting artifacts, not products or shipping.
# Kept deliberately: POST / DOT / C2 (carriage is real customer revenue) and
# D (discounts, which legitimately net revenue down).
ADMIN_STOCK_CODES = {
    "ADJUST", "ADJUST2", "BANK CHARGES", "B", "AMAZONFEE",
    "TEST001", "TEST002", "gift_0001_10", "gift_0001_20",
    "gift_0001_30", "gift_0001_40", "gift_0001_50",
}

RANDOM_STATE = 42
