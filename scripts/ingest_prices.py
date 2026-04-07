"""
scripts/ingest_prices.py
------------------------
Pull daily OHLCV data for:
  - Brent Crude: BZ=F
  - TTF Natural Gas: TTF=F  (European gas benchmark)
  - Cocoa: CC=F
  - Corn: ZC=F

Uses yfinance (no API key required).
Saves raw CSVs to data/raw/ — one file per symbol.

Lessons from Project 1:
  - This script only downloads. clean.py handles validation.
  - Never write NaN to PostgreSQL — that happens in load_db.py.
"""

import os
import sys
import logging
from datetime import datetime, timedelta
from pathlib import Path

import yfinance as yf
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

# ── Configuration ─────────────────────────────────────────────────────────────

COMMODITIES = {
    "BZ=F": "Brent Crude Oil",
    "TTF=F": "TTF Natural Gas",
    "CC=F": "Cocoa",
    "ZC=F": "Corn",
}

RAW_DIR = Path("data/raw")
# Pull 3 years of history on first run; subsequent runs pull 60-day overlap
LOOKBACK_YEARS = 3
OVERLAP_DAYS = 60  # always re-pull last 60 days to catch corrections


def get_date_range(symbol: str) -> tuple[str, str]:
    """
    If raw file exists, pull only last OVERLAP_DAYS to update it.
    Otherwise pull full LOOKBACK_YEARS history.
    """
    raw_path = RAW_DIR / f"{symbol.replace('=', '_')}_raw.csv"
    end = datetime.today().strftime("%Y-%m-%d")

    if raw_path.exists():
        start = (datetime.today() - timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")
        log.info(f"{symbol}: file exists, pulling last {OVERLAP_DAYS} days ({start} → {end})")
    else:
        start = (datetime.today() - timedelta(days=365 * LOOKBACK_YEARS)).strftime("%Y-%m-%d")
        log.info(f"{symbol}: first run, pulling {LOOKBACK_YEARS} years ({start} → {end})")

    return start, end


def download_symbol(symbol: str, name: str) -> pd.DataFrame:
    """
    Download OHLCV for one symbol via yfinance.
    Returns raw DataFrame with a 'symbol' and 'commodity_name' column added.
    """
    start, end = get_date_range(symbol)

    log.info(f"Downloading {name} ({symbol}) ...")
    df = yf.download(
        symbol,
        start=start,
        end=end,
        progress=False,
        auto_adjust=True,   # adjust for splits/dividends
    )

    if df.empty:
        log.warning(f"{symbol}: yfinance returned empty DataFrame — check symbol or market hours")
        return pd.DataFrame()

    # yfinance returns MultiIndex columns when downloading single ticker with auto_adjust
    # Flatten if needed
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]

    df = df.reset_index()
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]

    # Rename 'date' if it appears as index reset
    if "date" not in df.columns and "index" in df.columns:
        df = df.rename(columns={"index": "date"})
    if "price_date" not in df.columns and "date" in df.columns:
        df = df.rename(columns={"date": "price_date"})

    df["symbol"] = symbol
    df["commodity_name"] = name

    # Ensure price_date is a date, not datetime
    df["price_date"] = pd.to_datetime(df["price_date"]).dt.date

    log.info(f"{symbol}: downloaded {len(df)} rows, columns: {list(df.columns)}")
    return df


def merge_with_existing(symbol: str, new_df: pd.DataFrame) -> pd.DataFrame:
    """
    If an existing raw CSV is present, merge new_df on top (new rows win on overlap).
    """
    raw_path = RAW_DIR / f"{symbol.replace('=', '_')}_raw.csv"

    if not raw_path.exists() or new_df.empty:
        return new_df

    existing = pd.read_csv(raw_path)
    existing["price_date"] = pd.to_datetime(existing["price_date"]).dt.date

    # Drop existing rows that overlap with new pull, then append
    new_dates = set(new_df["price_date"])
    existing = existing[~existing["price_date"].isin(new_dates)]

    merged = pd.concat([existing, new_df], ignore_index=True)
    merged = merged.sort_values("price_date").drop_duplicates(subset=["price_date"])
    return merged


def save_raw(symbol: str, df: pd.DataFrame) -> None:
    raw_path = RAW_DIR / f"{symbol.replace('=', '_')}_raw.csv"
    df.to_csv(raw_path, index=False)
    log.info(f"{symbol}: saved {len(df)} rows → {raw_path}")


def ingest_all() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for symbol, name in COMMODITIES.items():
        try:
            new_df = download_symbol(symbol, name)
            if new_df.empty:
                results[symbol] = "SKIPPED (empty)"
                continue
            final_df = merge_with_existing(symbol, new_df)
            save_raw(symbol, final_df)
            results[symbol] = f"OK ({len(final_df)} total rows)"
        except Exception as e:
            log.error(f"{symbol}: FAILED — {e}")
            results[symbol] = f"ERROR: {e}"

    log.info("\n── Ingestion Summary ───────────────────────────────")
    for sym, status in results.items():
        log.info(f"  {sym:<8} {status}")
    log.info("────────────────────────────────────────────────────")


if __name__ == "__main__":
    ingest_all()