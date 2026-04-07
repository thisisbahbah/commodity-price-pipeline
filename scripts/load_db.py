"""
scripts/load_db.py
------------------
Loads cleaned CSVs from data/clean/ into Neon PostgreSQL.

Key lessons from Project 1 applied here:
  - All float NaN → None before ANY PostgreSQL insert
    Use: df[col].where(df[col].notna(), other=None)
  - Use UPSERT (ON CONFLICT DO UPDATE) so re-runs are idempotent
  - Always verify row count after insert
"""

import os
import sys
import logging
from pathlib import Path

import pandas as pd
import numpy as np
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

CLEAN_DIR = Path("data/clean")
COMMODITIES = ["BZ_F", "TTF_F", "CC_F", "ZC_F"]

DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL:
    log.error("DATABASE_URL not set in .env — aborting")
    sys.exit(1)


def get_connection():
    return psycopg2.connect(DATABASE_URL, sslmode="require")


def nan_to_none(value):
    """
    PROJECT 1 LESSON: PostgreSQL refuses float NaN.
    Use this on every value before insert.
    """
    if value is None:
        return None
    try:
        if np.isnan(float(value)):
            return None
    except (TypeError, ValueError):
        pass
    return value


def series_nan_to_none(series: pd.Series) -> pd.Series:
    """
    PROJECT 1 LESSON: the .where() pattern for bulk NaN→None conversion.
    Never: df[col].fillna(None) — that doesn't actually produce Python None.
    Always: df[col].where(df[col].notna(), other=None)
    """
    return series.where(series.notna(), other=None)


def load_prices(symbol_stem: str, conn) -> int:
    """
    Load commodity_prices rows from cleaned CSV.
    Returns number of rows upserted.
    """
    path = CLEAN_DIR / f"{symbol_stem}_clean.csv"
    if not path.exists():
        log.warning(f"{symbol_stem}: clean file not found — skipping")
        return 0

    df = pd.read_csv(path)
    log.info(f"{symbol_stem}: loading {len(df)} rows into commodity_prices")

    # ── Map DataFrame columns to DB schema columns ─────────────
    col_map = {
        "price_date":     "price_date",
        "symbol":         "symbol",
        "commodity_name": "commodity_name",
        "open":           "open_price",
        "high":           "high_price",
        "low":            "low_price",
        "close":          "close_price",
        "volume":         "volume",
    }

    for df_col in ["symbol", "commodity_name", "price_date", "close"]:
        if df_col not in df.columns:
            log.error(f"{symbol_stem}: required column '{df_col}' missing in clean CSV")
            return 0

    # Apply NaN→None to all numeric columns
    for col in ["open", "high", "low", "close", "volume"]:
        if col in df.columns:
            df[col] = series_nan_to_none(df[col])

    rows = []
    for _, row in df.iterrows():
        rows.append((
            row["symbol"],
            row["commodity_name"],
            row["price_date"],
            nan_to_none(row.get("open")),
            nan_to_none(row.get("high")),
            nan_to_none(row.get("low")),
            nan_to_none(row["close"]),
            nan_to_none(row.get("volume")),
        ))

    sql = """
        INSERT INTO commodity_prices
            (symbol, commodity_name, price_date, open_price, high_price, low_price,
             close_price, volume)
        VALUES %s
        ON CONFLICT (symbol, price_date)
        DO UPDATE SET
            commodity_name = EXCLUDED.commodity_name,
            open_price     = EXCLUDED.open_price,
            high_price     = EXCLUDED.high_price,
            low_price      = EXCLUDED.low_price,
            close_price    = EXCLUDED.close_price,
            volume         = EXCLUDED.volume
    """

    with conn.cursor() as cur:
        execute_values(cur, sql, rows, page_size=500)
        conn.commit()

    # Verify
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM commodity_prices WHERE symbol = %s",
            (df["symbol"].iloc[0],),
        )
        total = cur.fetchone()[0]

    log.info(f"{symbol_stem}: upserted {len(rows)} rows. Total in DB: {total}")
    return len(rows)


def verify_all(conn) -> None:
    """Print a quick verification summary after all loads."""
    with conn.cursor() as cur:
        cur.execute("""
            SELECT symbol, commodity_name, COUNT(*) AS rows,
                   MIN(price_date) AS earliest, MAX(price_date) AS latest
            FROM commodity_prices
            GROUP BY symbol, commodity_name
            ORDER BY symbol
        """)
        rows = cur.fetchall()

    log.info("\n── Database Verification ───────────────────────────")
    log.info(f"{'Symbol':<10} {'Name':<25} {'Rows':>6}  {'Earliest':<12} {'Latest'}")
    log.info("─" * 70)
    for r in rows:
        log.info(f"{r[0]:<10} {r[1]:<25} {r[2]:>6}  {str(r[3]):<12} {r[4]}")
    log.info("────────────────────────────────────────────────────")


def load_all() -> None:
    conn = get_connection()
    try:
        results = {}
        for symbol_stem in COMMODITIES:
            n = load_prices(symbol_stem, conn)
            results[symbol_stem] = f"{n} rows upserted"

        verify_all(conn)

        log.info("\n── Load Summary ────────────────────────────────────")
        for sym, status in results.items():
            log.info(f"  {sym:<10} {status}")
        log.info("────────────────────────────────────────────────────")
    finally:
        conn.close()


if __name__ == "__main__":
    load_all()