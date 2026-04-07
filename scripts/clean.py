"""
scripts/clean.py
----------------
Validates and cleans raw price CSVs from data/raw/.
Outputs cleaned CSVs to data/clean/.

Key lessons from Project 1 applied here:
  - This is the mandatory step between ingest and DB load
  - NaN → None conversion happens in load_db.py, but we do
    forward-fill gaps and flag suspicious outliers here
  - We also validate that all expected columns are present
    before load_db.py tries to use them
"""

import sys
import logging
from pathlib import Path

import pandas as pd
import numpy as np
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")

COMMODITIES = ["BZ_F", "TTF_F", "CC_F", "ZC_F"]  # filename stems (= replaced with _)

REQUIRED_COLUMNS = {"symbol", "commodity_name", "price_date", "close"}
# close is the minimum required price column; others are optional

# Outlier detection: flag if daily return exceeds this threshold (absolute log return)
MAX_LOG_RETURN = 0.30   # 30% single-day move → flag as suspicious


def safe_last(df: pd.DataFrame, col: str):
    """
    Lesson from Project 1: never call .iloc[-1] without checking length.
    Returns None if df is empty or col is missing.
    """
    if df.empty or col not in df.columns:
        return None
    return df[col].iloc[-1]


def load_raw(symbol_stem: str) -> pd.DataFrame:
    path = RAW_DIR / f"{symbol_stem}_raw.csv"
    if not path.exists():
        log.warning(f"Raw file not found: {path} — skipping")
        return pd.DataFrame()

    df = pd.read_csv(path)
    log.info(f"{symbol_stem}: loaded {len(df)} raw rows")
    return df


def validate_columns(df: pd.DataFrame, symbol_stem: str) -> bool:
    """Check that required columns are present after normalisation."""
    # Normalise column names: lowercase, strip spaces
    df.columns = [c.lower().strip() for c in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        log.error(f"{symbol_stem}: missing required columns: {missing}")
        log.error(f"  Available columns: {list(df.columns)}")
        return False
    return True


def clean_symbol(df: pd.DataFrame, symbol_stem: str) -> pd.DataFrame:
    """
    Full cleaning pipeline for one commodity.
    Returns cleaned DataFrame or empty DataFrame on fatal error.
    """
    if df.empty:
        return df

    # ── 1. Normalise column names ─────────────────────────────
    df.columns = [c.lower().strip() for c in df.columns]

    # Alias 'adj close' or 'close_price' to 'close' if needed
    if "close" not in df.columns:
        for alias in ["adj close", "close_price", "adj_close"]:
            if alias in df.columns:
                df = df.rename(columns={alias: "close"})
                log.info(f"{symbol_stem}: renamed '{alias}' → 'close'")
                break

    if not validate_columns(df, symbol_stem):
        return pd.DataFrame()

    # ── 2. Parse and sort dates ───────────────────────────────
    df["price_date"] = pd.to_datetime(df["price_date"]).dt.date
    df = df.sort_values("price_date").reset_index(drop=True)

    # ── 3. Remove duplicate dates ─────────────────────────────
    before = len(df)
    df = df.drop_duplicates(subset=["price_date"], keep="last")
    dupes = before - len(df)
    if dupes > 0:
        log.info(f"{symbol_stem}: removed {dupes} duplicate date rows")

    # ── 4. Remove rows where close is null or zero ─────────────
    before = len(df)
    df = df[df["close"].notna() & (df["close"] > 0)]
    dropped = before - len(df)
    if dropped > 0:
        log.info(f"{symbol_stem}: dropped {dropped} rows with null/zero close price")

    if df.empty:
        log.error(f"{symbol_stem}: no valid rows remain after close filter")
        return pd.DataFrame()

    # ── 5. Forward-fill OHLCV gaps (weekends / holidays) ──────
    # Create a complete date range and forward-fill
    date_range = pd.date_range(
        start=df["price_date"].min(),
        end=df["price_date"].max(),
        freq="B",  # business days only
    ).date

    df_full = pd.DataFrame({"price_date": date_range})
    df_full["price_date"] = pd.to_datetime(df_full["price_date"]).dt.date
    df["price_date"] = pd.to_datetime(df["price_date"]).dt.date

    df = df_full.merge(df, on="price_date", how="left")

    # Forward fill price columns
    price_cols = [c for c in ["open", "high", "low", "close", "volume"] if c in df.columns]
    df[price_cols] = df[price_cols].ffill()

    # Backfill any leading NaN (start of series)
    df[price_cols] = df[price_cols].bfill()

    # Fill metadata columns
    for col in ["symbol", "commodity_name"]:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()

    filled_count = df[price_cols].isna().sum().sum()
    if filled_count > 0:
        log.warning(f"{symbol_stem}: {filled_count} remaining NaN values after fill — inspect data")

    # ── 6. Outlier detection (flag only, don't remove) ─────────
    df["log_return"] = np.log(df["close"] / df["close"].shift(1))
    outliers = df[df["log_return"].abs() > MAX_LOG_RETURN]
    if not outliers.empty:
        log.warning(
            f"{symbol_stem}: {len(outliers)} suspicious daily moves (>{MAX_LOG_RETURN*100:.0f}%):"
        )
        for _, row in outliers.iterrows():
            log.warning(
                f"  {row['price_date']}: close={row['close']:.2f}, "
                f"log_return={row['log_return']:.4f}"
            )

    # Drop the helper log_return column (not in DB schema)
    df = df.drop(columns=["log_return"])

    # ── 7. Final null report ───────────────────────────────────
    null_counts = df.isnull().sum()
    null_counts = null_counts[null_counts > 0]
    if not null_counts.empty:
        log.info(f"{symbol_stem}: null counts in cleaned data:\n{null_counts.to_string()}")
    else:
        log.info(f"{symbol_stem}: no nulls in cleaned data ✅")

    log.info(
        f"{symbol_stem}: cleaning complete — {len(df)} rows, "
        f"range {safe_last(df.head(1), 'price_date')} → {safe_last(df, 'price_date')}"
    )

    return df


def save_clean(symbol_stem: str, df: pd.DataFrame) -> None:
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    path = CLEAN_DIR / f"{symbol_stem}_clean.csv"
    df.to_csv(path, index=False)
    log.info(f"{symbol_stem}: saved clean data → {path}")


def clean_all() -> None:
    results = {}
    for symbol_stem in COMMODITIES:
        raw_df = load_raw(symbol_stem)
        if raw_df.empty:
            results[symbol_stem] = "SKIPPED (no raw file)"
            continue

        clean_df = clean_symbol(raw_df, symbol_stem)
        if clean_df.empty:
            results[symbol_stem] = "ERROR (empty after clean)"
            continue

        save_clean(symbol_stem, clean_df)
        results[symbol_stem] = f"OK ({len(clean_df)} rows)"

    log.info("\n── Cleaning Summary ────────────────────────────────")
    for sym, status in results.items():
        log.info(f"  {sym:<10} {status}")
    log.info("────────────────────────────────────────────────────")


if __name__ == "__main__":
    clean_all()
    