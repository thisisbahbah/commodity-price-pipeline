"""
scripts/detect_drift.py
-----------------------
Monitors model prediction error over a rolling window.
Compares rolling MAE against the baseline MAE from training.

Logic:
  - Compute 7-day rolling MAE for each (symbol, model) pair
  - If rolling MAE > baseline_mae * WARNING_THRESHOLD → WARNING alert
  - If rolling MAE > baseline_mae * CRITICAL_THRESHOLD → CRITICAL alert
  - Write alerts to drift_alerts table
  - Log a retraining recommendation to console

Run daily after predict.py:
    python scripts/detect_drift.py
"""

import os
import sys
import logging
from datetime import date, timedelta

import numpy as np
import pandas as pd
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

DATABASE_URL = os.environ.get("DATABASE_URL")

# Drift thresholds: multipliers over baseline MAE
WARNING_THRESHOLD = 1.5    # rolling MAE > 1.5x baseline → WARNING
CRITICAL_THRESHOLD = 2.0   # rolling MAE > 2.0x baseline → CRITICAL
ROLLING_WINDOW = 7         # days

COMMODITIES = ["BZ=F", "TTF=F", "CC=F", "ZC=F"]
MODELS = ["arima", "prophet", "lstm"]


def get_connection():
    return psycopg2.connect(DATABASE_URL, sslmode="require")


def get_baseline_mae(symbol: str, model_name: str, conn) -> float | None:
    """Get MAE from the current champion model run."""
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT mae FROM model_runs
            WHERE symbol = %s AND model_name = %s AND is_champion = TRUE
            ORDER BY trained_at DESC LIMIT 1
            """,
            (symbol, model_name),
        )
        row = cur.fetchone()
    return float(row[0]) if row and row[0] is not None else None


def get_recent_errors(symbol: str, model_name: str, conn, days: int = 30) -> pd.DataFrame:
    """
    Pull actual vs predicted prices for the last N days.
    Returns DataFrame with columns: target_date, abs_error.
    """
    since = date.today() - timedelta(days=days)
    df = pd.read_sql(
        """
        SELECT
            p.target_date,
            p.predicted_price,
            cp.close_price AS actual_price,
            ABS(p.predicted_price - cp.close_price) AS abs_error
        FROM predictions p
        JOIN commodity_prices cp
            ON p.symbol = cp.symbol
            AND p.target_date = cp.price_date
        WHERE p.symbol = %s
          AND p.model_name = %s
          AND p.target_date >= %s
          AND p.horizon_days = 1
        ORDER BY p.target_date ASC
        """,
        conn,
        params=(symbol, model_name, since),
    )
    return df


def compute_rolling_mae(errors_df: pd.DataFrame, window: int) -> pd.DataFrame:
    """Compute rolling MAE over a given window."""
    if errors_df.empty:
        return pd.DataFrame()
    df = errors_df.copy()
    df["rolling_mae"] = df["abs_error"].rolling(window=window, min_periods=3).mean()
    return df


def write_alert(
    conn,
    symbol: str,
    model_name: str,
    alert_date: date,
    rolling_mae: float,
    baseline_mae: float,
    threshold_used: float,
    alert_level: str,
) -> None:
    pct_degradation = (rolling_mae - baseline_mae) / baseline_mae * 100

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO drift_alerts
                (symbol, model_name, alert_date, rolling_mae, mae_threshold,
                 baseline_mae, pct_degradation, alert_level, retraining_triggered)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT DO NOTHING
            """,
            (
                symbol, model_name, alert_date,
                rolling_mae, threshold_used * baseline_mae,
                baseline_mae, pct_degradation,
                alert_level,
                alert_level == "CRITICAL",
            ),
        )
        conn.commit()


def check_drift_for(symbol: str, model_name: str, conn) -> dict:
    """
    Run drift check for one (symbol, model_name) pair.
    Returns status dict.
    """
    baseline_mae = get_baseline_mae(symbol, model_name, conn)
    if baseline_mae is None:
        return {"symbol": symbol, "model": model_name, "status": "NO_BASELINE"}

    errors_df = get_recent_errors(symbol, model_name, conn)
    if errors_df.empty:
        return {"symbol": symbol, "model": model_name, "status": "NO_DATA"}

    rolling_df = compute_rolling_mae(errors_df, ROLLING_WINDOW)
    if rolling_df.empty or rolling_df["rolling_mae"].isna().all():
        return {"symbol": symbol, "model": model_name, "status": "INSUFFICIENT_DATA"}

    latest_rolling_mae = rolling_df["rolling_mae"].dropna()
    if latest_rolling_mae.empty:
        return {"symbol": symbol, "model": model_name, "status": "INSUFFICIENT_DATA"}

    latest_mae = float(latest_rolling_mae.iloc[-1])
    latest_date = rolling_df.iloc[-1]["target_date"]

    # Determine alert level
    if latest_mae > baseline_mae * CRITICAL_THRESHOLD:
        alert_level = "CRITICAL"
    elif latest_mae > baseline_mae * WARNING_THRESHOLD:
        alert_level = "WARNING"
    else:
        alert_level = "OK"

    pct_change = (latest_mae - baseline_mae) / baseline_mae * 100

    log.info(
        f"{symbol:8} {model_name:8} | baseline_mae={baseline_mae:.4f} | "
        f"rolling_mae={latest_mae:.4f} | delta={pct_change:+.1f}% | [{alert_level}]"
    )

    if alert_level in ("WARNING", "CRITICAL"):
        threshold = WARNING_THRESHOLD if alert_level == "WARNING" else CRITICAL_THRESHOLD
        write_alert(conn, symbol, model_name, latest_date, latest_mae, baseline_mae, threshold, alert_level)

        if alert_level == "CRITICAL":
            log.warning(
                f"⚠️  CRITICAL DRIFT: {symbol} / {model_name} — MAE has degraded "
                f"{pct_change:.1f}% above baseline. RETRAINING RECOMMENDED."
            )

    return {
        "symbol": symbol,
        "model": model_name,
        "baseline_mae": baseline_mae,
        "rolling_mae": latest_mae,
        "pct_degradation": pct_change,
        "status": alert_level,
    }


def detect_all() -> None:
    conn = get_connection()
    results = []

    log.info("\n── Drift Detection Report ──────────────────────────────────────")
    log.info(f"{'Symbol':<10} {'Model':<10} {'Baseline MAE':>14} {'Rolling MAE':>13} {'Δ%':>8}  Status")
    log.info("─" * 70)

    try:
        for symbol in COMMODITIES:
            for model_name in MODELS:
                result = check_drift_for(symbol, model_name, conn)
                results.append(result)
    finally:
        conn.close()

    # Summary
    n_warnings = sum(1 for r in results if r.get("status") == "WARNING")
    n_critical = sum(1 for r in results if r.get("status") == "CRITICAL")
    n_ok = sum(1 for r in results if r.get("status") == "OK")

    log.info("\n── Summary ─────────────────────────────────────────────────────")
    log.info(f"  ✅ OK:       {n_ok}")
    log.info(f"  ⚠️  WARNING:  {n_warnings}")
    log.info(f"  🔴 CRITICAL: {n_critical}")

    if n_critical > 0:
        log.warning("\n🔴 CRITICAL DRIFT DETECTED — run scripts/train.py to retrain affected models")
    elif n_warnings > 0:
        log.warning("\n⚠️  WARNING — Monitor closely; consider retraining soon")
    else:
        log.info("\n✅ All models within acceptable drift bounds")


if __name__ == "__main__":
    detect_all()