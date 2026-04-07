"""
scripts/predict.py
------------------
Loads the champion model for each (symbol, model_type) and
generates a 7-day forward forecast. Writes results to
the predictions table in Neon.

Run after train.py:
    python scripts/predict.py

Champion model is determined by lowest MAE in model_runs table.
We use ARIMA re-fit as the primary serving model (fastest, no
stored artifact needed). Prophet and LSTM forecasts are also
generated for leaderboard comparison.

PROJECT 1 LESSON: NaN → None before every DB insert.
"""

import os
import sys
import logging
import warnings
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
from dotenv import load_dotenv

warnings.filterwarnings("ignore")
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

DATABASE_URL = os.environ.get("DATABASE_URL")
FORECAST_HORIZON = 7       # days ahead to forecast
ARIMA_ORDER = (5, 1, 0)
LSTM_LOOKBACK = 30

COMMODITIES = {
    "BZ=F": "Brent Crude Oil",
    "TTF=F": "TTF Natural Gas",
    "CC=F": "Cocoa",
    "ZC=F": "Corn",
}


def safe_last(series, default=None):
    """PROJECT 1 LESSON: safe .iloc[-1] wrapper."""
    if series is None or len(series) == 0:
        return default
    return series.iloc[-1]


def get_connection():
    return psycopg2.connect(DATABASE_URL, sslmode="require")


def nan_to_none(v):
    try:
        if np.isnan(float(v)):
            return None
    except (TypeError, ValueError):
        pass
    return v


def load_prices(symbol: str, conn) -> pd.Series:
    df = pd.read_sql(
        "SELECT price_date, close_price FROM commodity_prices "
        "WHERE symbol = %s ORDER BY price_date ASC",
        conn, params=(symbol,),
    )
    df["price_date"] = pd.to_datetime(df["price_date"])
    df = df.set_index("price_date")
    return df["close_price"].astype(float)


def get_champion_run_id(symbol: str, model_name: str, conn) -> str | None:
    with conn.cursor() as cur:
        cur.execute(
            "SELECT mlflow_run_id FROM model_runs "
            "WHERE symbol = %s AND model_name = %s AND is_champion = TRUE "
            "ORDER BY trained_at DESC LIMIT 1",
            (symbol, model_name),
        )
        row = cur.fetchone()
    return row[0] if row else None


def forecast_arima(series: pd.Series, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Refit ARIMA on full series and forecast `horizon` steps.
    Returns (point_forecasts, lower_80, upper_80).
    """
    from statsmodels.tsa.arima.model import ARIMA

    model = ARIMA(series.values, order=ARIMA_ORDER)
    fit = model.fit()
    fc = fit.get_forecast(steps=horizon)
    mean = fc.predicted_mean
    ci = fc.conf_int(alpha=0.20)  # 80% interval
    return mean, ci[:, 0], ci[:, 1]


def forecast_prophet(series: pd.Series, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refit Prophet on full series and forecast `horizon` steps."""
    from prophet import Prophet

    df = series.reset_index()
    df.columns = ["ds", "y"]
    df["ds"] = pd.to_datetime(df["ds"])

    model = Prophet(
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
    )
    model.fit(df)
    future = model.make_future_dataframe(periods=horizon, freq="B")
    forecast = model.predict(future)
    last_n = forecast.tail(horizon)
    return (
        last_n["yhat"].values,
        last_n["yhat_lower"].values,
        last_n["yhat_upper"].values,
    )


def forecast_lstm(series: pd.Series, horizon: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Refit LSTM on full series and walk-forward forecast `horizon` steps."""
    try:
        from sklearn.preprocessing import MinMaxScaler
        import importlib

        tf = importlib.import_module("tensorflow")
        keras_models = importlib.import_module("tensorflow.keras.models")
        keras_layers = importlib.import_module("tensorflow.keras.layers")
        keras_callbacks = importlib.import_module("tensorflow.keras.callbacks")

        Sequential = keras_models.Sequential
        LSTM = keras_layers.LSTM
        Dense = keras_layers.Dense
        Dropout = keras_layers.Dropout
        EarlyStopping = keras_callbacks.EarlyStopping
    except ImportError:
        log.error("TensorFlow not installed — skipping LSTM forecast")
        return np.array([]), np.array([]), np.array([])

    data = series.values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled = scaler.fit_transform(data)

    X, y = [], []
    for i in range(LSTM_LOOKBACK, len(scaled)):
        X.append(scaled[i - LSTM_LOOKBACK:i, 0])
        y.append(scaled[i, 0])
    X = np.array(X).reshape(-1, LSTM_LOOKBACK, 1)
    y = np.array(y)

    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(LSTM_LOOKBACK, 1)),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    early_stop = EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)
    model.fit(X, y, epochs=30, batch_size=32, callbacks=[early_stop], verbose=0)

    # Walk-forward forecast
    buffer = list(scaled[-LSTM_LOOKBACK:].flatten())
    preds_scaled = []
    for _ in range(horizon):
        seq = np.array(buffer[-LSTM_LOOKBACK:]).reshape(1, LSTM_LOOKBACK, 1)
        p = model.predict(seq, verbose=0)[0, 0]
        preds_scaled.append(p)
        buffer.append(p)

    preds = scaler.inverse_transform(
        np.array(preds_scaled).reshape(-1, 1)
    ).flatten()

    # Simple uncertainty: ±2% of predicted value as 80% interval
    lower = preds * 0.98
    upper = preds * 1.02
    return preds, lower, upper


def write_predictions(
    conn,
    symbol: str,
    model_name: str,
    run_id: str,
    series: pd.Series,
    forecasts: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> int:
    """Write forecast rows to predictions table."""
    today = date.today()
    last_date = series.index[-1].date() if not series.empty else today

    # Generate target dates (business days)
    target_dates = []
    d = last_date
    while len(target_dates) < FORECAST_HORIZON:
        d = d + timedelta(days=1)
        if d.weekday() < 5:  # Mon–Fri
            target_dates.append(d)

    rows = []
    for i, target_date in enumerate(target_dates):
        if i >= len(forecasts):
            break
        rows.append((
            symbol,
            model_name,
            run_id,
            today,
            target_date,
            i + 1,
            nan_to_none(float(forecasts[i])),
            nan_to_none(float(lower[i])) if i < len(lower) else None,
            nan_to_none(float(upper[i])) if i < len(upper) else None,
        ))

    sql = """
        INSERT INTO predictions
            (symbol, model_name, model_version, forecast_date, target_date,
             horizon_days, predicted_price, lower_bound, upper_bound)
        VALUES %s
        ON CONFLICT (symbol, model_name, forecast_date, target_date)
        DO UPDATE SET
            predicted_price = EXCLUDED.predicted_price,
            lower_bound     = EXCLUDED.lower_bound,
            upper_bound     = EXCLUDED.upper_bound,
            model_version   = EXCLUDED.model_version
    """

    with conn.cursor() as cur:
        execute_values(cur, sql, rows)
        conn.commit()

    log.info(f"{symbol} {model_name}: wrote {len(rows)} forecast rows")
    return len(rows)


def predict_all() -> None:
    conn = get_connection()
    try:
        for symbol in COMMODITIES:
            log.info(f"\n── Forecasting: {symbol} ──────────────────────────────")
            series = load_prices(symbol, conn)

            if series.empty:
                log.warning(f"{symbol}: no price data in DB — skipping")
                continue

            for model_name in ["arima", "prophet", "lstm"]:
                run_id = get_champion_run_id(symbol, model_name, conn) or "unversioned"

                try:
                    if model_name == "arima":
                        forecasts, lower, upper = forecast_arima(series, FORECAST_HORIZON)
                    elif model_name == "prophet":
                        forecasts, lower, upper = forecast_prophet(series, FORECAST_HORIZON)
                    elif model_name == "lstm":
                        forecasts, lower, upper = forecast_lstm(series, FORECAST_HORIZON)

                    if len(forecasts) == 0:
                        log.warning(f"{symbol} {model_name}: no forecasts generated — skipping")
                        continue

                    write_predictions(conn, symbol, model_name, run_id, series, forecasts, lower, upper)

                except Exception as e:
                    log.error(f"{symbol} {model_name}: FAILED — {e}", exc_info=True)

    finally:
        conn.close()

    log.info("\n✅ Prediction run complete.")


if __name__ == "__main__":
    predict_all()