"""
scripts/train.py
----------------
Trains ARIMA, Prophet, and LSTM models for each commodity.
Logs all experiments to MLflow (metrics, params, model artifacts).
Marks the best model per (symbol, model_type) as champion in DB.

Run after load_db.py:
    python scripts/train.py

Or train one symbol/model:
    python scripts/train.py --symbol BZ=F --model lstm
"""

import os
import sys
import json
import logging
import argparse
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import psycopg2
import mlflow
import mlflow.sklearn
import mlflow.keras
from dotenv import load_dotenv
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from prophet import Prophet

warnings.filterwarnings("ignore")  # Prophet is chatty
load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

DATABASE_URL = os.environ.get("DATABASE_URL")
MLFLOW_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow/mlflow.db")

COMMODITIES = {
    "BZ=F": "Brent Crude Oil",
    "TTF=F": "TTF Natural Gas",
    "CC=F": "Cocoa",
    "ZC=F": "Corn",
}

MODELS = ["arima", "prophet", "lstm"]

# Training config
TRAIN_SPLIT = 0.85       # 85% train, 15% test
LSTM_LOOKBACK = 30       # sequence length for LSTM
FORECAST_HORIZON = 7     # 7-day ahead forecast
ARIMA_ORDER = (5, 1, 0)  # p, d, q — adequate for most commodity series


def safe_last(df: pd.DataFrame, col: str = None):
    """PROJECT 1 LESSON: never .iloc[-1] without length check."""
    if df is None or df.empty:
        return None
    if col:
        if col not in df.columns:
            return None
        return df[col].iloc[-1]
    return df.iloc[-1]


def get_connection():
    return psycopg2.connect(DATABASE_URL, sslmode="require")


def load_prices_from_db(symbol: str, min_rows: int = 200) -> pd.DataFrame:
    """Pull close price series from Neon for a given symbol."""
    conn = get_connection()
    try:
        df = pd.read_sql(
            """
            SELECT price_date, close_price
            FROM commodity_prices
            WHERE symbol = %s
            ORDER BY price_date ASC
            """,
            conn,
            params=(symbol,),
        )
    finally:
        conn.close()

    if len(df) < min_rows:
        log.warning(f"{symbol}: only {len(df)} rows in DB (need {min_rows}) — skipping")
        return pd.DataFrame()

    df["price_date"] = pd.to_datetime(df["price_date"])
    df = df.set_index("price_date")
    df["close_price"] = df["close_price"].astype(float)
    log.info(f"{symbol}: loaded {len(df)} rows from DB ({df.index.min().date()} → {df.index.max().date()})")
    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    # MAPE: skip zero actuals
    mask = y_true != 0
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.sum() > 0 else None
    return {"mae": float(mae), "rmse": float(rmse), "mape": float(mape) if mape else None}


# ── ARIMA ─────────────────────────────────────────────────────────────────────

def train_arima(df: pd.DataFrame, symbol: str) -> dict:
    """
    Train ARIMA(5,1,0) on close_price.
    Walk-forward validation on test set.
    Returns metrics dict.
    """
    log.info(f"{symbol} ARIMA: starting training")
    series = df["close_price"].values
    n = len(series)
    split = int(n * TRAIN_SPLIT)

    train, test = series[:split], series[split:]
    history = list(train)
    predictions = []

    for i in range(len(test)):
        try:
            model = ARIMA(history, order=ARIMA_ORDER)
            fit = model.fit()
            forecast = fit.forecast(steps=1)[0]
        except Exception as e:
            # If ARIMA fails on a step, use last known value
            log.debug(f"{symbol} ARIMA step {i} failed: {e}")
            forecast = history[-1]
        predictions.append(float(forecast))
        history.append(test[i])

        if (i + 1) % 50 == 0:
            log.info(f"{symbol} ARIMA: {i+1}/{len(test)} test steps done")

    metrics = compute_metrics(np.array(test), np.array(predictions))
    metrics["n_train"] = split
    metrics["n_test"] = len(test)
    metrics["model_type"] = "arima"
    metrics["hyperparams"] = {"order": list(ARIMA_ORDER)}

    log.info(f"{symbol} ARIMA: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, MAPE={metrics.get('mape')}")
    return metrics


# ── Prophet ───────────────────────────────────────────────────────────────────

def train_prophet(df: pd.DataFrame, symbol: str) -> dict:
    """
    Train Facebook Prophet on close_price.
    Uses train/test split; evaluates on holdout set.
    """
    log.info(f"{symbol} Prophet: starting training")
    series = df.reset_index()[["price_date", "close_price"]].copy()
    series.columns = ["ds", "y"]
    series["ds"] = pd.to_datetime(series["ds"])

    n = len(series)
    split = int(n * TRAIN_SPLIT)
    train, test = series.iloc[:split], series.iloc[split:]

    model = Prophet(
        changepoint_prior_scale=0.05,
        seasonality_prior_scale=10.0,
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
    )
    model.fit(train)

    # Predict on test dates
    future = model.make_future_dataframe(periods=len(test), freq="B")
    forecast = model.predict(future)
    preds = forecast.set_index("ds")["yhat"]
    test_preds = preds.loc[test["ds"]].values

    y_true = test["y"].values
    # Align lengths (Prophet may return fewer rows for business day freq)
    min_len = min(len(y_true), len(test_preds))
    y_true = y_true[:min_len]
    test_preds = test_preds[:min_len]

    metrics = compute_metrics(y_true, test_preds)
    metrics["n_train"] = split
    metrics["n_test"] = min_len
    metrics["model_type"] = "prophet"
    metrics["hyperparams"] = {
        "changepoint_prior_scale": 0.05,
        "seasonality_prior_scale": 10.0,
    }

    log.info(f"{symbol} Prophet: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}")
    return metrics


# ── LSTM ──────────────────────────────────────────────────────────────────────

def build_lstm_sequences(series: np.ndarray, lookback: int):
    """Convert 1D price series to (X, y) LSTM sequences."""
    X, y = [], []
    for i in range(lookback, len(series)):
        X.append(series[i - lookback:i, 0])
        y.append(series[i, 0])
    return np.array(X), np.array(y)


def train_lstm(df: pd.DataFrame, symbol: str) -> dict:
    """
    Train LSTM with one hidden layer.
    Input: sequence of LSTM_LOOKBACK close prices.
    Output: next-day price.
    """
    # Lazy import TensorFlow to avoid slow startup when not needed
    try:
        import tensorflow as tf
        Sequential = tf.keras.models.Sequential
        LSTM = tf.keras.layers.LSTM
        Dense = tf.keras.layers.Dense
        Dropout = tf.keras.layers.Dropout
        EarlyStopping = tf.keras.callbacks.EarlyStopping
    except ImportError:
        log.error("TensorFlow not installed. Run: pip install tensorflow-cpu")
        return {}

    log.info(f"{symbol} LSTM: starting training (this may take a few minutes)")

    series = df["close_price"].values.reshape(-1, 1)
    n = len(series)
    split = int(n * TRAIN_SPLIT)

    train_raw = series[:split]
    test_raw = series[split:]

    # Scale to [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    train_scaled = scaler.fit_transform(train_raw)

    # Build sequences
    X_train, y_train = build_lstm_sequences(train_scaled, LSTM_LOOKBACK)
    X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)

    # Build model
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(LSTM_LOOKBACK, 1)),
        Dropout(0.2),
        LSTM(32, return_sequences=False),
        Dropout(0.2),
        Dense(1),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")

    early_stop = EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    model.fit(
        X_train, y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=0,
    )

    # Test: rolling walk-forward
    # Seed the buffer with the last LOOKBACK points from train
    buffer = list(train_scaled[-LSTM_LOOKBACK:].flatten())
    test_scaled = scaler.transform(test_raw)
    predictions_scaled = []

    for i in range(len(test_scaled)):
        X = np.array(buffer[-LSTM_LOOKBACK:]).reshape(1, LSTM_LOOKBACK, 1)
        pred = model.predict(X, verbose=0)[0, 0]
        predictions_scaled.append(pred)
        buffer.append(test_scaled[i, 0])  # use actual value (walk-forward)

    predictions = scaler.inverse_transform(
        np.array(predictions_scaled).reshape(-1, 1)
    ).flatten()
    actuals = test_raw.flatten()

    min_len = min(len(actuals), len(predictions))
    metrics = compute_metrics(actuals[:min_len], predictions[:min_len])
    metrics["n_train"] = split
    metrics["n_test"] = min_len
    metrics["model_type"] = "lstm"
    metrics["hyperparams"] = {
        "lookback": LSTM_LOOKBACK,
        "lstm_units": [64, 32],
        "dropout": 0.2,
        "epochs": 50,
        "batch_size": 32,
    }
    # Store scaler params for prediction time
    metrics["scaler_min"] = float(scaler.data_min_[0])
    metrics["scaler_scale"] = float(scaler.scale_[0])

    log.info(f"{symbol} LSTM: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}")
    return metrics


# ── MLflow logging ────────────────────────────────────────────────────────────

def log_to_mlflow(symbol: str, model_type: str, metrics: dict) -> str:
    """
    Log a training run to MLflow.
    Returns the mlflow run_id.
    """
    mlflow.set_tracking_uri(MLFLOW_URI)
    experiment_name = f"commodity-{symbol.replace('=', '-')}"
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"{model_type}-{datetime.now().strftime('%Y%m%d-%H%M')}") as run:
        # Log params
        mlflow.log_param("symbol", symbol)
        mlflow.log_param("model_type", model_type)
        mlflow.log_param("train_split", TRAIN_SPLIT)

        hyperparams = metrics.get("hyperparams", {})
        for k, v in hyperparams.items():
            mlflow.log_param(k, v)

        # Log metrics
        if metrics.get("mae") is not None:
            mlflow.log_metric("mae", metrics["mae"])
        if metrics.get("rmse") is not None:
            mlflow.log_metric("rmse", metrics["rmse"])
        if metrics.get("mape") is not None:
            mlflow.log_metric("mape", metrics["mape"])
        if metrics.get("n_train") is not None:
            mlflow.log_metric("n_train", metrics["n_train"])
        if metrics.get("n_test") is not None:
            mlflow.log_metric("n_test", metrics["n_test"])

        run_id = run.info.run_id
        log.info(f"{symbol} {model_type}: MLflow run_id={run_id}")

    return run_id


def write_run_to_db(
    conn,
    symbol: str,
    model_type: str,
    run_id: str,
    metrics: dict,
    train_start: str,
    train_end: str,
) -> None:
    """Mirror MLflow run metadata to DB for easy SQL querying."""
    hyperparams_json = json.dumps(metrics.get("hyperparams", {}))

    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO model_runs
                (mlflow_run_id, symbol, model_name, train_start, train_end,
                 mae, rmse, mape, hyperparams, is_champion)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
            ON CONFLICT (mlflow_run_id) DO UPDATE SET
                mae       = EXCLUDED.mae,
                rmse      = EXCLUDED.rmse,
                mape      = EXCLUDED.mape,
                hyperparams = EXCLUDED.hyperparams
            """,
            (
                run_id, symbol, model_type, train_start, train_end,
                metrics.get("mae"), metrics.get("rmse"), metrics.get("mape"),
                hyperparams_json, False,
            ),
        )
        conn.commit()


def mark_champion(conn, symbol: str, model_type: str) -> str | None:
    """
    Find the run with lowest MAE for (symbol, model_type) and mark it champion.
    Unmarks previous champion first.
    Returns the winning run_id.
    """
    with conn.cursor() as cur:
        # Clear existing champion for this symbol + model_type
        cur.execute(
            "UPDATE model_runs SET is_champion = FALSE WHERE symbol = %s AND model_name = %s",
            (symbol, model_type),
        )

        # Find lowest MAE
        cur.execute(
            """
            SELECT mlflow_run_id FROM model_runs
            WHERE symbol = %s AND model_name = %s AND mae IS NOT NULL
            ORDER BY mae ASC
            LIMIT 1
            """,
            (symbol, model_type),
        )
        row = cur.fetchone()
        if not row:
            return None

        run_id = row[0]
        cur.execute(
            "UPDATE model_runs SET is_champion = TRUE WHERE mlflow_run_id = %s",
            (run_id,),
        )
        conn.commit()

    log.info(f"{symbol} {model_type}: champion run_id={run_id}")
    return run_id


# ── Main orchestration ────────────────────────────────────────────────────────

def train_symbol(symbol: str, models_to_run: list[str], conn) -> None:
    df = load_prices_from_db(symbol)
    if df.empty:
        return

    train_start = str(df.index.min().date())
    train_end = str(df.index.max().date())

    for model_type in models_to_run:
        log.info(f"\n{'='*55}")
        log.info(f"Training: {symbol} / {model_type.upper()}")
        log.info(f"{'='*55}")

        try:
            if model_type == "arima":
                metrics = train_arima(df, symbol)
            elif model_type == "prophet":
                metrics = train_prophet(df, symbol)
            elif model_type == "lstm":
                metrics = train_lstm(df, symbol)
            else:
                log.error(f"Unknown model type: {model_type}")
                continue

            if not metrics:
                log.error(f"{symbol} {model_type}: training returned empty metrics")
                continue

            run_id = log_to_mlflow(symbol, model_type, metrics)
            write_run_to_db(conn, symbol, model_type, run_id, metrics, train_start, train_end)
            mark_champion(conn, symbol, model_type)

        except Exception as e:
            log.error(f"{symbol} {model_type}: FAILED — {e}", exc_info=True)


def train_all(symbols: list[str] = None, models: list[str] = None) -> None:
    symbols = symbols or list(COMMODITIES.keys())
    models = models or MODELS

    conn = get_connection()
    try:
        for symbol in symbols:
            if symbol not in COMMODITIES:
                log.warning(f"Unknown symbol: {symbol} — skipping")
                continue
            train_symbol(symbol, models, conn)
    finally:
        conn.close()

    log.info("\n✅ Training complete. Run 'mlflow ui' to view experiments.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train commodity price models")
    parser.add_argument("--symbol", type=str, help="Single symbol to train (e.g. BZ=F)")
    parser.add_argument("--model", type=str, help="Single model to train (arima|prophet|lstm)")
    args = parser.parse_args()

    symbols = [args.symbol] if args.symbol else None
    models = [args.model] if args.model else None

    train_all(symbols=symbols, models=models)