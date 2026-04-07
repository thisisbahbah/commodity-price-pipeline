"""
api/main.py
-----------
FastAPI application serving commodity price forecasts.

Endpoints:
  GET /forecast       ?symbol=BZ%3DF&horizon=7&model=arima
  GET /model-info     ?symbol=BZ%3DF
  GET /leaderboard    (all symbols, all models, best MAE)
  GET /drift-status   (last 30 days of drift alerts)
  GET /health         (health check)

Run locally:
    uvicorn api.main:app --reload --port 8000

Test:
    curl "http://localhost:8000/forecast?symbol=BZ%3DF&horizon=7"
    curl "http://localhost:8000/model-info?symbol=BZ%3DF"
    curl "http://localhost:8000/drift-status"
"""

import os
from datetime import datetime, date
from typing import Optional

import psycopg2
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from api.schemas import (
    ForecastResponse,
    ForecastPoint,
    ModelInfo,
    LeaderboardEntry,
    DriftAlert,
    DriftStatusResponse,
)

load_dotenv()

DATABASE_URL = os.environ.get("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL not set in environment")

VALID_SYMBOLS = {"BZ=F", "TTF=F", "CC=F", "ZC=F"}
VALID_MODELS = {"arima", "prophet", "lstm"}

app = FastAPI(
    title="Commodity Price Prediction API",
    description=(
        "End-to-end ML pipeline for Brent crude, TTF gas, cocoa, and corn price forecasting. "
        "Models: ARIMA, Prophet, LSTM. Tracking: MLflow. Monitoring: drift detection."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # tighten in production
    allow_methods=["GET"],
    allow_headers=["*"],
)


def get_conn():
    return psycopg2.connect(DATABASE_URL, sslmode="require")


# ── Health check ──────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    try:
        conn = get_conn()
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        conn.close()
        return {"status": "ok", "db": "connected", "timestamp": datetime.utcnow().isoformat()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"DB connection failed: {e}")


# ── Forecast endpoint ─────────────────────────────────────────────────────────

@app.get("/forecast", response_model=ForecastResponse)
def get_forecast(
    symbol: str = Query(..., description="Commodity ticker (e.g. BZ=F, TTF=F, CC=F, ZC=F)"),
    horizon: int = Query(7, ge=1, le=30, description="Forecast horizon in days"),
    model: str = Query("arima", description="Model to use: arima | prophet | lstm"),
):
    if symbol not in VALID_SYMBOLS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid symbol '{symbol}'. Valid symbols: {sorted(VALID_SYMBOLS)}",
        )
    if model not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model '{model}'. Valid models: {sorted(VALID_MODELS)}",
        )

    conn = get_conn()
    try:
        df = pd.read_sql(
            """
            SELECT
                model_name, model_version, forecast_date,
                target_date, horizon_days, predicted_price,
                lower_bound, upper_bound
            FROM predictions
            WHERE symbol = %s
              AND model_name = %s
              AND forecast_date = (
                  SELECT MAX(forecast_date)
                  FROM predictions
                  WHERE symbol = %s AND model_name = %s
              )
              AND horizon_days <= %s
            ORDER BY target_date ASC
            """,
            conn,
            params=(symbol, model, symbol, model, horizon),
        )
    finally:
        conn.close()

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No forecasts found for symbol={symbol}, model={model}. "
                   "Run scripts/predict.py to generate forecasts.",
        )

    forecast_points = [
        ForecastPoint(
            target_date=row["target_date"],
            horizon_days=int(row["horizon_days"]),
            predicted_price=float(row["predicted_price"]),
            lower_bound=float(row["lower_bound"]) if pd.notna(row["lower_bound"]) else None,
            upper_bound=float(row["upper_bound"]) if pd.notna(row["upper_bound"]) else None,
        )
        for _, row in df.iterrows()
    ]

    return ForecastResponse(
        symbol=symbol,
        model_name=model,
        model_version=df["model_version"].iloc[0] if not df.empty else None,
        forecast_date=df["forecast_date"].iloc[0],
        forecasts=forecast_points,
    )


# ── Model info endpoint ────────────────────────────────────────────────────────

@app.get("/model-info", response_model=list[ModelInfo])
def get_model_info(
    symbol: str = Query(..., description="Commodity ticker"),
):
    if symbol not in VALID_SYMBOLS:
        raise HTTPException(status_code=400, detail=f"Invalid symbol '{symbol}'")

    conn = get_conn()
    try:
        df = pd.read_sql(
            """
            SELECT mlflow_run_id, symbol, model_name, train_start, train_end,
                   mae, rmse, mape, is_champion, trained_at
            FROM model_runs
            WHERE symbol = %s
            ORDER BY model_name, trained_at DESC
            """,
            conn,
            params=(symbol,),
        )
    finally:
        conn.close()

    if df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No model runs found for {symbol}. Run scripts/train.py first.",
        )

    return [
        ModelInfo(
            symbol=row["symbol"],
            model_name=row["model_name"],
            mlflow_run_id=row["mlflow_run_id"],
            mae=float(row["mae"]) if pd.notna(row["mae"]) else None,
            rmse=float(row["rmse"]) if pd.notna(row["rmse"]) else None,
            mape=float(row["mape"]) if pd.notna(row["mape"]) else None,
            train_start=row["train_start"],
            train_end=row["train_end"],
            trained_at=str(row["trained_at"]) if pd.notna(row["trained_at"]) else None,
            is_champion=bool(row["is_champion"]),
        )
        for _, row in df.iterrows()
    ]


# ── Leaderboard endpoint ───────────────────────────────────────────────────────

@app.get("/leaderboard", response_model=list[LeaderboardEntry])
def get_leaderboard():
    conn = get_conn()
    try:
        df = pd.read_sql(
            """
            SELECT symbol, model_name,
                   MIN(mae)         AS best_mae,
                   MIN(rmse)        AS best_rmse,
                   COUNT(*)         AS total_runs,
                   MAX(trained_at)  AS last_trained
            FROM model_runs
            GROUP BY symbol, model_name
            ORDER BY symbol, best_mae ASC NULLS LAST
            """,
            conn,
        )
    finally:
        conn.close()

    return [
        LeaderboardEntry(
            symbol=row["symbol"],
            model_name=row["model_name"],
            best_mae=float(row["best_mae"]) if pd.notna(row["best_mae"]) else None,
            best_rmse=float(row["best_rmse"]) if pd.notna(row["best_rmse"]) else None,
            total_runs=int(row["total_runs"]),
            last_trained=str(row["last_trained"]) if pd.notna(row["last_trained"]) else None,
        )
        for _, row in df.iterrows()
    ]


# ── Drift status endpoint ──────────────────────────────────────────────────────

@app.get("/drift-status", response_model=DriftStatusResponse)
def get_drift_status():
    conn = get_conn()
    try:
        df = pd.read_sql(
            """
            SELECT symbol, model_name, alert_date, rolling_mae, mae_threshold,
                   baseline_mae, pct_degradation, alert_level, retraining_triggered
            FROM drift_alerts
            WHERE alert_date >= CURRENT_DATE - INTERVAL '30 days'
            ORDER BY created_at DESC
            """,
            conn,
        )
    finally:
        conn.close()

    alerts = [
        DriftAlert(
            symbol=row["symbol"],
            model_name=row["model_name"],
            alert_date=row["alert_date"],
            rolling_mae=float(row["rolling_mae"]),
            mae_threshold=float(row["mae_threshold"]),
            baseline_mae=float(row["baseline_mae"]) if pd.notna(row.get("baseline_mae")) else None,
            pct_degradation=float(row["pct_degradation"]) if pd.notna(row.get("pct_degradation")) else None,
            alert_level=row["alert_level"],
            retraining_triggered=bool(row["retraining_triggered"]),
        )
        for _, row in df.iterrows()
    ]

    return DriftStatusResponse(
        alerts_last_30_days=alerts,
        total_warnings=sum(1 for a in alerts if a.alert_level == "WARNING"),
        total_critical=sum(1 for a in alerts if a.alert_level == "CRITICAL"),
        checked_at=datetime.utcnow().isoformat(),
    )