"""
api/schemas.py
--------------
Pydantic request/response models for the FastAPI endpoints.
"""

from datetime import date
from typing import Optional
from pydantic import BaseModel


class ForecastPoint(BaseModel):
    target_date: date
    horizon_days: int
    predicted_price: float
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None


class ForecastResponse(BaseModel):
    symbol: str
    model_name: str
    model_version: Optional[str] = None
    forecast_date: date
    forecasts: list[ForecastPoint]


class ModelInfo(BaseModel):
    symbol: str
    model_name: str
    mlflow_run_id: Optional[str] = None
    mae: Optional[float] = None
    rmse: Optional[float] = None
    mape: Optional[float] = None
    train_start: Optional[date] = None
    train_end: Optional[date] = None
    trained_at: Optional[str] = None
    is_champion: bool = False


class LeaderboardEntry(BaseModel):
    symbol: str
    model_name: str
    best_mae: Optional[float] = None
    best_rmse: Optional[float] = None
    total_runs: int
    last_trained: Optional[str] = None


class DriftAlert(BaseModel):
    symbol: str
    model_name: str
    alert_date: date
    rolling_mae: float
    mae_threshold: float
    baseline_mae: Optional[float] = None
    pct_degradation: Optional[float] = None
    alert_level: str
    retraining_triggered: bool


class DriftStatusResponse(BaseModel):
    alerts_last_30_days: list[DriftAlert]
    total_warnings: int
    total_critical: int
    checked_at: str