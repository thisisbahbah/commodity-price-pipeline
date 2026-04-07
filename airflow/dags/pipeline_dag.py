"""
airflow/dags/pipeline_dag.py
-----------------------------
Daily Airflow DAG for the Commodity Price Prediction Pipeline.

Schedule: daily at 07:00 UTC (after commodity markets have settled overnight)

Task order:
  1. ingest       — pull latest prices from yfinance
  2. clean        — validate and clean raw CSVs
  3. load_db      — upsert clean data to Neon PostgreSQL
  4. predict      — refit champion models, write forecasts
  5. detect_drift — compute rolling MAE, write alerts if thresholds exceeded

Each task runs the corresponding script via PythonOperator.
On failure, the task is retried up to 2 times with a 5-minute delay.

Run manually from Airflow UI:
  1. Start webserver: airflow webserver --port 8080
  2. Start scheduler: airflow scheduler
  3. Open http://localhost:8080 → find 'commodity_price_pipeline' DAG
  4. Toggle ON → Trigger DAG
"""

import sys
import os
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.python import PythonOperator

# ── Ensure scripts are importable from Airflow ────────────────────────────────
# Airflow runs DAGs from its own working directory; we need the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import pipeline functions
from scripts.ingest_prices import ingest_all
from scripts.clean import clean_all
from scripts.load_db import load_all
from scripts.predict import predict_all
from scripts.detect_drift import detect_all


# ── Default args ──────────────────────────────────────────────────────────────
default_args = {
    "owner": "femi",
    "depends_on_past": False,
    "start_date": datetime(2025, 1, 1),
    "email_on_failure": False,
    "email_on_retry": False,
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
}


# ── DAG definition ────────────────────────────────────────────────────────────
with DAG(
    dag_id="commodity_price_pipeline",
    default_args=default_args,
    description="Daily commodity price ingestion, cleaning, DB load, ML prediction, and drift detection",
    schedule_interval="0 7 * * *",   # 07:00 UTC every day
    catchup=False,
    max_active_runs=1,
    tags=["commodity", "ml", "mlops"],
) as dag:

    # ── Task 1: Ingest ─────────────────────────────────────────────────────────
    t_ingest = PythonOperator(
        task_id="ingest_prices",
        python_callable=ingest_all,
        doc_md="""
        **ingest_prices**
        Pulls OHLCV data from yfinance for BZ=F, TTF=F, CC=F, ZC=F.
        Saves raw CSVs to data/raw/. Merges with existing file to extend history.
        """,
    )

    # ── Task 2: Clean ──────────────────────────────────────────────────────────
    t_clean = PythonOperator(
        task_id="clean_prices",
        python_callable=clean_all,
        doc_md="""
        **clean_prices**
        Validates raw CSVs: removes duplicates, forward-fills gaps,
        flags outliers, reports nulls. Outputs to data/clean/.
        """,
    )

    # ── Task 3: Load DB ────────────────────────────────────────────────────────
    t_load = PythonOperator(
        task_id="load_db",
        python_callable=load_all,
        doc_md="""
        **load_db**
        Upserts clean data into Neon PostgreSQL commodity_prices table.
        Applies NaN→None conversion before every insert.
        """,
    )

    # ── Task 4: Predict ────────────────────────────────────────────────────────
    t_predict = PythonOperator(
        task_id="generate_predictions",
        python_callable=predict_all,
        doc_md="""
        **generate_predictions**
        Refits ARIMA, Prophet, and LSTM on full price history.
        Generates 7-day forward forecast for each commodity.
        Writes to predictions table with model versioning.
        """,
    )

    # ── Task 5: Drift detection ────────────────────────────────────────────────
    t_drift = PythonOperator(
        task_id="detect_drift",
        python_callable=detect_all,
        doc_md="""
        **detect_drift**
        Computes 7-day rolling MAE for each (symbol, model) pair.
        Writes WARNING/CRITICAL alerts to drift_alerts table.
        Logs retraining recommendation if CRITICAL threshold exceeded.
        """,
    )

    # ── Task dependencies (linear pipeline) ───────────────────────────────────
    t_ingest >> t_clean >> t_load >> t_predict >> t_drift