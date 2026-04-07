# Commodity Price Prediction Pipeline

An end-to-end ML pipeline that ingests commodity prices, trains forecasting models, 
detects prediction drift, and serves forecasts via a production API.

**Live dashboard:** [link here after deployment]  
**API docs:** [link here after deployment]/docs

---

## What This Project Demonstrates

| Skill | Implementation |
|-------|---------------|
| Data pipeline | Airflow DAG: ingest → clean → load → predict → drift check |
| ML modelling | ARIMA, Prophet, LSTM — walk-forward validation |
| MLOps | MLflow experiment tracking, model versioning, champion selection |
| Drift monitoring | Rolling MAE vs baseline, WARNING/CRITICAL alerting |
| API serving | FastAPI with Pydantic schemas, `/forecast`, `/model-info`, `/drift-status` |
| Dashboard | Streamlit + Plotly: forecast chart, leaderboard, MAE timeline, alert feed |
| Cloud DB | Neon PostgreSQL with UPSERT idempotency |
| Containerisation | Docker Compose: Airflow + MLflow + PostgreSQL |

---

## Commodities Tracked

| Symbol | Commodity | Market |
|--------|-----------|--------|
| BZ=F | Brent Crude Oil | ICE |
| TTF=F | TTF Natural Gas | TTF |
| CC=F | Cocoa | ICE |
| ZC=F | Corn | CBOT |

---

## Tech Stack

- **Language:** Python 3.13
- **Data:** yfinance
- **Database:** PostgreSQL (Neon cloud)
- **ML models:** statsmodels (ARIMA), Prophet, TensorFlow/Keras (LSTM)
- **MLOps:** MLflow (experiment tracking, model registry)
- **API:** FastAPI + Uvicorn
- **Dashboard:** Streamlit + Plotly
- **Orchestration:** Apache Airflow
- **Containerisation:** Docker Compose
- **Deployment:** Streamlit Community Cloud

---

## Quick Start

```bash
# 1. Clone and set up
git clone https://github.com/thisisbahbah/commodity-price-pipeline
cd commodity-price-pipeline
python -m venv .venv && source .venv/Scripts/activate
pip install -r requirements.txt

# 2. Configure
cp .env.example .env
# Edit .env — add your Neon DATABASE_URL

# 3. Set up DB schema
psql "YOUR_NEON_CONNECTION_STRING" -f sql/schema.sql
psql "YOUR_NEON_CONNECTION_STRING" -f sql/views.sql

# 4. Run the full pipeline
python scripts/ingest_prices.py
python scripts/clean.py
python scripts/load_db.py
python scripts/train.py        # takes ~10 mins
python scripts/predict.py
python scripts/detect_drift.py

# 5. Start the API
uvicorn api.main:app --reload --port 8000

# 6. Start the dashboard
streamlit run dashboard/app.py
```

See `SETUP_GUIDE_FROM_SCRATCH.md` for the complete step-by-step guide.

---

## Architecture

```
yfinance API
    │
    ▼
ingest_prices.py ─→ data/raw/
    │
    ▼
clean.py ─────────→ data/clean/
    │
    ▼
load_db.py ───────→ Neon PostgreSQL
    │                   │
    ▼                   ▼
train.py ─────────→ MLflow         detect_drift.py ─→ drift_alerts table
    │               (experiments)
    ▼
predict.py ───────→ predictions table
    │
    ├──→ FastAPI (/forecast, /model-info, /drift-status)
    │
    └──→ Streamlit Dashboard
```

All steps orchestrated daily by **Airflow DAG**.

---

## API Endpoints

```
GET /forecast?symbol=BZ%3DF&horizon=7&model=arima
GET /model-info?symbol=BZ%3DF
GET /leaderboard
GET /drift-status
GET /health
```

Full interactive docs at `/docs` when the API is running.

---

## MLflow Experiments

After training, view the MLflow UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5001
```

Open http://localhost:5001 to compare MAE/RMSE across runs.

---

## Author

**Oluwafemi Babalola**  
EEE Graduate (First Class, University of Lagos)  
[LinkedIn](http://www.linkedin.com/in/babalola-oluwafemi-e) | [Github](https://github.com/thisisbahbah)