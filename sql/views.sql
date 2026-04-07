-- sql/views.sql
-- Analytics views for Streamlit dashboard
-- Run after schema.sql: psql "YOUR_CONNECTION_STRING" -f sql/views.sql

-- ============================================================
-- VIEW: latest_prices
-- Most recent close price for each commodity
-- ============================================================
CREATE OR REPLACE VIEW latest_prices AS
SELECT DISTINCT ON (symbol)
    symbol,
    commodity_name,
    price_date,
    close_price,
    open_price,
    high_price,
    low_price,
    volume
FROM commodity_prices
ORDER BY symbol, price_date DESC;

-- ============================================================
-- VIEW: price_with_returns
-- Daily log returns for each commodity
-- ============================================================
CREATE OR REPLACE VIEW price_with_returns AS
SELECT
    cp.symbol,
    cp.commodity_name,
    cp.price_date,
    cp.close_price,
    LAG(cp.close_price) OVER (
        PARTITION BY cp.symbol ORDER BY cp.price_date
    ) AS prev_close,
    CASE
        WHEN LAG(cp.close_price) OVER (
            PARTITION BY cp.symbol ORDER BY cp.price_date
        ) IS NOT NULL
        AND LAG(cp.close_price) OVER (
            PARTITION BY cp.symbol ORDER BY cp.price_date
        ) > 0
        THEN LN(cp.close_price / LAG(cp.close_price) OVER (
            PARTITION BY cp.symbol ORDER BY cp.price_date
        ))
        ELSE NULL
    END AS log_return
FROM commodity_prices cp;

-- ============================================================
-- VIEW: champion_models
-- One champion model per (symbol, model_name) pair
-- ============================================================
CREATE OR REPLACE VIEW champion_models AS
SELECT
    symbol,
    model_name,
    mlflow_run_id,
    mae,
    rmse,
    mape,
    train_start,
    train_end,
    trained_at
FROM model_runs
WHERE is_champion = TRUE
ORDER BY symbol, model_name;

-- ============================================================
-- VIEW: model_leaderboard
-- Best MAE per symbol across all model types
-- ============================================================
CREATE OR REPLACE VIEW model_leaderboard AS
SELECT
    symbol,
    model_name,
    MIN(mae)   AS best_mae,
    MIN(rmse)  AS best_rmse,
    MIN(mape)  AS best_mape,
    COUNT(*)   AS total_runs,
    MAX(trained_at) AS last_trained
FROM model_runs
GROUP BY symbol, model_name
ORDER BY symbol, best_mae ASC NULLS LAST;

-- ============================================================
-- VIEW: forecast_vs_actual
-- Joins predictions with actual prices for MAE tracking
-- ============================================================
CREATE OR REPLACE VIEW forecast_vs_actual AS
SELECT
    p.symbol,
    p.model_name,
    p.target_date,
    p.horizon_days,
    p.predicted_price,
    p.lower_bound,
    p.upper_bound,
    cp.close_price AS actual_price,
    ABS(p.predicted_price - cp.close_price) AS abs_error,
    CASE
        WHEN cp.close_price > 0
        THEN ABS(p.predicted_price - cp.close_price) / cp.close_price * 100
        ELSE NULL
    END AS pct_error
FROM predictions p
LEFT JOIN commodity_prices cp
    ON p.symbol = cp.symbol
    AND p.target_date = cp.price_date;

-- ============================================================
-- VIEW: rolling_mae_7d
-- 7-day rolling MAE per (symbol, model) for drift chart
-- ============================================================
CREATE OR REPLACE VIEW rolling_mae_7d AS
SELECT
    fva.symbol,
    fva.model_name,
    fva.target_date,
    AVG(fva.abs_error) OVER (
        PARTITION BY fva.symbol, fva.model_name
        ORDER BY fva.target_date
        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
    ) AS rolling_mae_7d,
    fva.abs_error,
    fva.actual_price,
    fva.predicted_price
FROM forecast_vs_actual fva
WHERE fva.actual_price IS NOT NULL;

-- ============================================================
-- VIEW: recent_drift_alerts
-- Last 30 days of alerts with severity
-- ============================================================
CREATE OR REPLACE VIEW recent_drift_alerts AS
SELECT
    da.symbol,
    da.model_name,
    da.alert_date,
    da.rolling_mae,
    da.mae_threshold,
    da.pct_degradation,
    da.alert_level,
    da.retraining_triggered,
    da.created_at
FROM drift_alerts da
WHERE da.alert_date >= CURRENT_DATE - INTERVAL '30 days'
ORDER BY da.created_at DESC;