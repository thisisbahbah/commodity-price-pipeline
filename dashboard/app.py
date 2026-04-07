"""
dashboard/app.py
----------------
Streamlit dashboard for the Commodity Price Prediction Pipeline.

Panels:
  1. Live price cards — latest close for all 4 commodities
  2. Forecast chart — price history + 7-day ahead forecast with uncertainty band
  3. Model leaderboard — MAE comparison across ARIMA / Prophet / LSTM
  4. MAE over time — rolling 7-day MAE line chart
  5. Drift alert feed — recent drift events with severity colour coding

Run locally:
    streamlit run dashboard/app.py

Deploy: Streamlit Community Cloud → set DATABASE_URL in secrets.
"""

import os
from datetime import date, timedelta

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import psycopg2
from dotenv import load_dotenv

load_dotenv()

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Commodity Price Pipeline",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── DB connection ──────────────────────────────────────────────────────────────
DATABASE_URL = os.environ.get("DATABASE_URL") or st.secrets.get("DATABASE_URL")

@st.cache_resource
def get_conn():
    return psycopg2.connect(DATABASE_URL, sslmode="require")


@st.cache_data(ttl=300)
def query_db(sql: str, params=None) -> pd.DataFrame:
    conn = get_conn()
    return pd.read_sql(sql, conn, params=params)


# ── Sidebar controls ───────────────────────────────────────────────────────────
COMMODITY_MAP = {
    "Brent Crude (BZ=F)": "BZ=F",
    "TTF Natural Gas (TTF=F)": "TTF=F",
    "Cocoa (CC=F)": "CC=F",
    "Corn (ZC=F)": "ZC=F",
}
MODEL_MAP = {"ARIMA": "arima", "Prophet": "prophet", "LSTM": "lstm"}

st.sidebar.title("⚙️ Controls")
selected_commodity = st.sidebar.selectbox("Commodity", list(COMMODITY_MAP.keys()))
selected_model = st.sidebar.selectbox("Model", list(MODEL_MAP.keys()))
history_days = st.sidebar.slider("Price history (days)", 60, 730, 180, step=30)

symbol = COMMODITY_MAP[selected_commodity]
model = MODEL_MAP[selected_model]
commodity_label = selected_commodity

# ── Header ─────────────────────────────────────────────────────────────────────
st.title("📈 Commodity Price Prediction Pipeline")
st.caption(
    "End-to-end ML pipeline · ARIMA · Prophet · LSTM · MLflow · FastAPI · Airflow"
)
st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 1: Live price cards
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("📊 Latest Prices")

try:
    latest = query_db("""
        SELECT DISTINCT ON (symbol)
            symbol, commodity_name, price_date, close_price
        FROM commodity_prices
        ORDER BY symbol, price_date DESC
    """)

    cols = st.columns(4)
    symbols = ["BZ=F", "TTF=F", "CC=F", "ZC=F"]
    icons = ["🛢️", "🔥", "🍫", "🌽"]
    labels = ["Brent Crude", "TTF Gas", "Cocoa", "Corn"]

    for i, (sym, icon, label) in enumerate(zip(symbols, icons, labels)):
        row = latest[latest["symbol"] == sym]
        if not row.empty:
            price = float(row["close_price"].iloc[0])
            dt = row["price_date"].iloc[0]
            cols[i].metric(
                label=f"{icon} {label}",
                value=f"{price:,.2f}",
                delta=str(dt),
            )
        else:
            cols[i].metric(label=f"{icon} {label}", value="N/A")

except Exception as e:
    st.error(f"Error loading latest prices: {e}")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 2: Forecast chart
# ─────────────────────────────────────────────────────────────────────────────
st.subheader(f"🔮 {commodity_label} — {selected_model} Forecast")

col_chart, col_stats = st.columns([3, 1])

with col_chart:
    try:
        since = date.today() - timedelta(days=history_days)

        hist = query_db(
            """
            SELECT price_date, close_price
            FROM commodity_prices
            WHERE symbol = %s AND price_date >= %s
            ORDER BY price_date ASC
            """,
            params=(symbol, since),
        )

        preds = query_db(
            """
            SELECT target_date, predicted_price, lower_bound, upper_bound
            FROM predictions
            WHERE symbol = %s AND model_name = %s
              AND forecast_date = (
                  SELECT MAX(forecast_date)
                  FROM predictions
                  WHERE symbol = %s AND model_name = %s
              )
            ORDER BY target_date ASC
            """,
            params=(symbol, model, symbol, model),
        )

        fig = go.Figure()

        # Historical prices
        if not hist.empty:
            fig.add_trace(go.Scatter(
                x=pd.to_datetime(hist["price_date"]),
                y=hist["close_price"].astype(float),
                name="Historical",
                line=dict(color="#2563eb", width=2),
                mode="lines",
            ))

        # Forecast + confidence band
        if not preds.empty:
            preds["target_date"] = pd.to_datetime(preds["target_date"])
            preds = preds.sort_values("target_date")

            # Confidence band
            if preds["upper_bound"].notna().any():
                fig.add_trace(go.Scatter(
                    x=pd.concat([preds["target_date"], preds["target_date"][::-1]]),
                    y=pd.concat([
                        preds["upper_bound"].fillna(preds["predicted_price"]),
                        preds["lower_bound"].fillna(preds["predicted_price"])[::-1],
                    ]),
                    fill="toself",
                    fillcolor="rgba(239,68,68,0.15)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name="80% Interval",
                    showlegend=True,
                ))

            # Forecast line
            fig.add_trace(go.Scatter(
                x=preds["target_date"],
                y=preds["predicted_price"].astype(float),
                name=f"{selected_model} Forecast",
                line=dict(color="#ef4444", width=2, dash="dash"),
                mode="lines+markers",
                marker=dict(size=6),
            ))

        fig.update_layout(
            height=380,
            margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Date",
            yaxis_title="Price",
            hovermode="x unified",
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor="#f1f5f9")
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#f1f5f9")

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Error rendering forecast chart: {e}")

with col_stats:
    try:
        champion = query_db(
            """
            SELECT mae, rmse, mape, train_start, train_end, trained_at
            FROM model_runs
            WHERE symbol = %s AND model_name = %s AND is_champion = TRUE
            ORDER BY trained_at DESC LIMIT 1
            """,
            params=(symbol, model),
        )

        if not champion.empty:
            r = champion.iloc[0]
            st.metric("MAE", f"{r['mae']:.4f}" if r["mae"] else "—")
            st.metric("RMSE", f"{r['rmse']:.4f}" if r["rmse"] else "—")
            st.metric("MAPE", f"{r['mape']:.2f}%" if r["mape"] else "—")
            st.caption(f"Trained: {str(r['train_start'])[:10]} → {str(r['train_end'])[:10]}")
        else:
            st.info("No champion model yet. Run scripts/train.py")
    except Exception as e:
        st.error(str(e))

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 3: Model leaderboard
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("🏆 Model Leaderboard — MAE Comparison")

try:
    leaderboard = query_db("""
        SELECT symbol, model_name,
               MIN(mae)        AS best_mae,
               MIN(rmse)       AS best_rmse,
               COUNT(*)        AS runs,
               MAX(trained_at) AS last_trained
        FROM model_runs
        GROUP BY symbol, model_name
        ORDER BY symbol, best_mae ASC NULLS LAST
    """)

    if not leaderboard.empty:
        # Pivot for grouped bar chart
        fig_lb = px.bar(
            leaderboard[leaderboard["best_mae"].notna()],
            x="symbol",
            y="best_mae",
            color="model_name",
            barmode="group",
            title="Best MAE per Commodity × Model",
            labels={"best_mae": "Best MAE", "symbol": "Commodity", "model_name": "Model"},
            color_discrete_map={"arima": "#3b82f6", "prophet": "#10b981", "lstm": "#f59e0b"},
            height=320,
        )
        fig_lb.update_layout(
            margin=dict(l=0, r=0, t=30, b=0),
            plot_bgcolor="white",
            paper_bgcolor="white",
        )
        fig_lb.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#f1f5f9")

        col_lb1, col_lb2 = st.columns([2, 1])
        with col_lb1:
            st.plotly_chart(fig_lb, use_container_width=True)
        with col_lb2:
            display_df = leaderboard[["symbol", "model_name", "best_mae", "best_rmse", "runs"]].copy()
            display_df["best_mae"] = display_df["best_mae"].apply(
                lambda x: f"{x:.4f}" if pd.notna(x) else "—"
            )
            display_df["best_rmse"] = display_df["best_rmse"].apply(
                lambda x: f"{x:.4f}" if pd.notna(x) else "—"
            )
            st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("No model runs yet. Run scripts/train.py to train models.")

except Exception as e:
    st.error(f"Error loading leaderboard: {e}")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 4: Rolling MAE over time
# ─────────────────────────────────────────────────────────────────────────────
st.subheader(f"📉 Rolling 7-Day MAE — {commodity_label}")

try:
    rolling = query_db(
        """
        SELECT target_date, model_name, abs_error,
               AVG(abs_error) OVER (
                   PARTITION BY model_name
                   ORDER BY target_date
                   ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
               ) AS rolling_mae_7d
        FROM (
            SELECT
                p.target_date,
                p.model_name,
                ABS(p.predicted_price - cp.close_price) AS abs_error
            FROM predictions p
            JOIN commodity_prices cp
                ON p.symbol = cp.symbol AND p.target_date = cp.price_date
            WHERE p.symbol = %s AND p.horizon_days = 1
        ) sub
        ORDER BY target_date ASC
        """,
        params=(symbol,),
    )

    if not rolling.empty:
        rolling["target_date"] = pd.to_datetime(rolling["target_date"])
        fig_mae = px.line(
            rolling.dropna(subset=["rolling_mae_7d"]),
            x="target_date",
            y="rolling_mae_7d",
            color="model_name",
            title="7-Day Rolling MAE",
            labels={"rolling_mae_7d": "Rolling MAE (7d)", "target_date": "Date", "model_name": "Model"},
            color_discrete_map={"arima": "#3b82f6", "prophet": "#10b981", "lstm": "#f59e0b"},
            height=280,
        )
        fig_mae.update_layout(
            margin=dict(l=0, r=0, t=30, b=0),
            plot_bgcolor="white",
            paper_bgcolor="white",
            legend=dict(orientation="h", yanchor="bottom", y=1.02),
        )
        fig_mae.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#f1f5f9")
        st.plotly_chart(fig_mae, use_container_width=True)
    else:
        st.info("Not enough prediction history for rolling MAE. Run the pipeline for a few days.")

except Exception as e:
    st.error(f"Error loading rolling MAE: {e}")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# PANEL 5: Drift alert feed
# ─────────────────────────────────────────────────────────────────────────────
st.subheader("🚨 Drift Alert Feed (Last 30 Days)")

try:
    alerts = query_db("""
        SELECT symbol, model_name, alert_date, rolling_mae, mae_threshold,
               pct_degradation, alert_level, retraining_triggered
        FROM drift_alerts
        WHERE alert_date >= CURRENT_DATE - INTERVAL '30 days'
        ORDER BY alert_date DESC
        LIMIT 50
    """)

    if not alerts.empty:
        col_a1, col_a2, col_a3 = st.columns(3)
        n_critical = (alerts["alert_level"] == "CRITICAL").sum()
        n_warning = (alerts["alert_level"] == "WARNING").sum()
        col_a1.metric("🔴 Critical Alerts", int(n_critical))
        col_a2.metric("⚠️ Warning Alerts", int(n_warning))
        col_a3.metric("📋 Total Alerts", len(alerts))

        def style_alert(val):
            if val == "CRITICAL":
                return "background-color: #fee2e2; color: #991b1b; font-weight: bold"
            elif val == "WARNING":
                return "background-color: #fef3c7; color: #92400e; font-weight: bold"
            return ""

        styled = alerts.copy()
        styled["pct_degradation"] = styled["pct_degradation"].apply(
            lambda x: f"+{x:.1f}%" if pd.notna(x) else "—"
        )
        styled["rolling_mae"] = styled["rolling_mae"].apply(lambda x: f"{x:.4f}")
        styled["mae_threshold"] = styled["mae_threshold"].apply(lambda x: f"{x:.4f}")

        st.dataframe(
            styled.style.applymap(style_alert, subset=["alert_level"]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.success("✅ No drift alerts in the last 30 days. All models performing within bounds.")

except Exception as e:
    st.error(f"Error loading drift alerts: {e}")

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Commodity Price Prediction Pipeline · Oluwafemi Babalola · "
    "Stack: Python · PostgreSQL · MLflow · FastAPI · Streamlit · Airflow · Docker"
)