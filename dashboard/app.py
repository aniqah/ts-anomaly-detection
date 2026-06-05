"""
dashboard/app.py
----------------
The Streamlit dashboard — a webpage that runs locally in your browser.

HOW STREAMLIT WORKS:
Every time the user clicks something or changes a dropdown,
Streamlit reruns this entire file top to bottom and redraws the page.
That's it. No HTML, no JavaScript, no web development needed.
You just write Python and Streamlit handles the rest.

RUN IT WITH:
  streamlit run dashboard/app.py
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import sys
import os

# Make sure Python can find our project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from data.fetcher import fetch_all, compute_returns, get_close_prices
from detectors.zscore import ZScoreDetector
from detectors.isolation_forest import IsolationForestDetector
from detectors.stl_detector import STLDetector
from evaluation.backtester import run_backtest
from config.settings import KNOWN_EVENTS


# ── Page config ───────────────────────────────────────────────────────────────
# This must be the first Streamlit call in the file
st.set_page_config(
    page_title="Financial Anomaly Detection",
    page_icon="📈",
    layout="wide",         # use full browser width
    initial_sidebar_state="expanded",
)


# ── Cache expensive operations ─────────────────────────────────────────────────
# @st.cache_data tells Streamlit: "run this function once, then remember
# the result. Don't re-run it every time the user clicks something."
# Without this, the dashboard would re-download all data on every click.

@st.cache_data
def load_data():
    """Load and cache all price data."""
    raw_data = fetch_all()
    returns  = compute_returns(raw_data)
    prices   = get_close_prices(raw_data)
    return raw_data, returns, prices


@st.cache_data
def run_all_detectors(returns_df):
    """Run all three detectors and cache results."""
    detectors = {
        "Z-Score (Rolling Window)": ZScoreDetector(),
        "Isolation Forest":         IsolationForestDetector(),
        "STL Decomposition":        STLDetector(),
    }
    results = {}
    for name, detector in detectors.items():
        results[name] = detector.fit_detect(returns_df)
    return results


@st.cache_data
def get_backtest_scores():
    """Run backtester and cache the scores table."""
    results = run_backtest(verbose=False)
    return results["scores"]


# ── Load everything ────────────────────────────────────────────────────────────
# st.spinner shows a loading message while heavy computation runs
with st.spinner("Loading data and running detectors... (first load takes ~1 min)"):
    raw_data, returns, prices = load_data()
    anomaly_results = run_all_detectors(returns)
    scores = get_backtest_scores()


# ── Sidebar — controls ─────────────────────────────────────────────────────────
# Everything in `with st.sidebar:` appears in the left panel
with st.sidebar:
    st.title("⚙️ Controls")
    st.markdown("---")

    # Ticker selector
    available_tickers = sorted(prices.columns.tolist())
    selected_ticker = st.selectbox(
        "Select Ticker",
        available_tickers,
        index=available_tickers.index("SPY") if "SPY" in available_tickers else 0,
        help="Choose which stock to display"
    )

    # Detector selector
    selected_detector = st.selectbox(
        "Select Detector",
        list(anomaly_results.keys()),
        help="Choose which anomaly detection method to use"
    )

    st.markdown("---")

    # Date range filter
    st.subheader("Date Range")
    min_date = prices.index.min().date()
    max_date = prices.index.max().date()

    start_date = st.date_input("From", value=pd.Timestamp("2018-01-01").date(),
                                min_value=min_date, max_value=max_date)
    end_date   = st.date_input("To",   value=max_date,
                                min_value=min_date, max_value=max_date)

    st.markdown("---")

    # Show known events toggle
    show_events = st.checkbox("Show known crash events", value=True)

    st.markdown("---")
    st.caption("Built with Python · yfinance · scikit-learn · statsmodels · Streamlit")


# ── Main page ──────────────────────────────────────────────────────────────────
st.title("📈 Financial Anomaly Detection Dashboard")
st.markdown("Detecting unusual market behaviour using Z-Score, Isolation Forest, and STL Decomposition")
st.markdown("---")


# ── Top metrics row ────────────────────────────────────────────────────────────
# st.columns splits the page into side-by-side columns
col1, col2, col3, col4 = st.columns(4)

# Count anomalies for selected ticker + detector in the full date range
selected_anomalies = anomaly_results[selected_detector]
ticker_anomalies   = selected_anomalies[selected_ticker] if selected_ticker in selected_anomalies.columns else pd.Series()
total_anomalies    = int(ticker_anomalies.sum()) if not ticker_anomalies.empty else 0
anomaly_rate       = round(total_anomalies / len(ticker_anomalies) * 100, 1) if len(ticker_anomalies) > 0 else 0

with col1:
    st.metric("Ticker", selected_ticker)
with col2:
    st.metric("Detector", selected_detector.split(" ")[0])  # short name
with col3:
    st.metric("Total Anomalies", total_anomalies)
with col4:
    st.metric("Anomaly Rate", f"{anomaly_rate}%")


st.markdown("---")


# ── Price chart with anomalies ─────────────────────────────────────────────────
st.subheader(f"{selected_ticker} — Price Chart with Anomaly Flags")

# Align indexes first so they match exactly
common_index = prices.index.intersection(selected_anomalies.index)
prices_aligned = prices.loc[common_index]
anomalies_aligned = selected_anomalies.loc[common_index]

mask = (common_index >= pd.Timestamp(start_date)) & (common_index <= pd.Timestamp(end_date))
p_slice = prices_aligned.loc[mask, selected_ticker] if selected_ticker in prices_aligned.columns else pd.Series()
a_slice = anomalies_aligned.loc[mask, selected_ticker] if selected_ticker in anomalies_aligned.columns else pd.Series()
if not p_slice.empty:
    # Build Plotly figure — plotly makes interactive charts you can zoom/pan
    fig = go.Figure()

    # ── Line: price history ────────────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=p_slice.index,
        y=p_slice.values,
        mode="lines",
        name=f"{selected_ticker} Price",
        line=dict(color="#2196F3", width=1.5),
        hovertemplate="%{x|%Y-%m-%d}<br>$%{y:.2f}<extra></extra>",
    ))

    # ── Scatter: anomaly days ──────────────────────────────────────────────────
    # Filter price to only anomaly days, then plot as red dots
    anomaly_dates  = a_slice[a_slice].index
    anomaly_prices = p_slice.reindex(anomaly_dates).dropna()

    if not anomaly_prices.empty:
        fig.add_trace(go.Scatter(
            x=anomaly_prices.index,
            y=anomaly_prices.values,
            mode="markers",
            name="Anomaly",
            marker=dict(color="red", size=8, symbol="circle",
                        line=dict(color="darkred", width=1)),
            hovertemplate="%{x|%Y-%m-%d}<br>$%{y:.2f}<br><b>ANOMALY</b><extra></extra>",
        ))

    # ── Vertical lines: known crash events ────────────────────────────────────
    if show_events:
        event_colors = {
            "Flash Crash (May 2010)":    "orange",
            "COVID Crash (March 2020)":  "purple",
            "SVB Collapse (March 2023)": "green",
        }
        for event_name, event_info in KNOWN_EVENTS.items():
            event_date = pd.Timestamp(event_info["date"])
            if pd.Timestamp(start_date) <= event_date <= pd.Timestamp(end_date):
                fig.add_vline(
                    x=event_date,
                    line_dash="dash",
                    line_color=event_colors.get(event_name, "gray"),
                    line_width=2,
                    annotation_text=event_name.split("(")[0].strip(),
                    annotation_position="top left",
                    annotation_font_size=11,
                )

    fig.update_layout(
        height=500,
        xaxis_title="Date",
        yaxis_title="Price (USD)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=60, r=20, t=60, b=60),
        plot_bgcolor="white",
        xaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    )

    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning(f"No price data available for {selected_ticker} in the selected date range.")


# ── Backtest report card ───────────────────────────────────────────────────────
st.markdown("---")
st.subheader("📋 Backtest Report — Detection of Known Market Events")
st.markdown("Did each detector catch the three major market disruptions in our historical data?")

# Pivot the scores table so events are columns, detectors are rows
pivot = scores.pivot(index="detector", columns="event", values="detected")
pivot = pivot.replace({True: "✅ Caught", False: "❌ Missed"})
st.dataframe(pivot, use_container_width=True)

# Show detailed metrics
st.markdown("#### Detailed Metrics")
display_scores = scores[[
    "detector", "event", "detected", "coverage", "first_flag_offset", "flags_in_window"
]].copy()
display_scores.columns = [
    "Detector", "Event", "Detected", "Coverage %", "Days to Flag", "Total Flags"
]
display_scores["Detected"] = display_scores["Detected"].replace({True: "✅", False: "❌"})
st.dataframe(display_scores, use_container_width=True, hide_index=True)


# ── Anomaly calendar heatmap ───────────────────────────────────────────────────
st.markdown("---")
st.subheader(f"🗓️ Anomaly Frequency by Year — {selected_ticker}")
st.markdown("How many anomalous days were detected per year?")

if not ticker_anomalies.empty:
    yearly = ticker_anomalies.resample("YE").sum().astype(int)
    yearly.index = yearly.index.year

    fig2 = go.Figure(go.Bar(
        x=yearly.index.astype(str),
        y=yearly.values,
        marker_color=["#e53935" if v > yearly.mean() else "#90caf9" for v in yearly.values],
        hovertemplate="Year: %{x}<br>Anomalies: %{y}<extra></extra>",
    ))
    fig2.update_layout(
        height=300,
        xaxis_title="Year",
        yaxis_title="Anomaly Count",
        margin=dict(l=60, r=20, t=20, b=60),
        plot_bgcolor="white",
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#f0f0f0"),
    )
    st.plotly_chart(fig2, use_container_width=True)


# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("Data sourced from Yahoo Finance via yfinance · Anomaly detection using scikit-learn and statsmodels")
