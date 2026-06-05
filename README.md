# Time Series Anomaly Detection — Financial Markets

A production-grade anomaly detection pipeline for financial time series data. Detects unusual market behaviour across 14 equity tickers using three independent methods, backtested against three major real-world market disruption events.

**Live dashboard:** `streamlit run dashboard/app.py`

---

## What it does

Pulls 16 years of daily OHLCV price data (2008–2024) for 14 tickers from Yahoo Finance and runs three anomaly detection methods in parallel. Each method flags days where market behaviour was statistically unusual. Results are evaluated against three known market events to measure detection accuracy.

---

## Anomaly Detection Methods

### 1. Z-Score Rolling Window
Computes a rolling 60-day mean and standard deviation for each ticker's log returns. Flags any day where the return is more than 2 standard deviations from the rolling mean.

- **Looks at:** Each ticker independently
- **Best for:** Sudden single-asset or sector-specific shocks
- **Backtest result:** 3/3 events detected, all flagged early

### 2. Isolation Forest
A scikit-learn ensemble model that treats each trading day as a 14-dimensional point (one dimension per ticker). Anomalous days are those that can be isolated from the cluster of normal days in fewer random splits.

- **Looks at:** All tickers simultaneously as one combined signal
- **Best for:** Market-wide systemic crashes where everything moves together
- **Backtest result:** 2/3 events detected (missed SVB — contained to banking sector)

### 3. STL Decomposition
Uses statsmodels STL (Seasonal and Trend decomposition using Loess) to separate each ticker's return series into trend, seasonal, and residual components. Flags days where the residual exceeds 2 standard deviations — i.e. moves that cannot be explained by known patterns.

- **Looks at:** Each ticker independently, after removing trend and seasonality
- **Best for:** Detecting genuinely unexplained moves with low false positive rate
- **Backtest result:** 2/3 events detected (missed SVB — contained to banking sector)

---

## Backtesting Framework

Three known market disruption events serve as ground truth:

| Event | Date | Detection Window |
|---|---|---|
| Flash Crash | May 6 2010 | ±3 trading days |
| COVID Crash | March 16 2020 | ±10 trading days |
| SVB Collapse | March 10 2023 | ±5 trading days |

For each event the framework measures:
- **Detected** — did any flag fire within the event window?
- **Coverage** — what percentage of affected tickers were flagged?
- **Timeliness** — how many trading days before or after the peak was the first flag raised?

### Results

| Detector | Flash Crash | COVID Crash | SVB Collapse | Overall |
|---|---|---|---|---|
| Z-Score | ✅ 2 days early | ✅ 10 days early | ✅ 3 days early | 3/3 |
| Isolation Forest | ✅ Same day | ✅ 5 days early | ❌ | 2/3 |
| STL Decomposition | ✅ 2 days late | ✅ 10 days early | ❌ | 2/3 |

**Key insight:** Z-Score outperformed on SVB because it evaluates each ticker independently — SIVB and bank stocks were individually anomalous even though the broader market was calm. Isolation Forest and STL missed it because 14-ticker combined signals looked normal when only 4–5 banking tickers were affected.

---

## Tickers

| Group | Tickers |
|---|---|
| Broad market | SPY, QQQ, IWM |
| Financials | JPM, BAC, GS, MS |
| Technology | AAPL, MSFT, AMZN, NVDA |
| Safe haven | GLD, TLT, ^VIX |

---

## Stack

- **Data** — yfinance (Yahoo Finance), pandas, numpy
- **Detection** — scikit-learn (Isolation Forest), statsmodels (STL), numpy (Z-Score)
- **Visualisation** — Plotly, Streamlit
- **Evaluation** — custom backtesting framework with timeliness and coverage metrics

---

## Project Structure

```
ts-anomaly-detection/
├── config/
│   └── settings.py          # Tickers, parameters, known events
├── data/
│   └── fetcher.py           # yfinance download + CSV cache
├── detectors/
│   ├── base.py              # Abstract base class
│   ├── zscore.py            # Z-score rolling window
│   ├── isolation_forest.py  # Isolation Forest
│   └── stl_detector.py      # STL decomposition
├── evaluation/
│   ├── backtester.py        # Runs all detectors against known events
│   └── metrics.py           # Detection rate, coverage, timeliness
├── dashboard/
│   └── app.py               # Streamlit interactive dashboard
├── run_pipeline.py          # CLI entry point
└── requirements.txt
```

---

## Setup

```bash
git clone https://github.com/aniqah/ts-anomaly-detection
cd ts-anomaly-detection

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

## Run

**Full pipeline (terminal report):**
```bash
python3 run_pipeline.py
```

**Interactive dashboard:**
```bash
streamlit run dashboard/app.py
```

**Force refresh data from Yahoo Finance:**
```bash
python3 run_pipeline.py --refresh
```

---

## How the cache works

On first run the fetcher downloads ~16 years of daily OHLCV data for all tickers from Yahoo Finance and saves each as a CSV to `data/cache/`. Subsequent runs load from disk — the full pipeline runs in under 60 seconds after the initial download. Pass `--refresh` to force a re-download.

---

## Methodology notes

**Why log returns instead of raw prices?**
Log returns (`ln(price_t / price_{t-1})`) are stationary, scale-invariant, and approximately normally distributed — three properties that make anomaly detection more reliable. Raw prices trend upward over time and aren't comparable across tickers.

**Why three methods?**
Each method has blind spots. Z-Score misses anomalies during prolonged high-volatility periods (the market is already noisy so individual bad days don't stand out). Isolation Forest misses sector-specific events if the broader market is calm. STL requires long history and struggles with short series. Running all three and comparing results gives more robust coverage than any single method.

**Why a rolling window for Z-Score?**
A fixed historical mean would flag normal behaviour in high-volatility regimes as anomalous. A rolling 60-day window adapts to the current market regime — what's unusual is measured relative to recent history, not the entire 16-year average.
