"""
data/fetcher.py
---------------
Downloads historical price data from Yahoo Finance and caches it locally.

Finance primer for this file:
  - OHLCV = Open, High, Low, Close, Volume — the five numbers reported for
    every trading day. "Close" is the price when the market shut at 4pm.
  - Adjusted Close = Close price corrected for stock splits and dividends.
    A stock split (e.g. Apple doing 4-for-1) would make the price look like
    it dropped 75% overnight — adjusted close removes that illusion.
  - Log returns = ln(today_price / yesterday_price). This is what our detectors
    actually analyse, not the raw price. Why?
      1. Returns are stationary (don't drift upward over time like prices do)
      2. Returns are roughly comparable across tickers ($3,000 AMZN vs $20 BAC)
      3. Log returns are approximately normally distributed — this is the
         assumption Z-score relies on.
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf

# Pull in our configuration
from config.settings import TICKERS, DATA_START, DATA_END, CACHE_DIR


def _cache_path(ticker: str) -> str:
    """Return the local file path where we store this ticker's data."""
    # Replace ^ so ^VIX doesn't create a weird filename
    safe_name = ticker.replace("^", "")
    return os.path.join(CACHE_DIR, f"{safe_name}.csv")


def _cache_is_fresh(path: str, max_age_hours: int = 23) -> bool:
    """
    Return True if the cached file exists and is less than max_age_hours old.
    We use 23 hours so a run at 9am and another at 8am next day both get
    fresh data without double-downloading.
    """
    if not os.path.exists(path):
        return False
    file_age_hours = (pd.Timestamp.now().timestamp() - os.path.getmtime(path)) / 3600
    return file_age_hours < max_age_hours


def fetch_single(ticker: str, force_refresh: bool = False) -> pd.DataFrame:
    """
    Download (or load from cache) OHLCV data for one ticker.

    Returns a DataFrame with columns:
        Open, High, Low, Close, Volume, Adj_Close
    Index is the date.
    """
    path = _cache_path(ticker)

    # ── Try cache first ────────────────────────────────────────────────────────
    if not force_refresh and _cache_is_fresh(path):
        print(f"  [{ticker}] Loading from cache...")
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df

    # ── Download from Yahoo Finance ────────────────────────────────────────────
    print(f"  [{ticker}] Downloading from Yahoo Finance...")
    try:
        raw = yf.download(
            ticker,
            start=DATA_START,
            end=DATA_END,
            auto_adjust=True,   # Use adjusted prices (corrects for splits/dividends)
            progress=False,     # Don't print a progress bar for each ticker
        )

        if raw.empty:
            print(f"  [{ticker}] WARNING: No data returned. Ticker may be delisted.")
            return pd.DataFrame()

        # yfinance returns a MultiIndex when you download one ticker sometimes —
        # flatten it to simple column names
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)

        # Rename to consistent names
        raw.index.name = "Date"
        raw = raw.rename(columns={"Close": "Close"})  # already named correctly

        # Save to cache
        os.makedirs(CACHE_DIR, exist_ok=True)
        raw.to_csv(path)
        print(f"  [{ticker}] Saved to cache at {path}")

        return raw

    except Exception as e:
        print(f"  [{ticker}] ERROR downloading: {e}")
        return pd.DataFrame()


def fetch_all(force_refresh: bool = False) -> dict[str, pd.DataFrame]:
    """
    Download (or load from cache) data for all tickers in settings.py.

    Returns a dict like:
        {
          "SPY":  DataFrame(Date, Open, High, Low, Close, Volume),
          "AAPL": DataFrame(...),
          ...
        }
    """
    print(f"\n📥 Fetching data for {len(TICKERS)} tickers ({DATA_START} → {DATA_END})")
    print("-" * 50)

    data = {}
    for ticker in TICKERS:
        df = fetch_single(ticker, force_refresh=force_refresh)
        if not df.empty:
            data[ticker] = df

    print(f"\n✅ Successfully loaded {len(data)}/{len(TICKERS)} tickers\n")
    return data


def compute_returns(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compute daily log returns for every ticker.

    Log return = ln(price_today / price_yesterday)

    A log return of 0.02 means the stock went up ~2%.
    A log return of -0.05 means the stock went down ~5%.

    We return a single DataFrame where:
      - Each column is a ticker
      - Each row is a trading day
      - The value is that day's log return
      - The first row is NaN (no previous day to compare to)

    This is the PRIMARY input to all three anomaly detectors.
    """
    close_prices = {}

    for ticker, df in data.items():
        if "Close" in df.columns:
            close_prices[ticker] = df["Close"]

    if not close_prices:
        raise ValueError("No 'Close' column found in any ticker data.")

    # Stack all close prices into one wide DataFrame
    # Each column = one ticker, each row = one date
    prices = pd.DataFrame(close_prices)

    # np.log(prices / prices.shift(1)) is the vectorised form of
    # ln(today / yesterday) applied to every cell at once
    returns = np.log(prices / prices.shift(1))

    # Drop the first row — it will always be NaN because there's no day before day 1
    returns = returns.dropna(how="all")

    print(f"📊 Returns computed: {returns.shape[0]} trading days × {returns.shape[1]} tickers")
    print(f"   Date range: {returns.index[0].date()} → {returns.index[-1].date()}")

    return returns


def get_close_prices(data: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Extract just the Close prices into a clean wide DataFrame.
    Used by the dashboard for plotting price charts.
    """
    close_prices = {
        ticker: df["Close"]
        for ticker, df in data.items()
        if "Close" in df.columns
    }
    return pd.DataFrame(close_prices)


# ── Quick self-test ────────────────────────────────────────────────────────────
# Run this file directly to verify everything works:
#   python data/fetcher.py
#
if __name__ == "__main__":
    # Step 1: Download all tickers
    all_data = fetch_all()

    # Step 2: Show a sample of what we got
    print("\n── Sample: SPY close prices (last 5 days) ──")
    print(all_data["SPY"]["Close"].tail())

    # Step 3: Compute returns
    returns = compute_returns(all_data)

    print("\n── Sample: Log returns (last 5 days, 5 tickers) ──")
    print(returns[["SPY", "QQQ", "AAPL", "GLD", "TLT"]].tail())

    print("\n── Returns statistics ──")
    print(returns[["SPY", "QQQ", "AAPL"]].describe().round(4))

    print("\n✅ Fetcher test complete. Data is ready for detectors.")
