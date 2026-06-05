"""
config/settings.py
------------------
Single source of truth for the entire project.
Every other file imports from here.
"""

# ── 1. TICKERS ────────────────────────────────────────────────────────────────
#
# These are the 15 stock symbols we'll pull data for.
# A "ticker" is just a short code that identifies a stock or fund on an exchange.
#
# We've picked tickers across four groups so our anomaly detector sees different
# kinds of assets. Market crashes hit them differently — that's useful signal.
#
TICKERS = [
    # ── Broad market index funds ──────────────────────────────────────────────
    # These track hundreds of stocks at once, so they're a good "temperature"
    # reading of the whole market.
    "SPY",   # S&P 500 — 500 biggest US companies blended into one price
    "QQQ",   # Nasdaq 100 — heavy on tech (Apple, Microsoft, Google, etc.)
    "IWM",   # Russell 2000 — 2,000 smaller US companies; more volatile than SPY

    # ── Financial / banking stocks ────────────────────────────────────────────
    # We include banks specifically because SVB (Silicon Valley Bank) was a bank.
    # By including similar banks we can see if the SVB collapse rippled out.
    "JPM",   # JPMorgan Chase — largest US bank
    "BAC",   # Bank of America — second largest
    "GS",    # Goldman Sachs — major investment bank
    "MS",    # Morgan Stanley — another big investment bank

    # ── Big tech stocks ───────────────────────────────────────────────────────
    # Tech stocks tend to be more volatile (bigger swings) which makes anomalies
    # easier to spot. They also have long, clean price histories.
    "AAPL",  # Apple
    "MSFT",  # Microsoft
    "AMZN",  # Amazon
    "NVDA",  # Nvidia — especially interesting post-2022 AI boom

    # ── Safe-haven / counter-cyclical assets ──────────────────────────────────
    # These often go UP when stocks go down. Including them helps us see the
    # full picture of what happens during a crash.
    "GLD",   # Gold ETF — gold is a classic "safe haven" asset
    "TLT",   # Long-term US Treasury bonds ETF — bonds rise when stocks fall
    "^VIX",  # VIX — the "fear index". Spikes sharply during market panic.
              # Not a stock you can buy, but Yahoo Finance has its history.

    # ── SVB's parent company ──────────────────────────────────────────────────
    # SVB Financial Group (ticker SIVB) collapsed in March 2023.
    # After collapse it was delisted; yfinance still has the pre-collapse history.
    "SIVB",
]

# ── 2. DATE RANGE ─────────────────────────────────────────────────────────────
#
# We pull data starting from 2008 so we have:
#   - The 2008–2009 financial crisis (good baseline for "what a crash looks like")
#   - Flash Crash May 2010
#   - COVID crash March 2020
#   - SVB collapse March 2023
#
# The more "normal" history before each event, the better the detector can
# establish what normal looks like.
#
DATA_START = "2008-01-01"
DATA_END   = "2024-12-31"   # Fixed end keeps results reproducible

# Where to save downloaded data so we don't re-download every run
CACHE_DIR = "data/cache"

# ── 3. DETECTOR PARAMETERS ────────────────────────────────────────────────────
#
# Each detector has tuning knobs. These are the defaults — we'll explain
# what each one means in the detector files themselves.
#

ZSCORE_PARAMS = {
    "window": 60,       # Look at the last 20 trading days (~1 month) to compute
                        # the rolling average and standard deviation.
                        # Shorter = more sensitive. Longer = smoother.
    "threshold": 2.0,   # Flag anything more than 3 standard deviations from
                        # the rolling mean. 3σ means roughly 0.3% chance of
                        # occurring by chance — a widely used convention.
}

ISOLATION_FOREST_PARAMS = {
    "contamination": 0.02,  # We expect roughly 2% of days to be anomalies.
                             # This tells the model how "picky" to be.
                             # 0.01 = 1% flagged, 0.05 = 5% flagged.
    "n_estimators": 100,     # Number of decision trees in the forest.
                              # More trees = more stable but slower.
    "random_state": 42,      # Makes results reproducible (same seed = same output).
}

STL_PARAMS = {
    "period": 252,          # One trading year = 252 days. STL looks for
                             # seasonal patterns repeating on this cycle.
    "residual_threshold": 3.0,  # Same idea as Z-score: flag residuals
                                  # beyond 3 standard deviations.
}

# ── 4. KNOWN MARKET EVENTS ────────────────────────────────────────────────────
#
# This is our "ground truth" for backtesting.
# We know these events happened — so a good detector should flag them.
#
# Each event has:
#   - "date"   : the approximate peak date of the crash / shock
#   - "window" : how many trading days around that date to check
#                (we're lenient — the market sometimes reacts a few days early/late)
#   - "tickers": which tickers should definitely show anomalies for this event
#
KNOWN_EVENTS = {
    "Flash Crash (May 2010)": {
        "date": "2010-05-06",   # The single-day 1,000-point Dow plunge
        "window": 3,            # Very short — it happened in one afternoon
        "affected_tickers": ["SPY", "QQQ", "IWM"],
    },

    "COVID Crash (March 2020)": {
        "date": "2020-03-16",   # Black Monday — Dow dropped 3,000 points in one day
        "window": 10,           # The crash unfolded over ~2 weeks
        "affected_tickers": ["SPY", "QQQ", "IWM", "JPM", "BAC", "GS", "AAPL", "AMZN"],
    },

    "SVB Collapse (March 2023)": {
        "date": "2023-03-10",   # SVB was shut down by regulators on this date
        "window": 5,
        "affected_tickers": ["SIVB", "JPM", "BAC", "GS", "MS"],
    },
}
