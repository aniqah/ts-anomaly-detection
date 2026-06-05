"""
detectors/zscore.py
-------------------
WHAT THIS DETECTOR DOES IN PLAIN ENGLISH:
-----------------------------------------
Imagine you track SPY's daily returns for the last 20 days.
You calculate the average return and how "spread out" the returns are.

If today's return is so far from the average that it would only
happen by random chance 1 in 300 times — that's an anomaly.

The technical name for "how far from average" is Z-score.
A Z-score of 3.0 means "3 standard deviations from the mean."

Standard deviation = a measure of how spread out numbers are.
  - Small std dev = returns cluster tightly around the average (calm market)
  - Large std dev = returns are all over the place (volatile market)

A Z-score beyond ±3.0 is our anomaly threshold.
This catches roughly the most extreme 0.3% of days.

WHY ROLLING WINDOW?
-------------------
We don't compare today to the entire history — we compare it to
the last 20 trading days (~1 month). This is "rolling."

Why? Because what's "normal" changes over time.
During COVID, a 2% daily move was normal. In 2017, it was extreme.
A rolling window adapts to the current market regime.
"""

import pandas as pd
import numpy as np
from detectors.base import BaseDetector
from config.settings import ZSCORE_PARAMS


class ZScoreDetector(BaseDetector):

    def __init__(self):
        super().__init__(name="Z-Score (Rolling Window)")
        self.window    = ZSCORE_PARAMS["window"]      # 20 days
        self.threshold = ZSCORE_PARAMS["threshold"]   # 3.0 std devs

    def fit(self, returns: pd.DataFrame):
        """
        Z-Score doesn't need a separate training step —
        it computes everything on the fly during detect().
        We just mark it as fitted so the pipeline doesn't complain.
        """
        self.is_fitted = True
        return self

    def detect(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        For each day and each ticker:
          1. Look at the last `window` days of returns
          2. Compute mean and std dev of those days
          3. Compute Z-score = (today - mean) / std_dev
          4. Flag True if |Z-score| > threshold
        """

        # rolling().mean() computes the average of the last `window` rows
        # for every row in the DataFrame — all tickers at once
        rolling_mean = returns.rolling(window=self.window).mean()
        rolling_std  = returns.rolling(window=self.window).std()

        # Z-score formula: how many standard deviations from the rolling mean?
        # We use .replace(0, np.nan) to avoid dividing by zero on flat days
        z_scores = (returns - rolling_mean) / rolling_std.replace(0, np.nan)

        # np.abs() = absolute value, so -4.2 and +4.2 are both flagged
        anomalies = np.abs(z_scores) > self.threshold

        # Store the raw z-scores too — useful for the dashboard charts
        self.z_scores = z_scores

        return anomalies
