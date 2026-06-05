"""
detectors/stl_detector.py
--------------------------
WHAT THIS DETECTOR DOES IN PLAIN ENGLISH:
-----------------------------------------
Every time series (sequence of daily numbers) can be broken into 3 parts:

  TREND     = the long-term direction (market slowly rising over years)
  SEASONAL  = repeating patterns (markets often dip in September historically)
  RESIDUAL  = what's left over after removing trend and seasonal

Original price = Trend + Seasonal + Residual

The residual is the "noise" — the unexplained part.
On normal days, the residual is small random noise.
On crash days, the residual is a massive unexplained spike.

STL = Seasonal and Trend decomposition using Loess
(Loess is just the name of the smoothing algorithm used)

We flag days where the residual is more than 3 standard deviations
from its own mean — same logic as Z-score, but applied to the
"cleaned" signal after trend and seasonality are removed.

WHY THIS IS DIFFERENT FROM THE OTHER TWO:
------------------------------------------
Z-Score: "Was today's raw return unusually large?"
Isolation Forest: "Was today's combination of all returns unusual?"
STL: "Was today's return unusual AFTER accounting for trends and seasons?"

STL is the most sophisticated — it won't false-flag a big return
that's explained by a strong trend. It only flags things that
are genuinely unexplained by the structure of the series.

LIMITATION:
-----------
STL needs a meaningful seasonal period. We use 252 (trading days per year).
This means it needs at least ~2 years of data to work well.
Tickers with shorter histories (like SIVB after delisting) may give
weaker results — we handle that gracefully with a try/except.
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.seasonal import STL
from detectors.base import BaseDetector
from config.settings import STL_PARAMS


class STLDetector(BaseDetector):

    def __init__(self):
        super().__init__(name="STL Decomposition")
        self.period    = STL_PARAMS["period"]              # 252 trading days
        self.threshold = STL_PARAMS["residual_threshold"]  # 3.0 std devs
        self.residuals = None   # stored for dashboard charts

    def fit(self, returns: pd.DataFrame):
        """
        STL computes everything during detect() — no separate training step.
        """
        self.is_fitted = True
        return self

    def _decompose_ticker(self, series: pd.Series) -> pd.Series:
        """
        Run STL decomposition on a single ticker's return series.
        Returns the residual component.

        If it fails (not enough data, too many NaNs), returns the
        original series so the pipeline doesn't crash.
        """
        # Drop NaNs — STL can't handle them
        clean = series.dropna()

        if len(clean) < self.period * 2:
            # Not enough data for a meaningful decomposition
            print(f"  STL: Not enough data for {series.name}, skipping decomposition")
            return series

        try:
            # STL decomposition
            # period = how many observations in one "season" (252 = 1 year)
            # robust = True makes it less sensitive to extreme outliers
            #          during the decomposition itself
            stl = STL(clean, period=self.period, robust=True)
            result = stl.fit()

            # result.resid = the residual component
            # Reindex back to full series length (adds NaN where we dropped them)
            return result.resid.reindex(series.index)

        except Exception as e:
            print(f"  STL: Decomposition failed for {series.name}: {e}")
            return series

    def detect(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        For each ticker:
          1. Decompose its return series into trend + seasonal + residual
          2. Flag days where residual > 3 standard deviations
        """
        print(f"  Running STL decomposition on {returns.shape[1]} tickers...")
        print(f"  (This takes ~30 seconds — STL is computationally heavy)")

        residuals_dict = {}
        anomalies_dict = {}

        for ticker in returns.columns:
            # Step 1: Get the residual for this ticker
            residual = self._decompose_ticker(returns[ticker])
            residuals_dict[ticker] = residual

            # Step 2: Flag anomalies in the residual
            # Same Z-score logic but applied to the residual, not raw return
            resid_mean = residual.mean()
            resid_std  = residual.std()

            if resid_std == 0 or pd.isna(resid_std):
                # Flat series — no anomalies possible
                anomalies_dict[ticker] = pd.Series(False, index=returns.index)
                continue

            z = (residual - resid_mean) / resid_std
            anomalies_dict[ticker] = np.abs(z) > self.threshold

        # Store residuals for the dashboard
        self.residuals = pd.DataFrame(residuals_dict)

        return pd.DataFrame(anomalies_dict)
