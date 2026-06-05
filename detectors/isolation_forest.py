"""
detectors/isolation_forest.py
------------------------------
WHAT THIS DETECTOR DOES IN PLAIN ENGLISH:
-----------------------------------------
Imagine you have 4,000 days of stock returns plotted as dots on a graph.
Most dots cluster together in the middle — normal days.
A few dots sit far from the cluster — anomalous days.

Isolation Forest finds those outlier dots by asking:
"How quickly can I isolate this point from all the others?"

It does this by randomly drawing lines that split the data:
  - Normal points (in the cluster) need MANY splits to isolate
  - Anomalous points (far from cluster) need FEW splits to isolate

The fewer splits needed → the more anomalous the point.

WHY THIS IS DIFFERENT FROM Z-SCORE:
-------------------------------------
Z-Score looks at each ticker independently, one dimension at a time.
"Was SPY's return unusual today? Was AAPL's return unusual today?"

Isolation Forest looks at ALL tickers together as one multi-dimensional point.
"Was the COMBINATION of all 15 returns unusual today?"

This catches systemic events — days when everything moved strangely together —
even if no single ticker crossed the Z-score threshold alone.

The COVID crash is a perfect example: every stock crashed simultaneously.
Isolation Forest sees that coordinated movement as highly anomalous.

CONTAMINATION PARAMETER:
-------------------------
We tell the model to expect 2% of days to be anomalies (contamination=0.02).
This is our prior belief about how often crashes happen.
Tweak this in config/settings.py to make the detector more or less sensitive.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest as SKLearnIsolationForest
from detectors.base import BaseDetector
from config.settings import ISOLATION_FOREST_PARAMS


class IsolationForestDetector(BaseDetector):

    def __init__(self):
        super().__init__(name="Isolation Forest")
        self.model = SKLearnIsolationForest(
            contamination = ISOLATION_FOREST_PARAMS["contamination"],
            n_estimators  = ISOLATION_FOREST_PARAMS["n_estimators"],
            random_state  = ISOLATION_FOREST_PARAMS["random_state"],
        )
        self.anomaly_scores = None

    def fit(self, returns: pd.DataFrame):
        """
        Train the Isolation Forest on historical returns.

        We drop NaN rows first — the first ~20 days have NaNs
        from the rolling calculations upstream.

        Each row = one trading day
        Each column = one ticker's return that day
        The model learns the "shape" of normal days.
        """
        clean = returns.dropna()
        self.model.fit(clean)
        self.is_fitted = True
        self.fit_index = clean.index   # remember which dates we trained on
        return self

    def detect(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Score every day. sklearn's IsolationForest returns:
          +1 = normal
          -1 = anomaly

        We convert that to True/False per day, then broadcast
        across all tickers (it's a market-wide signal — if the
        model flags a day, all tickers get flagged for that day).
        """
        clean = returns.dropna()

        # predict() returns an array of +1 / -1
        predictions = self.model.predict(clean)

        # decision_function() returns the raw anomaly score
        # More negative = more anomalous
        self.anomaly_scores = self.model.decision_function(clean)

        # -1 means anomaly in sklearn's convention
        is_anomaly = predictions == -1

        # Build a Series indexed by date: True on anomalous days
        anomaly_series = pd.Series(is_anomaly, index=clean.index)

        # Broadcast: if a day is anomalous, flag ALL tickers for that day
        # This reflects that Isolation Forest is a market-wide detector
        anomaly_df = pd.DataFrame(
            {ticker: anomaly_series for ticker in returns.columns},
            index=anomaly_series.index
        )

        # Reindex to match full returns index (adds False for NaN rows)
        anomaly_df = anomaly_df.reindex(returns.index, fill_value=False)

        return anomaly_df
