"""
detectors/base.py
-----------------
A "base class" is a template that all three detectors inherit from.

Think of it like a job description:
  "Every detector MUST have a fit() method and a detect() method."

This means the backtester can call any detector the same way,
without caring which specific method it's using.
"""

from abc import ABC, abstractmethod
import pandas as pd


class BaseDetector(ABC):
    """
    Every detector inherits from this class.
    ABC = Abstract Base Class = a template you can't use directly,
    only through its children (ZScore, IsolationForest, STL).
    """

    def __init__(self, name: str):
        self.name = name          # Human-readable name e.g. "Z-Score"
        self.is_fitted = False    # Has fit() been called yet?

    @abstractmethod
    def fit(self, returns: pd.DataFrame):
        """
        Learn what "normal" looks like from historical data.
        Every detector must implement this.
        """
        pass

    @abstractmethod
    def detect(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Flag anomalies in the returns data.
        Returns a DataFrame of True/False values —
        True means "this day is anomalous for this ticker."
        Every detector must implement this.
        """
        pass

    def fit_detect(self, returns: pd.DataFrame) -> pd.DataFrame:
        """
        Convenience method: fit and detect in one call.
        The backtester uses this.
        """
        self.fit(returns)
        return self.detect(returns)
