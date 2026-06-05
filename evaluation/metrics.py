"""
evaluation/metrics.py
---------------------
Calculates how well each detector performed on each known event.

PLAIN ENGLISH:
For each crash event we check:
  - Did the detector flag ANY day in the event window? (detection rate)
  - What % of affected tickers were flagged? (coverage)
  - How many days before/after the peak did it first flag? (timeliness)
"""

import pandas as pd
import numpy as np
from config.settings import KNOWN_EVENTS


def score_event(
    anomalies: pd.DataFrame,
    event_name: str,
    event_info: dict,
) -> dict:
    """
    Score one detector against one known event.

    anomalies   = True/False DataFrame (days × tickers) from a detector
    event_name  = e.g. "COVID Crash (March 2020)"
    event_info  = dict with "date", "window", "affected_tickers"

    Returns a dict of metrics for this event.
    """

    peak_date = pd.Timestamp(event_info["date"])
    window    = event_info["window"]   # trading days either side of peak
    affected  = [t for t in event_info["affected_tickers"] if t in anomalies.columns]

    if not affected:
        return {
            "event": event_name,
            "detected": False,
            "coverage": 0.0,
            "first_flag_offset": None,
            "flags_in_window": 0,
        }

    # ── Build the event window ─────────────────────────────────────────────────
    # Find the position of the peak date in our data index
    # Then take `window` days before and after it
    all_dates = anomalies.index

    # Get closest date in our data to the event peak
    # (markets are closed weekends so the exact date might not exist)
    closest_idx = all_dates.searchsorted(peak_date)
    closest_idx = min(closest_idx, len(all_dates) - 1)

    start_idx = max(0, closest_idx - window)
    end_idx   = min(len(all_dates) - 1, closest_idx + window)

    window_dates = all_dates[start_idx:end_idx + 1]

    # ── Slice anomalies to just the event window + affected tickers ────────────
    window_anomalies = anomalies.loc[window_dates, affected]

    # ── Metric 1: Was ANYTHING flagged in this window? ─────────────────────────
    # .values.any() = is any single cell True in the whole slice?
    detected = bool(window_anomalies.values.any())

    # ── Metric 2: Coverage — what % of affected tickers were flagged? ──────────
    # For each ticker, was it flagged on at least one day in the window?
    tickers_flagged = window_anomalies.any(axis=0).sum()  # axis=0 = across rows
    coverage = tickers_flagged / len(affected) if affected else 0.0

    # ── Metric 3: Timeliness — how many days from peak was the first flag? ──────
    # Negative = flagged BEFORE the peak (early warning — impressive)
    # Zero     = flagged on the peak day itself
    # Positive = flagged AFTER the peak (late detection)
    first_flag_offset = None
    if detected:
        # Find all days in window where ANY affected ticker was flagged
        any_flagged = window_anomalies.any(axis=1)  # axis=1 = across columns
        first_flag_date = any_flagged[any_flagged].index[0]

        # How many trading days from peak date to first flag?
        peak_pos = all_dates.searchsorted(peak_date)
        flag_pos = all_dates.searchsorted(first_flag_date)
        first_flag_offset = int(flag_pos - peak_pos)

    # ── Metric 4: Total flags in window ───────────────────────────────────────
    flags_in_window = int(window_anomalies.values.sum())

    return {
        "event":             event_name,
        "detected":          detected,
        "coverage":          round(coverage * 100, 1),   # as percentage
        "first_flag_offset": first_flag_offset,
        "flags_in_window":   flags_in_window,
        "tickers_checked":   len(affected),
        "tickers_flagged":   int(tickers_flagged),
    }


def score_all_events(anomalies: pd.DataFrame, detector_name: str) -> pd.DataFrame:
    """
    Score one detector against ALL known events.
    Returns a tidy DataFrame — one row per event.
    """
    results = []
    for event_name, event_info in KNOWN_EVENTS.items():
        result = score_event(anomalies, event_name, event_info)
        result["detector"] = detector_name
        results.append(result)

    return pd.DataFrame(results)


def summary_table(all_results: list[pd.DataFrame]) -> pd.DataFrame:
    """
    Combine results from all detectors into one summary table.
    all_results = list of DataFrames, one per detector.
    """
    combined = pd.concat(all_results, ignore_index=True)

    # Reorder columns for readability
    cols = ["detector", "event", "detected", "coverage",
            "first_flag_offset", "flags_in_window",
            "tickers_flagged", "tickers_checked"]

    return combined[cols]
