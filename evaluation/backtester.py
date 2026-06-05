"""
evaluation/backtester.py
------------------------
Runs all three detectors against all three known market events
and produces a human-readable report.

PLAIN ENGLISH:
This is the "grading" step. We have:
  - 3 detectors (Z-Score, Isolation Forest, STL)
  - 3 known crashes (Flash Crash, COVID, SVB)

The backtester runs every detector, checks every event,
and prints a report card showing who caught what.

This is what makes the project impressive on your CV —
it's not just "I ran anomaly detection", it's
"I built an evaluation framework that measures detection
rate against known market disruption events."
"""

import pandas as pd
from data.fetcher import fetch_all, compute_returns
from detectors.zscore import ZScoreDetector
from detectors.isolation_forest import IsolationForestDetector
from detectors.stl_detector import STLDetector
from evaluation.metrics import score_all_events, summary_table


def run_backtest(verbose: bool = True) -> dict:
    """
    Full backtest pipeline:
      1. Load data
      2. Run all 3 detectors
      3. Score against all 3 known events
      4. Print report
      5. Return results dict for the dashboard

    verbose = True prints the full report to terminal
    """

    # ── Step 1: Load data ──────────────────────────────────────────────────────
    if verbose:
        print("\n" + "=" * 60)
        print("  FINANCIAL ANOMALY DETECTION — BACKTEST REPORT")
        print("=" * 60)
        print("\n📥 Loading data...")

    raw_data = fetch_all()
    returns  = compute_returns(raw_data)

    # ── Step 2: Run all three detectors ───────────────────────────────────────
    detectors = [
        ZScoreDetector(),
        IsolationForestDetector(),
        STLDetector(),
    ]

    anomaly_results = {}   # stores True/False tables keyed by detector name
    all_scores      = []   # stores metrics DataFrames for summary table

    for detector in detectors:
        if verbose:
            print(f"\n🔍 Running {detector.name}...")

        # fit_detect = fit the model + run detection in one step
        anomalies = detector.fit_detect(returns)
        anomaly_results[detector.name] = anomalies

        # Score this detector against all known events
        scores = score_all_events(anomalies, detector.name)
        all_scores.append(scores)

        if verbose:
            _print_detector_results(scores, detector.name)

    # ── Step 3: Build summary table ───────────────────────────────────────────
    summary = summary_table(all_scores)

    if verbose:
        _print_summary(summary)

    return {
        "returns":          returns,
        "raw_data":         raw_data,
        "anomaly_results":  anomaly_results,
        "scores":           summary,
    }


def _print_detector_results(scores: pd.DataFrame, detector_name: str):
    """Print results for one detector across all events."""
    print(f"\n  Results for {detector_name}:")
    print(f"  {'Event':<35} {'Detected':<12} {'Coverage':<12} {'First Flag'}")
    print(f"  {'-'*35} {'-'*11} {'-'*11} {'-'*12}")

    for _, row in scores.iterrows():
        detected_str = "✅ YES" if row["detected"] else "❌ NO"
        coverage_str = f"{row['coverage']}%"

        if row["first_flag_offset"] is None:
            offset_str = "—"
        elif row["first_flag_offset"] < 0:
            offset_str = f"{abs(row['first_flag_offset'])} days early ⚡"
        elif row["first_flag_offset"] == 0:
            offset_str = "Same day"
        else:
            offset_str = f"{row['first_flag_offset']} days late"

        print(f"  {row['event']:<35} {detected_str:<12} {coverage_str:<12} {offset_str}")


def _print_summary(summary: pd.DataFrame):
    """Print final summary across all detectors and events."""
    print("\n" + "=" * 60)
    print("  SUMMARY — DETECTION RATES ACROSS ALL EVENTS")
    print("=" * 60)

    # Overall detection rate per detector
    print("\n  Overall detection rate (out of 3 events):")
    for detector in summary["detector"].unique():
        subset   = summary[summary["detector"] == detector]
        caught   = subset["detected"].sum()
        total    = len(subset)
        pct      = round(caught / total * 100)
        bar      = "█" * caught + "░" * (total - caught)
        print(f"  {detector:<30} {bar}  {caught}/{total}  ({pct}%)")

    # Per-event summary across all detectors
    print("\n  Per-event: how many detectors caught it?")
    for event in summary["event"].unique():
        subset  = summary[summary["event"] == event]
        caught  = subset["detected"].sum()
        total   = len(subset)
        print(f"  {event:<35} {caught}/{total} detectors")

    print("\n" + "=" * 60)
    print("  ✅ Backtest complete")
    print("=" * 60 + "\n")


# ── Run directly ──────────────────────────────────────────────────────────────
# python3 evaluation/backtester.py
if __name__ == "__main__":
    results = run_backtest(verbose=True)
