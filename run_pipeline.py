"""
run_pipeline.py
---------------
One command runs the entire project end to end.

Usage:
    python3 run_pipeline.py
    python3 run_pipeline.py --refresh   (re-downloads all data)

This is what you'd run in an interview to demo the project.
"""

import argparse
from data.fetcher import fetch_all, compute_returns
from evaluation.backtester import run_backtest

# ── Argument parser ────────────────────────────────────────────────────────────
# This lets you add optional flags to the command e.g. --refresh
parser = argparse.ArgumentParser(description="Financial Anomaly Detection Pipeline")
parser.add_argument(
    "--refresh",
    action="store_true",
    help="Force re-download all data from Yahoo Finance (ignores cache)"
)
args = parser.parse_args()

# ── Run ────────────────────────────────────────────────────────────────────────
print("\n🚀 Starting Financial Anomaly Detection Pipeline")
print("   GitHub: https://github.com/aniqah/ts-anomaly-detection\n")

results = run_backtest(verbose=True)

print("\n💡 To launch the interactive dashboard run:")
print("   streamlit run dashboard/app.py\n")
