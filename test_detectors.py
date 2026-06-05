"""
test_detectors.py
-----------------
Run this to confirm all three detectors work.
Usage: python3 test_detectors.py
"""

from data.fetcher import fetch_all, compute_returns
from detectors.zscore import ZScoreDetector
from detectors.isolation_forest import IsolationForestDetector
from detectors.stl_detector import STLDetector

print("=" * 55)
print("  ANOMALY DETECTOR TEST")
print("=" * 55)

# ── Load data ──────────────────────────────────────────────
print("\n1. Loading data from cache...")
data    = fetch_all()
returns = compute_returns(data)
print(f"   Returns shape: {returns.shape}  (days × tickers)")

# ── Test Z-Score ───────────────────────────────────────────
print("\n2. Running Z-Score detector...")
zscore = ZScoreDetector()
z_anomalies = zscore.fit_detect(returns)
total = z_anomalies.sum().sum()
print(f"   Total anomalies flagged: {total}")
print(f"   Sample — SPY anomalous days (first 5):")
print(f"   {z_anomalies['SPY'][z_anomalies['SPY']].index[:5].tolist()}")

# ── Test Isolation Forest ──────────────────────────────────
print("\n3. Running Isolation Forest detector...")
iso = IsolationForestDetector()
iso_anomalies = iso.fit_detect(returns)
total = iso_anomalies.sum().sum()
print(f"   Total anomalies flagged: {total}")
print(f"   Sample — anomalous days (first 5):")
print(f"   {iso_anomalies['SPY'][iso_anomalies['SPY']].index[:5].tolist()}")

# ── Test STL ───────────────────────────────────────────────
print("\n4. Running STL detector (slow — ~30 seconds)...")
stl = STLDetector()
stl_anomalies = stl.fit_detect(returns)
total = stl_anomalies.sum().sum()
print(f"   Total anomalies flagged: {total}")
print(f"   Sample — SPY anomalous days (first 5):")
print(f"   {stl_anomalies['SPY'][stl_anomalies['SPY']].index[:5].tolist()}")

# ── Check known events ─────────────────────────────────────
print("\n5. Spot-check: Did detectors catch COVID crash (Mar 2020)?")
covid_window = slice("2020-03-10", "2020-03-20")

z_caught   = z_anomalies.loc[covid_window, "SPY"].any()
iso_caught = iso_anomalies.loc[covid_window, "SPY"].any()
stl_caught = stl_anomalies.loc[covid_window, "SPY"].any()

print(f"   Z-Score caught it:         {'✅ YES' if z_caught   else '❌ NO'}")
print(f"   Isolation Forest caught it:{'✅ YES' if iso_caught  else '❌ NO'}")
print(f"   STL caught it:             {'✅ YES' if stl_caught  else '❌ NO'}")

print("\n" + "=" * 55)
print("  ✅ All detectors ran successfully")
print("=" * 55)
