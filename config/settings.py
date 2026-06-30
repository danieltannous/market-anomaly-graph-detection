"""
config/settings.py
==================
Centralised configuration for the entire dissertation pipeline.

Every tuneable parameter lives here so that:
  1. The methodology chapter can reference a single source of truth.
  2. Robustness testing can override values cleanly.
  3. Reproducibility is guaranteed across runs.

Design decision: Plain Python dict/constants rather than YAML/JSON because
it allows inline comments explaining each choice — essential for the
dissertation write-up where every parameter must be justified.
"""

import os
from pathlib import Path

# ──────────────────────────────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = DATA_DIR / "reports"
NETWORKS_DIR = PROJECT_ROOT / "networks"
FEATURES_DIR = PROJECT_ROOT / "features"
ANOMALY_DIR = PROJECT_ROOT / "anomaly_detection"
EVALUATION_DIR = PROJECT_ROOT / "evaluation"
ROBUSTNESS_DIR = PROJECT_ROOT / "robustness"
FIGURES_DIR = PROJECT_ROOT / "figures"

# Ensure all directories exist
for d in [RAW_DIR, PROCESSED_DIR, REPORTS_DIR, NETWORKS_DIR, FEATURES_DIR,
          ANOMALY_DIR, EVALUATION_DIR, ROBUSTNESS_DIR, FIGURES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────────────────────────────
# REPRODUCIBILITY
# ──────────────────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ──────────────────────────────────────────────────────────────────────
# DATA COLLECTION
# ──────────────────────────────────────────────────────────────────────

# S&P 500
SP500_START = "2005-01-01"
SP500_END = "2025-01-01"
SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
SP500_MAX_MISSING_PCT = 10.0   # Drop stocks with > 10% missing daily prices
SP500_MIN_HISTORY_DAYS = 2000  # Require at least ~8 years of data

# Cryptocurrency
CRYPTO_START = "2018-01-01"
CRYPTO_END = "2025-01-01"
CRYPTO_MAX_MISSING_PCT = 10.0
CRYPTO_MIN_HISTORY_DAYS = 1000  # Require at least ~4 years

# Top 30 cryptocurrencies by market cap (curated list, stable large-caps)
# Rationale: We need assets with sufficient history (back to 2018) and
# consistent trading volume. Some newer tokens (ARB, OP, APT) only have
# data from 2022+, so we include a broader list and filter by availability.
CRYPTO_TICKERS = [
    "BTC-USD", "ETH-USD", "XRP-USD", "BNB-USD", "SOL-USD",
    "ADA-USD", "DOGE-USD", "AVAX-USD", "DOT-USD", "LINK-USD",
    "MATIC-USD", "UNI-USD", "LTC-USD", "ATOM-USD", "XLM-USD",
    "NEAR-USD", "ALGO-USD", "FTM-USD", "AAVE-USD", "EOS-USD",
    "XTZ-USD", "MANA-USD", "SAND-USD", "AXS-USD", "FIL-USD",
    "THETA-USD", "VET-USD", "ICP-USD", "HBAR-USD", "EGLD-USD",
    "APT-USD", "ARB-USD", "OP-USD", "TRX-USD", "BCH-USD",
    "ETC-USD", "MKR-USD", "CRV-USD", "SNX-USD", "COMP-USD",
]

# ──────────────────────────────────────────────────────────────────────
# NETWORK CONSTRUCTION (Stage 2 — defined here for completeness)
# ──────────────────────────────────────────────────────────────────────
SP500_WINDOW_SIZE = 120        # Trading days (≈6 months)
CRYPTO_WINDOW_SIZE = 60        # Trading days (≈3 months)
WINDOW_STEP = 5                # 5-day step (weekly snapshots)
CORRELATION_THRESHOLD = 0.5    # For threshold networks: |ρ| > 0.5
SP500_STOCK_SUBSET = 100       # Use top-N most liquid/complete stocks

# ──────────────────────────────────────────────────────────────────────
# ANOMALY DETECTION (Stage 4)
# ──────────────────────────────────────────────────────────────────────
CONTAMINATION = 0.03           # Expected fraction of anomalous points
ZSCORE_THRESHOLD = 3.0
CUSUM_DRIFT = 0.5              # In units of σ
CUSUM_THRESHOLD = 4.0          # In units of σ
EWMA_LAMBDA = 0.1
EWMA_L = 3.0                  # Control limit in σ

# ──────────────────────────────────────────────────────────────────────
# EVALUATION (Stage 5)
# ──────────────────────────────────────────────────────────────────────
DETECTION_WINDOW_DAYS = 5      # ±5 trading days for event matching

# S&P 500 crisis event timeline for validation
SP500_EVENTS = {
    "Bear Stearns collapse":    "2008-03-14",
    "Lehman Brothers":          "2008-09-15",
    "GFC market bottom":        "2009-03-09",
    "Flash Crash":              "2010-05-06",
    "US credit downgrade":      "2011-08-05",
    "China crash":              "2015-08-24",
    "Brexit vote":              "2016-06-23",
    "Volmageddon":              "2018-02-05",
    "COVID-19 peak":            "2020-02-19",
    "COVID-19 bottom":          "2020-03-23",
    "SVB collapse":             "2023-03-10",
    "Japan carry trade unwind": "2024-08-05",
}

# Crypto-specific events
CRYPTO_EVENTS = {
    "COVID crypto crash":       "2020-03-12",
    "China mining ban":         "2021-05-19",
    "Luna/Terra collapse":      "2022-05-09",
    "FTX collapse":             "2022-11-08",
    "SVB banking crisis":       "2023-03-10",
    "Bitcoin ETF approval":     "2024-01-10",
}
