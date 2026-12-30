# Detecting Market Anomalies Using Graph-Based Machine Learning Across Financial Markets

**BSc Computer Science Dissertation — CM3203 (40 Credits)**
**Cardiff University, School of Computer Science and Informatics**

**Author:** Daniel Tannous
**Supervisor:** Dr. Walter Colombo
**Date:** 2026

## Overview

This project investigates whether graph-based machine learning methods can detect anomalous structural changes in financial market networks that correspond to real-world crisis events. The market is modelled as a time-varying correlation network where nodes represent assets and edges encode statistical co-movement. A 7-stage computational pipeline extracts 38 graph-theoretic features from rolling-window networks, applies 7 anomaly detection methods plus 3 ensemble strategies, and evaluates performance against 18 documented market events across two fundamentally different markets.

**Markets analysed:**
- S&P 500: 100 US equities, 11 GICS sectors, 2005–2024 (5,032 trading days)
- Cryptocurrency: 21 digital assets including BTC and ETH, 2018–2024 (2,556 trading days)

**Key results:**
- **Detection, S&P 500:** Z-Score and CUSUM each flagged 10 of 12 events (83%). All 12 were flagged by at least one method, 10 of them before the event date.
- **Detection, crypto:** the best single method, CUSUM, flagged 5 of 6 events (83%). All 6 were flagged by at least one method, 4 of them before the event date.
- **Baseline comparison:** a simple return baseline has the highest S&P 500 F1 score (0.593). The best graph-based method, One-Class SVM, scores 0.521. For crypto, the volatility baseline leads (0.545) when all graph features are used.
- **Lead time:** on the S&P 500, graph-based methods first flagged events 19 to 35 days ahead on average, against 6 to 9 days for the baselines. This is measured in hindsight, not a forecast. Crypto shows no clear lead-time advantage.
- **Statistical significance:** no method beats random flag placement on detection rate at the 5% level. With only 12 and 6 events, the test has little power.
- **Feature sets:** all 38 features work best for the S&P 500 (F1 0.521, against 0.308 for MST features alone). For crypto, MST features alone work best (F1 0.595, against 0.246 for all features).

## Project Structure

```
dissertation_project/
├── config/
│   ├── __init__.py
│   └── settings.py                     # All parameters centralised here
├── src/
│   ├── __init__.py
│   ├── stage1_data_collection.py       # Stage 1: Data acquisition & preprocessing
│   ├── verify_stage1.py
│   ├── stage2_network_construction.py  # Stage 2: Rolling-window MST & threshold networks
│   ├── verify_stage2.py
│   ├── stage3_feature_extraction.py    # Stage 3: 38 graph-theoretic features per window
│   ├── verify_stage3.py
│   ├── stage4_anomaly_detection.py     # Stage 4: 7 detectors + 3 ensembles
│   ├── verify_stage4.py
│   ├── stage5_evaluation.py            # Stage 5: Event validation, baselines, significance
│   ├── verify_stage5.py
│   ├── stage6_robustness.py            # Stage 6: Sensitivity & ablation analysis
│   ├── verify_stage6.py
│   ├── stage7_visualisation.py         # Stage 7: 21 publication-quality figures
│   └── verify_stage7.py
├── data/
│   ├── raw/                            # Downloaded price data, ticker cache
│   ├── processed/                      # Log returns, sector mappings, quality reports
│   └── reports/                        # HTML reports, stage logs
├── networks/
│   ├── sp500/                          # MST edges, threshold edges, correlation summaries
│   └── crypto/
├── features/                           # Combined feature DataFrames (Parquet)
├── anomaly_detection/
│   ├── sp500/                          # Statistical, ML, ensemble results
│   └── crypto/
├── evaluation/
│   ├── sp500/                          # Event hits, method comparison, significance tests
│   ├── crypto/
│   └── summary_results_table.csv       # Master results table
├── robustness/
│   ├── sp500/                          # Contamination, window, feature sensitivity
│   └── crypto/
├── figures/                            # 21 dissertation figures (PNG)
├── requirements.txt
└── README.md
```

## Setup and Installation

**Requirements:** Python 3.12+, macOS/Linux/Windows

```bash
# 1. Navigate to project directory
cd dissertation_project

# 2. Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt --trusted-host pypi.org --trusted-host files.pythonhosted.org
```

## Running the Pipeline

Each stage must be run sequentially. Each stage has a verification script.

```bash
# Stage 1: Data Collection (~1-5 min, requires internet)
python -m src.stage1_data_collection
python -m src.verify_stage1

# Stage 2: Network Construction (~90 sec)
python -m src.stage2_network_construction
python -m src.verify_stage2

# Stage 3: Feature Extraction (~90 sec)
python -m src.stage3_feature_extraction
python -m src.verify_stage3

# Stage 4: Anomaly Detection (~1 sec)
python -m src.stage4_anomaly_detection
python -m src.verify_stage4

# Stage 5: Evaluation and Validation (~6 sec)
python -m src.stage5_evaluation
python -m src.verify_stage5

# Stage 6: Robustness Testing (~6 sec)
python -m src.stage6_robustness
python -m src.verify_stage6

# Stage 7: Visualisation (~2 sec)
python -m src.stage7_visualisation
python -m src.verify_stage7
```

All stages support `--sp500` and `--crypto` flags to run a single market only.

## Pipeline Summary

| Stage | Script | Purpose | Outputs |
|-------|--------|---------|---------|
| 1 | stage1_data_collection.py | Download prices, compute log returns, clean data | Returns DataFrames, sector mappings |
| 2 | stage2_network_construction.py | Build rolling-window MST and threshold networks | Edge lists, correlation summaries (983 + 500 windows) |
| 3 | stage3_feature_extraction.py | Extract 38 graph metrics per window | Combined feature time series |
| 4 | stage4_anomaly_detection.py | Apply 7 detectors + 3 ensembles | Anomaly scores and binary flags |
| 5 | stage5_evaluation.py | Event validation, baselines, regime shifts, significance | F1/precision/recall, p-values, change points |
| 6 | stage6_robustness.py | Sensitivity to contamination, window, features | Sensitivity CSVs and heatmaps |
| 7 | stage7_visualisation.py | Generate all dissertation figures | 21 publication-quality PNGs |

## Anomaly Detection Methods

**Statistical:** Z-Score, CUSUM (on first differences), EWMA (on first differences)

**Machine Learning:** Isolation Forest, Local Outlier Factor, Elliptic Envelope, One-Class SVM

**Ensemble:** Score averaging (normalised), Majority voting (≥3/7 agreement), Combined (flagged by either)

## Results

An event counts as detected when a method flags a window within ±5 window steps (about ±25 trading days) of its date. That includes flags shortly after the event. Lead time runs from the earliest such flag to the event date, in calendar days.

### S&P 500 (12 crisis events, 983 network windows)

| Method | Detection Rate | F1 | Precision | Avg Lead Time |
|--------|---------------|-----|-----------|---------------|
| OCSVM | 50% | 0.521 | 0.545 | 33.7 days |
| Ensemble Combined | 58% | 0.462 | 0.383 | 32.1 days |
| Ensemble Average | 42% | 0.455 | 0.500 | 32.8 days |
| Z-Score | 83% | 0.338 | 0.212 | 28.6 days |
| CUSUM | 83% | 0.242 | 0.141 | 19.0 days |
| **Return Baseline** | 83% | **0.593** | 0.461 | 6.2 days |
| **Volatility Baseline** | 42% | 0.440 | 0.466 | 9.2 days |

### Cryptocurrency (6 crisis events, 500 network windows)

| Method | Detection Rate | F1 | Precision | Avg Lead Time |
|--------|---------------|-----|-----------|---------------|
| Z-Score | 67% | 0.305 | 0.198 | 11.8 days |
| Ensemble Vote | 50% | 0.303 | 0.217 | 9.7 days |
| CUSUM | 83% | 0.191 | 0.108 | 8.2 days |
| **Return Baseline** | 83% | 0.458 | 0.316 | 6.0 days |
| **Volatility Baseline** | 50% | **0.545** | 0.600 | 10.7 days |

### Permutation tests (10,000 iterations)

No method is significant at the 5% level in either market. The lowest p-values are 0.25 (Ensemble Average, S&P 500) and 0.25 (EWMA, crypto). For the S&P 500 Z-Score, random placement of the same number of flags detects 90% of events on average, above the observed 83%.

## Key Dependencies

- NetworkX (graph construction and metrics)
- scikit-learn (Isolation Forest, LOF, Elliptic Envelope, One-Class SVM)
- community (python-louvain, for Louvain community detection)
- ruptures (PELT change point detection)
- yfinance (financial data download)
- pandas, numpy, matplotlib, seaborn

## Reproducibility

- Random seed: 42 (centralised in config/settings.py)
- All parameters documented and justified in settings.py
- Each stage saves intermediate outputs in Parquet/CSV format
- Verification scripts confirm data integrity at every stage
- Logs written to data/reports/ for full audit trail
- S&P 500 ticker list cached at data/raw/sp500_tickers_cache.csv

## Limitations

- Survivorship bias: only currently-listed S&P 500 stocks are included
- Limited statistical power for permutation tests due to small event counts (6–12)
- Retrospective evaluation: every detector except the One-Class SVM is fitted on the same full series it is scored on, so results are not out-of-sample forecasts
- Detection tolerance is symmetric, so a flag shortly after an event still counts as a detection
- Rolling window size fixed at 120 days (S&P) and 60 days (crypto); varying this is noted as future work
- No GNN or deep learning models (justified by computational feasibility and interpretability requirements)

## Licence

This project was developed as a Cardiff University BSc Computer Science dissertation.
All code is original work by Daniel Tannous.
Financial data sourced from Yahoo Finance via the yfinance library.
