# Market anomaly detection with graph features

My Cardiff BSc dissertation code. It builds rolling correlation networks for 100 S&P 500 stocks and 21 crypto assets, extracts graph features, runs anomaly detectors and compares them with 18 historical events. Retrospective research, not a trading signal.

## Status

The submitted dissertation is finished. Correct the README and make the code easy to rerun, but do not change results or method in place. New research (walk-forward testing) belongs in a new repository or a clearly named branch.

## Running it

- Python 3.12 virtual environment, then `pip install -r requirements.txt`
- Seven stages in order: `python -m src.stage1_data_collection` to `python -m src.stage7_visualisation`
- After each stage run its check, for example `python -m src.verify_stage1`
- `--sp500` or `--crypto` runs one market
- Parameters live only in `config/settings.py`. Seed 42
- Data and result folders are not committed. Stage 1 downloads from Yahoo Finance, so rerun numbers may drift

## Facts that must stay correct

Source: `evaluation/summary_results_table.csv` and `event_hits.csv`.

| Claim | Correct version |
| --- | --- |
| S&P 500 detection | Z-score and CUSUM each hit 10 of 12 events (83%). "11 of 12" is wrong |
| Any method at all | 12 of 12 S&P 500 events; 10 of 12 flagged before the event |
| Crypto | Best single method, CUSUM, hits 5 of 6. 6 of 6 only when all methods are pooled; 4 of 6 before the event |
| F1, S&P 500 | Best graph method OCSVM 0.521. The simple return baseline scores higher, 0.593 |
| Significance | No method beats random placement in the permutation tests (every p-value is above 0.2) |
| Lead time | Earliest flag inside a tolerance window, measured in hindsight. Not a forecast |

## Rules

1. Every number in the README comes from a result file. State the file when you change one.
2. Report baselines and non-significant results beside the headline result.
3. For any new out-of-sample claim: features, scaling and thresholds use past data only.
4. Mention survivorship bias: the stocks are current index members.
5. Never commit downloaded price data.

## Working with me

- British spelling. Plain, exact claims: a recruiter may check them.
- Work on a branch; ask before pushing.
