"""
src/verify_stage1.py
====================
Verification script for Stage 1 outputs.

Run this AFTER stage1_data_collection.py to confirm all outputs are
correct and the data is ready for Stage 2 (Network Construction).

Checks performed:
    1. All expected output files exist
    2. Data shapes are within expected ranges
    3. Returns are properly computed (no extreme values, reasonable stats)
    4. Sector coverage is adequate
    5. No look-ahead bias in the data (dates are correct)
    6. Correlation matrix is computable (quick sanity test)

Usage:
    python -m src.verify_stage1
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import (
    RAW_DIR, PROCESSED_DIR, REPORTS_DIR,
    SP500_START, SP500_END, CRYPTO_START, CRYPTO_END,
    SP500_STOCK_SUBSET, SP500_MAX_MISSING_PCT, SP500_MIN_HISTORY_DAYS,
)


def check(condition: bool, message: str, critical: bool = True) -> bool:
    """Print a check result and optionally halt on failure."""
    status = "PASS" if condition else "FAIL"
    symbol = "+" if condition else "X"
    print(f"  [{symbol}] {status}: {message}")
    if not condition and critical:
        print(f"       -> This is a critical failure. Fix before proceeding to Stage 2.")
    return condition


def main():
    print("=" * 70)
    print("STAGE 1 VERIFICATION")
    print("=" * 70)
    all_passed = True

    # Variables shared across sections — initialised here to avoid
    # scoping issues if one section fails and another references them.
    sp500_returns = None
    sp500_mean_std = None

    # 1. File Existence Checks 
    print("\n1. Output File Checks:")
    required_files = {
        "sp500_returns.parquet": PROCESSED_DIR,
        "sp500_returns_full.parquet": PROCESSED_DIR,
        "sp500_sectors.csv": PROCESSED_DIR,
        "sp500_quality_report.csv": PROCESSED_DIR,
        "sp500_selection_report.csv": PROCESSED_DIR,
        "crypto_returns.parquet": PROCESSED_DIR,
        "crypto_metadata.csv": PROCESSED_DIR,
        "crypto_quality_report.csv": PROCESSED_DIR,
        "data_quality_report.html": REPORTS_DIR,
    }

    for filename, directory in required_files.items():
        path = directory / filename
        passed = check(path.exists(), f"{filename} exists")
        all_passed &= passed

    # 2. S&P 500 Data Shape Checks 
    print("\n2. S&P 500 Data Shape Checks:")
    try:
        sp500_returns = pd.read_parquet(PROCESSED_DIR / "sp500_returns.parquet")

        all_passed &= check(
            sp500_returns.shape[0] >= 4000,
            f"Sufficient trading days: {sp500_returns.shape[0]} (need >= 4000 for 2005-2025)"
        )
        all_passed &= check(
            80 <= sp500_returns.shape[1] <= 120,
            f"Stock count in expected range: {sp500_returns.shape[1]} "
            f"(target: {SP500_STOCK_SUBSET})"
        )

        # Check date range
        first_date = sp500_returns.index.min()
        last_date = sp500_returns.index.max()
        all_passed &= check(
            first_date.year == 2005,
            f"Data starts in 2005: actual start = {first_date.date()}"
        )
        all_passed &= check(
            last_date.year >= 2024,
            f"Data extends to 2024+: actual end = {last_date.date()}"
        )

        all_passed &= check(
            isinstance(sp500_returns.index, pd.DatetimeIndex),
            "Index is DatetimeIndex"
        )

        all_passed &= check(
            sp500_returns.index.is_monotonic_increasing,
            "Index is sorted chronologically"
        )

    except Exception as e:
        print(f"  [X] FAIL: Could not load S&P 500 returns: {e}")
        all_passed = False

    # 3. S&P 500 Return Statistics 
    print("\n3. S&P 500 Return Sanity Checks:")
    if sp500_returns is not None:
        try:
            mean_return = sp500_returns.mean().mean()
            all_passed &= check(
                -0.01 < mean_return < 0.01,
                f"Mean log return near zero: {mean_return:.6f}"
            )

            sp500_mean_std = sp500_returns.std().mean()
            all_passed &= check(
                0.005 < sp500_mean_std < 0.05,
                f"Mean daily std in reasonable range: {sp500_mean_std:.4f}"
            )

            all_passed &= check(
                not sp500_returns.isin([np.inf, -np.inf]).any().any(),
                "No infinite values in returns"
            )

            nan_pct = sp500_returns.isna().sum().sum() / sp500_returns.size * 100
            all_passed &= check(
                nan_pct < 5.0,
                f"NaN percentage acceptable: {nan_pct:.2f}%"
            )

        except Exception as e:
            print(f"  [X] FAIL: Return statistics check failed: {e}")
            all_passed = False
    else:
        print("  [X] FAIL: Skipped — S&P 500 returns not loaded.")
        all_passed = False

    # ── 4. Sector Coverage ──
    print("\n4. Sector Coverage Checks:")
    if sp500_returns is not None:
        try:
            sectors = pd.read_csv(PROCESSED_DIR / "sp500_sectors.csv")

            n_sectors = sectors["sector"].nunique()
            all_passed &= check(
                n_sectors >= 10,
                f"Adequate sector diversity: {n_sectors} GICS sectors (target: 11)"
            )

            stocks_with_sectors = set(sectors["ticker"].tolist())
            stocks_in_returns = set(sp500_returns.columns.tolist())
            mapped = stocks_with_sectors & stocks_in_returns
            all_passed &= check(
                len(mapped) >= sp500_returns.shape[1] * 0.9,
                f"Sector mapping coverage: {len(mapped)}/{sp500_returns.shape[1]} stocks mapped"
            )

            print("\n  Sector distribution:")
            for sector, count in sectors["sector"].value_counts().items():
                print(f"    {sector}: {count}")

        except Exception as e:
            print(f"  [X] FAIL: Sector coverage check failed: {e}")
            all_passed = False
    else:
        print("  [X] FAIL: Skipped — S&P 500 returns not loaded.")
        all_passed = False

    # 5. Cryptocurrency Data Checks
    print("\n5. Cryptocurrency Data Checks:")
    try:
        crypto_returns = pd.read_parquet(PROCESSED_DIR / "crypto_returns.parquet")

        all_passed &= check(
            crypto_returns.shape[0] >= 1500,
            f"Sufficient trading days: {crypto_returns.shape[0]} (need >= 1500 for 2018-2025)"
        )
        all_passed &= check(
            crypto_returns.shape[1] >= 15,
            f"Sufficient crypto assets: {crypto_returns.shape[1]} (need >= 15)"
        )

        # Compare crypto volatility to equities (only if S&P data available)
        crypto_std = crypto_returns.std().mean()
        if sp500_mean_std is not None:
            all_passed &= check(
                crypto_std > sp500_mean_std,
                f"Crypto volatility higher than equities: {crypto_std:.4f} vs {sp500_mean_std:.4f}"
            )
        else:
            print(f"  [~] SKIP: Crypto vs equity volatility comparison "
                  f"(S&P data unavailable). Crypto std = {crypto_std:.4f}")

        has_btc = "BTC-USD" in crypto_returns.columns
        has_eth = "ETH-USD" in crypto_returns.columns
        all_passed &= check(has_btc, "BTC-USD present in crypto data")
        all_passed &= check(has_eth, "ETH-USD present in crypto data")

        print(f"\n  Retained crypto assets ({crypto_returns.shape[1]}):")
        for ticker in sorted(crypto_returns.columns):
            print(f"    {ticker}")

    except Exception as e:
        print(f"  [X] FAIL: Crypto data check failed: {e}")
        all_passed = False

    # ── 6. Correlation Matrix Sanity Test ──
    print("\n6. Correlation Matrix Sanity Test (quick):")
    if sp500_returns is not None:
        try:
            window = sp500_returns.iloc[:120].dropna(axis=1)
            corr_matrix = window.corr()

            all_passed &= check(
                corr_matrix.shape[0] == corr_matrix.shape[1],
                f"Correlation matrix is square: {corr_matrix.shape}"
            )

            diag_ok = np.allclose(np.diag(corr_matrix.values), 1.0, atol=1e-10)
            all_passed &= check(diag_ok, "Correlation matrix diagonal is 1.0")

            vals_ok = (corr_matrix.values >= -1.0 - 1e-10).all() and \
                      (corr_matrix.values <= 1.0 + 1e-10).all()
            all_passed &= check(vals_ok, "All correlations in [-1, 1]")

            upper_tri = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)]
            mean_corr = upper_tri.mean()
            all_passed &= check(
                0.0 < mean_corr < 0.8,
                f"Mean pairwise correlation plausible: {mean_corr:.3f}"
            )

        except Exception as e:
            print(f"  [X] FAIL: Correlation sanity test failed: {e}")
            all_passed = False
    else:
        print("  [X] FAIL: Skipped — S&P 500 returns not loaded.")
        all_passed = False

    # Final Verdict
    print("\n" + "=" * 70)
    if all_passed:
        print("ALL CHECKS PASSED — Stage 1 data is ready for Stage 2.")
        print("You can proceed to network construction.")
    else:
        print("SOME CHECKS FAILED — Review the failures above before proceeding.")
        print("Fix issues and re-run Stage 1, then verify again.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
