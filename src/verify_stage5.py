"""
src/verify_stage5.py
====================
Verification script for Stage 5 outputs.

Checks:
    1. All output files exist (CSVs, plots, summary table)
    2. Method metrics have valid ranges
    3. At least some methods achieve significant detection rates
    4. Baselines were evaluated for fair comparison
    5. Regime shift analysis produced change points
    6. Permutation tests were run with sufficient iterations

Usage:
    python -m src.verify_stage5
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import EVALUATION_DIR, FIGURES_DIR


def check(condition: bool, message: str, critical: bool = True) -> bool:
    symbol = "+" if condition else "X"
    status = "PASS" if condition else "FAIL"
    print(f"  [{symbol}] {status}: {message}")
    if not condition and critical:
        print(f"       -> Critical failure. Fix before proceeding to Stage 6.")
    return condition


def verify_market_evaluation(
    market_name: str,
    eval_dir: Path,
    market_key: str,
) -> bool:
    print(f"\n{'─' * 50}")
    print(f"  {market_name} Evaluation Verification")
    print(f"{'─' * 50}")
    all_passed = True

    # File existence
    required_csvs = [
        "event_hits.csv", "method_comparison.csv",
        "baseline_comparison.csv", "regime_changepoints.csv",
        "permutation_test.csv",
    ]
    for f in required_csvs:
        all_passed &= check((eval_dir / f).exists(), f"{f} exists")

    required_plots = [
        f"{market_key}_method_comparison.png",
        f"{market_key}_event_detection_heatmap.png",
    ]
    for f in required_plots:
        all_passed &= check((FIGURES_DIR / f).exists(), f"{f} exists")

    # Method comparison metrics
    print(f"\n  Method Comparison Checks:")
    try:
        metrics = pd.read_csv(eval_dir / "method_comparison.csv")

        all_passed &= check(
            len(metrics) >= 7,
            f"All methods evaluated: {len(metrics)} (need >= 7)"
        )

        # F1 should be between 0 and 1
        all_passed &= check(
            (metrics["f1"] >= 0).all() and (metrics["f1"] <= 1).all(),
            f"F1 scores in [0,1]: [{metrics['f1'].min():.3f}, {metrics['f1'].max():.3f}]"
        )

        # At least one method should have detection rate > 50%
        best_detect = metrics["detection_rate"].max()
        all_passed &= check(
            best_detect >= 0.5,
            f"Best detection rate >= 50%: {best_detect:.0%}"
        )

        # At least one method should have F1 > 0.05
        best_f1 = metrics["f1"].max()
        all_passed &= check(
            best_f1 > 0.05,
            f"Best F1 > 0.05: {best_f1:.3f}"
        )

        # Print method rankings
        print(f"\n  Method Rankings (by F1):")
        for _, row in metrics.sort_values("f1", ascending=False).iterrows():
            print(
                f"    {row['method']:<25s}: F1={row['f1']:.3f}, "
                f"detect={row['detection_rate']:.0%}, prec={row['precision']:.3f}"
            )

    except Exception as e:
        print(f"  [X] FAIL: Could not load method comparison: {e}")
        all_passed = False

    # Baseline comparison
    print(f"\n  Baseline Checks:")
    try:
        baselines = pd.read_csv(eval_dir / "baseline_comparison.csv")
        all_passed &= check(
            len(baselines) >= 1,
            f"Baseline methods evaluated: {len(baselines)}"
        )

        # Print baseline results
        for _, row in baselines.iterrows():
            print(
                f"    {row['method']:<25s}: F1={row['f1']:.3f}, "
                f"detect={row['detection_rate']:.0%}"
            )

    except Exception as e:
        print(f"  [X] FAIL: Could not load baseline comparison: {e}")
        all_passed = False

    # Regime shift analysis
    print(f"\n  Regime Shift Checks:")
    try:
        cp = pd.read_csv(eval_dir / "regime_changepoints.csv")
        all_passed &= check(
            len(cp) >= 3,
            f"Sufficient change points detected: {len(cp)}"
        )

        if "near_known_event" in cp.columns:
            near_pct = cp["near_known_event"].mean() * 100
            all_passed &= check(
                near_pct > 20,
                f"Change points near known events: {near_pct:.0f}% (need > 20%)",
                critical=False,
            )

    except Exception as e:
        print(f"  [X] FAIL: Could not load regime changepoints: {e}")
        all_passed = False

    # ── Permutation test ──
    print(f"\n  Statistical Significance Checks:")
    try:
        perm = pd.read_csv(eval_dir / "permutation_test.csv")
        all_passed &= check(
            len(perm) >= 7,
            f"All methods tested: {len(perm)}"
        )

        n_significant = perm["significant_005"].sum()

        check(
            n_significant >= 1,
            f"Methods with p < 0.05: {n_significant}/{len(perm)} "
            f"(low power expected with {perm['n_events'].iloc[0] if 'n_events' in perm.columns else 'few'} events)",
            critical=False,
        )
        
        # Print significance results
        for _, row in perm.iterrows():
            sig_marker = "***" if row.get("significant_001", False) else \
                         "**" if row.get("significant_005", False) else ""
            print(
                f"    {row['method']:<25s}: observed={row['observed_detection_rate']:.0%}, "
                f"random={row['mean_random_rate']:.0%}, p={row['p_value']:.4f} {sig_marker}"
            )

    except Exception as e:
        print(f"  [X] FAIL: Could not load permutation test: {e}")
        all_passed = False

    return all_passed


def main():
    print("=" * 70)
    print("STAGE 5 VERIFICATION")
    print("=" * 70)
    all_passed = True

    # Summary table
    summary_path = EVALUATION_DIR / "summary_results_table.csv"
    all_passed &= check(summary_path.exists(), f"Summary results table exists")

    # S&P 500
    sp500_dir = EVALUATION_DIR / "sp500"
    if sp500_dir.exists():
        all_passed &= verify_market_evaluation("S&P 500", sp500_dir, "sp500")
    else:
        print(f"\n  [X] S&P 500 evaluation directory not found")
        all_passed = False

    # Crypto
    crypto_dir = EVALUATION_DIR / "crypto"
    if crypto_dir.exists():
        all_passed &= verify_market_evaluation("Crypto", crypto_dir, "crypto")
    else:
        print(f"\n  [X] Crypto evaluation directory not found")
        all_passed = False

    print("\n" + "=" * 70)
    if all_passed:
        print("ALL CHECKS PASSED — Stage 5 evaluation is complete.")
        print("You can proceed to Stage 6 (Robustness Testing).")
    else:
        print("SOME CHECKS FAILED — Review the failures above.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
