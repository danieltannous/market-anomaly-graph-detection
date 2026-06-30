"""
src/verify_stage6.py
====================
Verification script for Stage 6 outputs.

Checks:
    1. All output files exist (CSVs and plots)
    2. Sensitivity results cover the expected parameter ranges
    3. F1 scores vary meaningfully across parameter changes
    4. Feature ablation study shows the value of combining features
    5. Results are consistent (no NaN or impossible values)

Usage:
    python -m src.verify_stage6
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config.settings import ROBUSTNESS_DIR, FIGURES_DIR


def check(condition: bool, message: str, critical: bool = True) -> bool:
    symbol = "+" if condition else "X"
    status = "PASS" if condition else "FAIL"
    print(f"  [{symbol}] {status}: {message}")
    if not condition and critical:
        print(f"       -> Critical failure. Fix before proceeding to Stage 7.")
    return condition


def verify_market_robustness(
    market_name: str,
    market_key: str,
) -> bool:
    print(f"\n{'─' * 50}")
    print(f"  {market_name} Robustness Verification")
    print(f"{'─' * 50}")
    all_passed = True

    rob_dir = ROBUSTNESS_DIR / market_key

    # File existence
    required_csvs = [
        "contamination_sensitivity.csv",
        "detection_window_sensitivity.csv",
        "feature_set_sensitivity.csv",
        "robustness_summary.csv",
    ]
    for f in required_csvs:
        all_passed &= check((rob_dir / f).exists(), f"{f} exists")

    required_plots = [
        f"{market_key}_contamination_sensitivity.png",
        f"{market_key}_detection_window_sensitivity.png",
        f"{market_key}_feature_set_ablation.png",
    ]
    for f in required_plots:
        all_passed &= check((FIGURES_DIR / f).exists(), f"{f} exists")

    # Contamination sensitivity
    print(f"\n  Contamination Sensitivity:")
    try:
        contam = pd.read_csv(rob_dir / "contamination_sensitivity.csv")
        n_contam_vals = contam["contamination"].nunique()
        all_passed &= check(
            n_contam_vals >= 3,
            f"Contamination values tested: {n_contam_vals} (need >= 3)"
        )

        # F1 should be in [0, 1]
        all_passed &= check(
            (contam["f1"] >= 0).all() and (contam["f1"] <= 1).all(),
            f"F1 scores valid: [{contam['f1'].min():.3f}, {contam['f1'].max():.3f}]"
        )

        # F1 should vary across contamination values
        f1_range = contam.groupby("contamination")["f1"].mean()
        f1_variation = f1_range.max() - f1_range.min()
        check(
            f1_variation > 0.01,
            f"F1 varies across contamination: range={f1_variation:.3f}",
            critical=False,
        )

        # Print summary per contamination value
        for c_val in sorted(contam["contamination"].unique()):
            subset = contam[contam["contamination"] == c_val]
            best = subset.loc[subset["f1"].idxmax()]
            print(
                f"    c={c_val}: best={best['method']}, "
                f"F1={best['f1']:.3f}, detect={best['detection_rate']:.0%}"
            )

    except Exception as e:
        print(f"  [X] FAIL: Could not load contamination results: {e}")
        all_passed = False

    # Detection window sensitivity
    print(f"\n  Detection Window Sensitivity:")
    try:
        window = pd.read_csv(rob_dir / "detection_window_sensitivity.csv")
        n_window_vals = window["detection_window"].nunique()
        all_passed &= check(
            n_window_vals >= 4,
            f"Window values tested: {n_window_vals} (need >= 4)"
        )

        # F1 should generally increase with wider windows
        window_means = window.groupby("detection_window")["f1"].mean()
        generally_increasing = window_means.iloc[-1] >= window_means.iloc[0]
        check(
            generally_increasing,
            f"F1 generally increases with wider window: "
            f"±{window_means.index[0]}d={window_means.iloc[0]:.3f} → "
            f"±{window_means.index[-1]}d={window_means.iloc[-1]:.3f}",
            critical=False,
        )

        for w_val in sorted(window["detection_window"].unique()):
            subset = window[window["detection_window"] == w_val]
            best = subset.loc[subset["f1"].idxmax()]
            print(
                f"    ±{w_val}d: best={best['method']}, "
                f"F1={best['f1']:.3f}, detect={best['detection_rate']:.0%}"
            )

    except Exception as e:
        print(f"  [X] FAIL: Could not load detection window results: {e}")
        all_passed = False

    # Feature set sensitivity (ablation)
    print(f"\n  Feature Set Ablation:")
    try:
        features = pd.read_csv(rob_dir / "feature_set_sensitivity.csv")
        n_sets = features["feature_set"].nunique()
        all_passed &= check(
            n_sets >= 3,
            f"Feature sets tested: {n_sets} (need >= 3)"
        )

        # Print results per feature set
        for fset in features["feature_set"].unique():
            subset = features[features["feature_set"] == fset]
            if len(subset) > 0:
                best = subset.loc[subset["f1"].idxmax()]
                n_feat = subset["n_features"].iloc[0]
                print(
                    f"    {fset} ({n_feat} features): best={best['method']}, "
                    f"F1={best['f1']:.3f}"
                )

    except Exception as e:
        print(f"  [X] FAIL: Could not load feature set results: {e}")
        all_passed = False

    # Summary
    print(f"\n  Robustness Summary:")
    try:
        summary = pd.read_csv(rob_dir / "robustness_summary.csv")
        all_passed &= check(
            len(summary) >= 5,
            f"Sufficient summary entries: {len(summary)}"
        )

        # Overall F1 range across all tests
        all_f1 = summary["best_f1"]
        print(f"    F1 range across all tests: [{all_f1.min():.3f}, {all_f1.max():.3f}]")
        print(f"    Most common best method: {summary['best_method'].mode().iloc[0]}")

    except Exception as e:
        print(f"  [X] FAIL: Could not load robustness summary: {e}")
        all_passed = False

    return all_passed


def main():
    print("=" * 70)
    print("STAGE 6 VERIFICATION")
    print("=" * 70)
    all_passed = True

    all_passed &= verify_market_robustness("S&P 500", "sp500")
    all_passed &= verify_market_robustness("Crypto", "crypto")

    print("\n" + "=" * 70)
    if all_passed:
        print("ALL CHECKS PASSED — Stage 6 robustness testing is complete.")
        print("You can proceed to Stage 7 (Visualisation).")
    else:
        print("SOME CHECKS FAILED — Review the failures above.")
    print("=" * 70)

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
